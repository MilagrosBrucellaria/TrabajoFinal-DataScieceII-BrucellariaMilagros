"""Pipeline de datos: NOAA GSOD -> Polars -> DuckDB -> SQLAlchemy/SQLite."""
import os
import time
from pathlib import Path

import duckdb
import polars as pl
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env')
DATA = ROOT / 'data'
DB = DATA / 'clima.sqlite'
YEARS = [int(x.strip()) for x in os.getenv('NOAA_YEARS', '2022,2023,2024,2025').split(',')]
STATIONS = [x.strip() for x in os.getenv('NOAA_STATIONS', '01001099999,01001499999,01002099999,01003099999,01006099999,01037099999').split(',')]


def ingestar():
    """Descarga archivos reales; un 404 se registra, otros errores detienen la ejecución."""
    DATA.mkdir(parents=True, exist_ok=True)
    rutas, ausentes = [], []
    for year in YEARS:
        for station in STATIONS:
            ruta = DATA / f'{year}_{station}.csv'
            if not ruta.exists() or ruta.stat().st_size == 0:
                url = f'https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/{station}.csv'
                for intento in range(3):
                    try:
                        response = requests.get(url, timeout=60)
                        if response.status_code == 404:
                            ausentes.append((year, station))
                            break
                        response.raise_for_status()
                        if 'STATION' not in response.text[:300]:
                            raise ValueError(f'Respuesta NOAA inválida: {url}')
                        ruta.write_bytes(response.content)
                        break
                    except requests.RequestException as exc:
                        if intento == 2:
                            raise RuntimeError(f'No se pudo descargar {url}: {exc}') from exc
                        time.sleep(2 * (intento + 1))
            if ruta.exists() and ruta.stat().st_size > 0:
                rutas.append(ruta)
    print(f'Ingesta: {len(rutas)} archivos disponibles de {len(YEARS) * len(STATIONS)} solicitados')
    print('No disponibles (404):', ausentes)
    if not rutas:
        raise ValueError('No se descargó ningún archivo meteorológico')
    return rutas


def transformar(rutas):
    """Convierte texto NOAA a datos tipados y temperaturas Fahrenheit a Celsius."""
    partes = []
    campos = ['STATION', 'NAME', 'DATE', 'TEMP', 'MAX', 'MIN']
    for ruta in rutas:
        df = pl.read_csv(ruta, infer_schema_length=0)
        if any(c not in df.columns for c in campos):
            raise ValueError(f'Columnas faltantes en {ruta.name}')
        df = df.select(campos)
        # Algunos valores llegan con espacios o comillas literales.
        df = df.with_columns([pl.col(c).str.strip_chars(' "\t').alias(c) for c in campos])
        df = df.with_columns(pl.col('DATE').str.strptime(pl.Date, '%Y-%m-%d', strict=False).alias('fecha'))
        for columna in ['TEMP', 'MAX', 'MIN']:
            numero = pl.col(columna).cast(pl.Float64, strict=False)
            df = df.with_columns(
                pl.when(numero.is_null() | (numero >= 9999))
                  .then(None)
                  .otherwise((numero - 32) * 5 / 9)
                  .alias(columna.lower() + '_c')
            )
        partes.append(df.select(pl.col('STATION').alias('estacion'),
                                pl.col('NAME').alias('nombre'), 'fecha',
                                'temp_c', 'max_c', 'min_c'))
    datos = (pl.concat(partes).drop_nulls(['estacion', 'fecha'])
             .unique(subset=['estacion', 'fecha']).sort(['estacion', 'fecha']))
    validos = datos.select(pl.col('temp_c').is_not_null().sum()).item()
    print(f'Polars: {datos.height} filas; {validos} temperaturas medias válidas')
    if validos == 0:
        raise ValueError('Todas las temperaturas quedaron nulas')
    return datos


def crear_variables(datos):
    """Une observaciones de días consecutivos, sin inventar fechas ni objetivos."""
    con = duckdb.connect(':memory:')
    try:
        con.register('clima', datos.to_arrow())
        tabla = con.execute('''
            SELECT a.estacion, a.fecha, a.temp_c, a.max_c, a.min_c,
                   EXTRACT(MONTH FROM a.fecha) AS mes,
                   c.temp_c AS temp_dia_anterior,
                   a.temp_c - c.temp_c AS variacion_temp,
                   (a.temp_c + c.temp_c + d.temp_c) / 3.0 AS promedio_3_dias,
                   GREATEST(a.max_c, c.max_c, d.max_c) -
                     LEAST(a.min_c, c.min_c, d.min_c) AS amplitud_3_dias,
                   CASE WHEN b.max_c >= 20 OR b.min_c <= -20 THEN 1 ELSE 0 END AS extremo_manana
            FROM clima a
            JOIN clima b ON a.estacion = b.estacion AND b.fecha = a.fecha + INTERVAL 1 DAY
            JOIN clima c ON a.estacion = c.estacion AND c.fecha = a.fecha - INTERVAL 1 DAY
            JOIN clima d ON a.estacion = d.estacion AND d.fecha = a.fecha - INTERVAL 2 DAY
            WHERE a.temp_c IS NOT NULL AND a.max_c IS NOT NULL AND a.min_c IS NOT NULL
              AND b.max_c IS NOT NULL AND b.min_c IS NOT NULL
              AND c.temp_c IS NOT NULL AND c.max_c IS NOT NULL AND c.min_c IS NOT NULL
              AND d.temp_c IS NOT NULL AND d.max_c IS NOT NULL AND d.min_c IS NOT NULL
            ORDER BY a.fecha, a.estacion
        ''').df()
    finally:
        con.close()
    positivos = int(tabla['extremo_manana'].sum()) if len(tabla) else 0
    print(f'DuckDB: {len(tabla)} pares consecutivos; {positivos} eventos extremos')
    if tabla.empty or tabla['extremo_manana'].nunique() < 2:
        raise ValueError('No hay suficientes pares con ambas clases')
    return tabla


def persistir(datos, variables):
    """Persiste observaciones y tabla de entrenamiento en SQLite."""
    engine = create_engine(f'sqlite:///{DB}')
    try:
        with engine.begin() as conn:
            datos.to_pandas().to_sql('observaciones', conn, if_exists='replace', index=False)
            variables.to_sql('features_ml', conn, if_exists='replace', index=False)
            total = conn.execute(text('SELECT COUNT(*) FROM features_ml')).scalar_one()
        print(f'SQLite: {total} filas disponibles para ML')
    finally:
        engine.dispose()


def main():
    rutas = ingestar()
    datos = transformar(rutas)
    variables = crear_variables(datos)
    persistir(datos, variables)


if __name__ == '__main__':
    main()
