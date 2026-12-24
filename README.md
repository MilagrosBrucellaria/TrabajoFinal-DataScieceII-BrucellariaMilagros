# Trabajo final Data Science II | Predicción de extremos meteorológicos

## Problema y fuente
Clasificar si al día siguiente habrá máxima >=20 °C o mínima <=-20 °C en una estación, utilizando datos del día actual. Ejercicio académico, no pronóstico operativo.
Datos: NOAA Global Summary of the Day (GSOD), seis estaciones, años 2022-2025. https://www.ncei.noaa.gov/data/global-summary-of-the-day/ . Acceso HTTPS público, sin token.

## Arquitectura
1. `src/pipeline.py`: ingesta NOAA, limpieza Polars, features DuckDB (temperaturas previas, variación, promedio y amplitud de tres días), persistencia SQLAlchemy 2.0 en SQLite.
2. `src/train.py`: lectura directa desde SQLite, Pipeline Scikit-Learn, GridSearchCV temporal, selección del umbral con validación interna y evaluación en prueba reservada.
3. `main.py`: orquesta ambas etapas en orden.

## Instalación (Python 3.13.18, versión utilizada en el desarrollo
```bash
git clone https://github.com/MilagrosBrucellaria/TrabajoFinal-DataScieceII-BrucellariaMilagros.git
cd TrabajoFinal-DataScienceII-BrucellariaMilagros
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# Opcional: copiar .env.example a .env para cambiar años y estaciones
```

## Ejecución
```bash
python -m src.pipeline
python -m src.train
# Alternativa: python main.py
```

## Resultados medidos
<!-- RESULTADOS_INICIO -->
| Conjunto | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 0.748 | 0.191 | 0.914 | 0.316 | 0.894 |
| Prueba optimizado | 0.548 | 0.129 | 0.982 | 0.229 | 0.833 |
| Prueba umbral 0.50 | 0.586 | 0.136 | 0.945 | 0.237 | 0.833 |

Umbral elegido en validación interna: **0.45**.
<!-- RESULTADOS_FIN -->

Se exportan `results/metricas.csv`, `results/umbrales_validacion.csv`, `results/confusion.csv`, `results/predicciones.csv`, `results/resumen.json` y `results/modelo_y_umbral.joblib`.

## Evaluación y limitaciones
Separación temporal: 80% entrenamiento, 20% prueba; dentro del entrenamiento se reserva un período posterior para seleccionar el umbral. GridSearchCV usa folds expansivos. Se aplica un embargo de un día porque el objetivo es el día siguiente. La prueba final no participa en la selección de parámetros ni umbral.
El umbral se selecciona por F1 en validación interna. Optimizar F1 no garantiza precisión alta. Se documentan falsos positivos, falsos negativos, distribución de clases y ROC-AUC. Las nuevas variables exigen tres días consecutivos y pueden reducir el tamaño de la muestra. Las estaciones tienen cobertura desigual y los umbrales son académicos.

## Prueba de reproducibilidad
Eliminar `data/` y `results/` y ejecutar `python main.py`. Verificar que se regeneren `data/clima.sqlite` y `results/metricas.csv`. Requiere Internet. Los archivos NOAA no disponibles (404) se registran y omiten sin crear datos ficticios.
