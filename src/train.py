"""Entrenamiento temporal, selección de umbral sin usar test y métricas reales."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'clima.sqlite'
OUT = ROOT / 'results'
FEATURES = ['estacion', 'temp_c', 'max_c', 'min_c', 'mes',
            'temp_dia_anterior', 'variacion_temp', 'promedio_3_dias', 'amplitud_3_dias']


def metricas(y, prob, umbral):
    pred = (np.asarray(prob) >= umbral).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else None}


def construir_pipeline():
    """Las transformaciones se ajustan dentro de cada fold, evitando fuga."""
    numericas = ['temp_c', 'max_c', 'min_c', 'mes',
                'temp_dia_anterior', 'variacion_temp', 'promedio_3_dias', 'amplitud_3_dias']
    pre = ColumnTransformer([
        ('numericas', Pipeline([('imputar', SimpleImputer(strategy='median')),
                               ('escalar', StandardScaler())]), numericas),
        ('estacion', OneHotEncoder(handle_unknown='ignore'), ['estacion'])
    ])
    return Pipeline([('pre', pre), ('modelo', LogisticRegression(
        max_iter=2000, class_weight='balanced', random_state=42))])


def cv_temporal(datos, folds=3):
    """Folds expansivos por fechas, con embargo de 1 día por etiqueta t+1."""
    dias = np.array(sorted(datos['fecha'].unique()))
    limites = np.linspace(int(len(dias) * 0.4), len(dias), folds + 1, dtype=int)
    splits = []
    for i in range(folds):
        entrenamiento = np.flatnonzero(datos.fecha.isin(dias[:max(0, limites[i]-1)]))
        validacion = np.flatnonzero(datos.fecha.isin(dias[limites[i]:limites[i+1]]))
        if not len(entrenamiento) or not len(validacion):
            raise ValueError('Fechas insuficientes para validación cruzada temporal')
        if datos.iloc[entrenamiento]['extremo_manana'].nunique() < 2:
            raise ValueError('Un fold de entrenamiento no contiene ambas clases')
        splits.append((entrenamiento, validacion))
    return splits


def main():
    if not DB.exists():
        raise FileNotFoundError('Primero ejecutar python -m src.pipeline')
    engine = create_engine(f'sqlite:///{DB}')
    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(text('SELECT * FROM features_ml ORDER BY fecha, estacion'), conn)
    finally:
        engine.dispose()
    df['fecha'] = pd.to_datetime(df['fecha'])
    dias = np.array(sorted(df['fecha'].unique()))
    if len(dias) < 100:
        raise ValueError('Se necesitan al menos 100 fechas válidas')

    # 1. Prueba final: 20% de fechas posteriores. No se usa para seleccionar nada.
    fecha_test = dias[int(len(dias) * .8)]
    train = df[df.fecha < fecha_test - pd.Timedelta(days=1)].copy()
    test = df[df.fecha >= fecha_test].copy()

    # 2. Validación interna para elegir umbral. Desarrollo termina antes de validación.
    dias_train = np.array(sorted(train.fecha.unique()))
    fecha_val = dias_train[int(len(dias_train) * .8)]
    desarrollo = train[train.fecha < fecha_val - pd.Timedelta(days=1)].copy()
    validacion = train[train.fecha >= fecha_val].copy()
    if desarrollo.extremo_manana.nunique() < 2:
        raise ValueError('Desarrollo sin ambas clases; revisar distribución temporal')
    if validacion.extremo_manana.nunique() < 2:
        raise ValueError('Validación interna sin ambas clases; revisar período')

    # 3. GridSearchCV únicamente sobre desarrollo.
    grid = GridSearchCV(construir_pipeline(), {'modelo__C': [0.1, 1, 10]},
                        cv=cv_temporal(desarrollo), scoring='f1',
                        refit=True, error_score='raise')
    grid.fit(desarrollo[FEATURES], desarrollo.extremo_manana)

    # 4. Umbral seleccionado sobre validación interna, no sobre test.
    prob_val = grid.best_estimator_.predict_proba(validacion[FEATURES])[:, 1]
    candidatos = np.arange(.30, .91, .05).round(2)
    comparacion = pd.DataFrame([
        {'umbral': float(u), **metricas(validacion.extremo_manana, prob_val, u)}
        for u in candidatos
    ])
    # En empates de F1, elegir el mayor umbral (menos alertas).
    elegido = comparacion.sort_values(['f1', 'umbral'], ascending=[False, False]).iloc[0]
    umbral = float(elegido['umbral'])

    # 5. Reajuste final con todas las fechas de entrenamiento; test permanece intacto.
    final = construir_pipeline().set_params(**grid.best_params_)
    final.fit(train[FEATURES], train.extremo_manana)
    prob_train = final.predict_proba(train[FEATURES])[:, 1]
    prob_test = final.predict_proba(test[FEATURES])[:, 1]
    m_train = metricas(train.extremo_manana, prob_train, umbral)
    m_test = metricas(test.extremo_manana, prob_test, umbral)
    m_base = metricas(test.extremo_manana, prob_test, .5)

    OUT.mkdir(exist_ok=True)
    comparacion.to_csv(OUT / 'umbrales_validacion.csv', index=False)
    pd.DataFrame([{'conjunto': 'entrenamiento', **m_train},
                  {'conjunto': 'prueba_umbral_optimizado', **m_test},
                  {'conjunto': 'prueba_umbral_050', **m_base}]).to_csv(OUT / 'metricas.csv', index=False)
    pred_test = (prob_test >= umbral).astype(int)
    matriz = confusion_matrix(test.extremo_manana, pred_test, labels=[0, 1])
    pd.DataFrame(matriz, index=['real_no', 'real_si'],
                 columns=['pred_no', 'pred_si']).to_csv(OUT / 'confusion.csv')
    pd.DataFrame({'fecha': test.fecha.dt.strftime('%Y-%m-%d'),
                  'estacion': test.estacion, 'real': test.extremo_manana,
                  'probabilidad': prob_test, 'prediccion': pred_test}).to_csv(
                      OUT / 'predicciones.csv', index=False)
    resumen = {'umbral_elegido': umbral, 'mejores_parametros': grid.best_params_,
               'f1_cv_desarrollo': float(grid.best_score_),
               'f1_validacion_umbral': float(elegido['f1']),
               'fecha_inicio_validacion': str(pd.Timestamp(fecha_val).date()),
               'fecha_inicio_test': str(pd.Timestamp(fecha_test).date()),
               'filas_train': len(train), 'filas_test': len(test),
               'positivos_train': int(train.extremo_manana.sum()),
               'positivos_test': int(test.extremo_manana.sum()),
               'metricas_train': m_train, 'metricas_test': m_test,
               'metricas_test_umbral_050': m_base, 'matriz_confusion': matriz.tolist()}
    (OUT / 'resumen.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding='utf-8')
    joblib.dump({'pipeline': final, 'umbral': umbral}, OUT / 'modelo_y_umbral.joblib')
    print('Mejores hiperparámetros:', grid.best_params_)
    print('F1 validación cruzada:', round(grid.best_score_, 3))
    print('Umbral elegido con validación interna:', umbral)
    print('Métricas reales:')
    print(pd.read_csv(OUT / 'metricas.csv').to_string(index=False))
    print('Matriz de confusión:', matriz.tolist())

    # 6. README existe antes de entrenar; actualizamos solo su sección de resultados.
    readme = ROOT / 'README.md'
    texto = readme.read_text(encoding='utf-8')
    inicio, fin = '<!-- RESULTADOS_INICIO -->', '<!-- RESULTADOS_FIN -->'
    if inicio not in texto or fin not in texto:
        raise ValueError('Faltan marcadores de resultados en README')
    filas = ['| Conjunto | Accuracy | Precision | Recall | F1 | ROC-AUC |',
             '|---|---:|---:|---:|---:|---:|']
    for nombre, m in [('Entrenamiento', m_train), ('Prueba optimizado', m_test),
                      ('Prueba umbral 0.50', m_base)]:
        vals = ['N/D' if m[k] is None else f'{m[k]:.3f}'
                for k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']]
        filas.append('| ' + nombre + ' | ' + ' | '.join(vals) + ' |')
    filas.append(f'\nUmbral elegido en validación interna: **{umbral:.2f}**.')
    antes, resto = texto.split(inicio, 1)
    _, despues = resto.split(fin, 1)
    readme.write_text(antes + inicio + '\n' + '\n'.join(filas) + '\n' + fin + despues,
                      encoding='utf-8')
    print('README actualizado con métricas reales')


if __name__ == '__main__':
    main()
