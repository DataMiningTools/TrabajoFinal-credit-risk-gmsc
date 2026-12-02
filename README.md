# TF1 - Priorización de clientes por riesgo de mora grave

Proyecto Integrador de Data Science del curso Data Mining Tools (CC209), UPC. Este repositorio contiene la versión ampliada del notebook TP1 (`TP1_credit_risk_gmsc.ipynb`); la entrega original está preservada en el tag Git `tp1-entrega`. Incluye además el TF1: experimentación sistemática, evaluación con umbrales, interpretabilidad, análisis de errores y una demo en Streamlit.

**Integrantes:** Salvador Diaz Aguirre, Joaquín Arévalo Alcántara
**Docente:** Carlos Fernando Montoya Cubas

## Problema

> ¿Es posible predecir, a partir de la información financiera y el historial crediticio de un cliente, si tendrá mora grave en los próximos dos años?

Clasificación binaria. Variable objetivo `SeriousDlqin2yrs` (1 = mora grave, 6.68% de los clientes). La unidad de análisis es un cliente. El resultado se plantea como **apoyo para priorizar qué clientes revisar**, no como un sistema que apruebe o rechace créditos.

## Dataset

Give Me Some Credit (Kaggle): https://www.kaggle.com/competitions/GiveMeSomeCredit. Solo se usa `cs-training.csv` (150,000 filas, 12 columnas), el único archivo con etiqueta.

La versión actual del repositorio no incluye el CSV original. Se obtiene desde Kaggle, cuya página indica que el acceso a los datos está sujeto a las reglas de la competencia. Para reproducir el entrenamiento:

1. Iniciar sesión en Kaggle y aceptar las reglas de la competencia.
2. Descargar `cs-training.csv` desde la pestaña Data.
3. Guardarlo en `data/raw/cs-training.csv`.

El archivo `app/sample_clientes.csv` contiene 500 perfiles sintéticos sin etiquetas. Sirve para probar la interfaz y la priorización por cupo; no permite calcular métricas de evaluación. Las métricas del informe provienen de la partición del dataset original.

## Estructura del repositorio

```text
.
|-- app/
|   |-- app.py                       <- demo Streamlit
|   `-- sample_clientes.csv          <- 500 perfiles sintéticos para probar la app
|-- data/
|   |-- raw/                         <- aquí va cs-training.csv (no se sube a git)
|   `-- processed/manifest.json      <- tamaños y tasas de la partición
|-- models/
|   |-- credit_risk_pipeline.joblib  <- pipeline completo (limpieza + imputación + modelo)
|   |-- model_card.json              <- parámetros, umbrales y métricas en validation
|   `-- best_params.json             <- hiperparámetros elegidos en el notebook 02
|-- notebooks/
|   |-- TP1_credit_risk_gmsc.ipynb               <- TP1
|   |-- 02_experimentacion_tf1.ipynb             <- calidad, ablación, modelos, Optuna
|   `-- 03_evaluacion_interpretabilidad_tf1.ipynb <- umbrales, SHAP, errores, test
|-- reports/
|   |-- evolucion_TP1_TF1.md         <- tabla TP1 contra TF1 con evidencia
|   |-- decisiones_herramientas.md   <- matriz de herramientas
|   |-- conclusiones_TF1.md          <- qué se puede y qué no concluir, riesgos, IA
|   |-- checklist_rubrica_TF1.md
|   |-- arquitectura.mmd             <- diagrama (fuente Mermaid)
|   |-- *.csv, *.json                <- resultados de los experimentos
|   `-- figures/                     <- gráficos
|-- src/                             <- código reutilizable (config, data, preprocessing, modeling, ...)
|-- requirements.txt
`-- README.md
```

## Cómo ejecutarlo

Se necesita Python 3.11 o superior (los notebooks guardados se ejecutaron con Python 3.13; se recomienda 3.12). Los comandos se ejecutan desde la **raíz** del repositorio, salvo que se indique otra cosa.

1. Crear y activar un entorno virtual.

   Windows (PowerShell):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   macOS o Linux:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Descargar el dataset y dejarlo en `data/raw/` (ver arriba).
4. **Notebook 02** (experimentación; tarda unos 25 minutos por Optuna). Abrir Jupyter y ejecutar con *Restart & Run All*:
   ```bash
   jupyter lab
   ```
   Abrir `notebooks/02_experimentacion_tf1.ipynb`. Genera `reports/tf1_*.csv`, `reports/optuna_*.csv`, `models/best_params.json` y los registros de MLflow (`mlflow.db`, ignorado por git).
5. **Entrenar el modelo final** (ajusta solo con train, calcula umbrales con validation, no usa test):
   ```bash
   python -m src.train
   ```
   Genera `models/credit_risk_pipeline.joblib` y `models/model_card.json`.
6. **Notebook 03** (evaluación, SHAP, errores y test; unos minutos). Abrir `notebooks/03_evaluacion_interpretabilidad_tf1.ipynb` y ejecutar con *Restart & Run All*. Evalúa el modelo final en el mismo test examinado durante el TP y genera `reports/tf1_metricas_test.json` y el ejemplo sintético `app/sample_clientes.csv`.
7. **Demo:**
   ```bash
   streamlit run app/app.py
   ```
   Se abre en http://localhost:8501. No necesita internet. En un lote, escribe el número de expedientes que se pueden revisar; la app marca exactamente esa cantidad. El campo empieza vacío porque el dataset no informa una capacidad real.

Para ver los experimentos registrados: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Para puntuar un CSV por consola con la meta académica de cobertura: `python -m src.predict --input clientes.csv --escenario cobertura --output resultados.csv`. Para un cupo exacto de ejemplo: `python -m src.predict --input clientes.csv --cupo 50 --output resultados.csv`. El valor 50 debe reemplazarse por la capacidad del equipo que hará la revisión.

Todos los pasos aleatorios usan `random_state=42`. Los hiperparámetros de Optuna pueden dar resultados algo distintos en otra máquina o con otras versiones de las librerías; el modelo entregado en `models/` es el que se evaluó.

## Arquitectura

![Arquitectura](reports/figures/tf1_arquitectura.png)

Usuario (analista) → app Streamlit → pipeline guardado (limpieza `CreditCleaner` → imputación → LightGBM) → probabilidad → umbral del escenario → prioridad de revisión + explicación SHAP.

## Qué se hizo en el TF1

- **Calidad y preparación.** Tres hallazgos medidos solo con train: con ingreso faltante `DebtRatio` no es una razón (mediana 1,160 contra 0.30); los códigos 96/98 (183 filas en train) tienen 56.28% de mora; hay 371 filas repetidas. La preparación va dentro de un `Pipeline` con un transformer propio, sin data leakage.
- **Ablación (CV de 5 folds sobre train).** Recodificar 96/98 y recortar en p99 llevó la regresión logística de ROC-AUC 0.6948 a 0.8487; LightGBM casi no cambia. Indicador de ingreso faltante, `DebtRatio` faltante y total de atrasos no aportan (menos de 0.003 de AUC).
- **Modelos.** Baseline, regresión logística, Random Forest, HistGradientBoosting y LightGBM, sin `class_weight` (el balanceo no mejora el ranking y empeora el Brier de 0.050 a 0.146). Optuna con 20, 12 y 40 intentos; todo registrado en MLflow.
- **Selección.** LightGBM tuneado: AP 0.4165 en validation contra 0.4078 de RF y 0.4001 de la regresión logística. Bootstrap pareado contra RF: ΔAP 0.0087, IC95 [0.0023, 0.0155]; la ventaja es real pero pequeña.
- **Reglas de revisión.** La meta de cobertura de 70% proviene del TP y se alcanzó en validation; no garantiza ese recall en nuevos clientes. El 10% corresponde al primer decil del ranking y sirve para medir concentración de moras y lift; no representa una capacidad real ni un óptimo. La razón de costos 5 a 1 también es ilustrativa. En la app, la evaluación individual usa el corte ajustado para la meta académica del TP. Para un lote, el usuario indica cuántos expedientes puede revisar y se marcan exactamente los de mayor puntaje.
- **Interpretabilidad.** SHAP e importancia por permutación; variables principales: uso de líneas de crédito, atrasos y edad.
- **Clustering exploratorio.** KMeans identifica perfiles dentro del grupo sin atrasos y ayuda a localizar omisiones del modelo final; no modifica sus predicciones. K=3 se usa para describir perfiles, con la limitación de que K=2 tiene mejor silhouette.
- **Errores.** FP, FN, segmentos y casos concretos (ver notebook 03).

## Resultados

Ranking del modelo final en test y comparación con el TP1 (este conjunto ya se había examinado durante el TP):

| Modelo | ROC-AUC | Average precision | Brier |
|---|---|---|---|
| Baseline (clase mayoritaria) | 0.500 | 0.067 | 0.062 |
| TP1 (RF balanceado, reconstruido) | 0.869 | 0.397 | 0.144 |
| **Final (LightGBM)** | **0.872** [0.862, 0.881] | **0.414** [0.388, 0.439] | **0.049** |

Por escenario en test (umbral elegido en validation):

| Escenario | Umbral | Recall | Precision | % marcados | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Cobertura (por defecto) | 0.097 | 0.699 [0.675, 0.723] | 0.274 | 17.0 | 1,051 | 2,783 | 453 |
| Referencia 10% superior en validation | 0.171 | 0.554 [0.530, 0.580] | 0.371 | 10.0 | 833 | 1,410 | 671 |
| Costo (5 a 1, supuesto) | 0.150 | 0.590 [0.566, 0.613] | 0.353 | 11.2 | 887 | 1,627 | 617 |
| TP1 (umbral 0.5) | 0.500 | 0.799 | 0.212 | 25.2 | 1,202 | 4,461 | 302 |

Lectura: el modelo ordena un poco mejor que el TP1 y obtiene un Brier menor en esta muestra; el umbral se elige según la meta de revisión. El TP1 detecta más moras porque marca a muchos más clientes; al mismo recall, el modelo final tiene 6.9% menos falsos positivos (validation). En cobertura, el recall en test es 0.699: queda 0.001 por debajo de la meta nominal de 0.700; la estimación tiene incertidumbre. Detalle en `reports/conclusiones_TF1.md`.

### Corrección de cifras del TP1

La entrega original del TP1, preservada en el tag Git `tp1-entrega`, reportó para Random Forest recall 0.775 en validation y 0.779 en test. El notebook TP1 ampliado que aparece hoy en `main` muestra 0.791 y 0.798 al volver a ejecutarse; no representa las cifras de la entrega original. Al reconstruir el mismo modelo dentro del pipeline del TF1 salen 0.789 y 0.799 con ROC-AUC igual (0.869). No se determinó la causa de la diferencia; el TF1 compara contra el modelo reconstruido. Ver `reports/evolucion_TP1_TF1.md`.

## Limitaciones principales

- Sin fechas ni documentación de la recolección: no se sabe si funciona en otra población o época.
- No se pudo confirmar el significado de los códigos 96/98.
- Los costos de los escenarios son supuestos.
- La edad es una de las tres variables más influyentes; su uso en decisiones de crédito puede estar restringido. La solución es solo para priorizar revisiones.
- Precision baja (0.274 en cobertura) y 40.1% de las moras perdidas no tenían señal visible.
- Optuna: presupuesto distinto por modelo y óptimos en el borde del espacio de búsqueda.

Lista completa y riesgos: `reports/conclusiones_TF1.md`.

## Plan de contingencia de la demo

La app y el modelo corren en local y no necesitan internet. Antes de exponer, abrir y probar `streamlit run app/app.py` y dejar `data/processed/validation.csv` listo para la carga. Si falla la demo, las diapositivas de arquitectura y priorización permiten explicar el flujo y los resultados medidos; el repositorio conserva el código y los artefactos para verificarlos después.

## Declaración de uso de IA generativa

Se usó Claude (Anthropic) como apoyo técnico para organizar el código, redactar borradores de documentación y revisar la coherencia entre cifras y salidas. El análisis, las interpretaciones y las conclusiones son responsabilidad del grupo. Detalle en `reports/conclusiones_TF1.md`.

## Checklist de la rúbrica

Ver `reports/checklist_rubrica_TF1.md`.
