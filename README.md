# TP1 - Predicción de riesgo crediticio

Trabajo Parcial 1 (TP1) del curso Data Mining Tools. Construimos un primer flujo completo de ciencia de datos para predecir si un cliente tendrá mora grave: análisis exploratorio, revisión de calidad de datos, preprocesamiento reproducible, un baseline y dos modelos.

**Integrantes:** Salvador Diaz Aguirre, Joaquín Arévalo Alcántara  
**Fecha:** octubre de 2026

## Problema

La pregunta del proyecto es:

> ¿Es posible predecir, a partir de la información financiera y el historial crediticio de un cliente, si tendrá mora grave en los próximos dos años?

Es un problema de clasificación binaria. La variable objetivo, SeriousDlqin2yrs, vale 0 si el cliente no tuvo mora grave y 1 si la tuvo. La unidad de análisis es un cliente.

Pensamos el resultado como apoyo para priorizar qué clientes revisar, no como un sistema que apruebe o rechace créditos por sí solo.

## Dataset

Usamos Give Me Some Credit, de Kaggle: https://www.kaggle.com/competitions/GiveMeSomeCredit

Trabajamos solo con cs-training.csv (150,000 filas y 12 columnas), porque es el único archivo que trae la variable objetivo. El archivo de test de Kaggle no tiene etiquetas, así que no sirve para evaluar por nuestra cuenta.

**El dataset no está incluido en este repositorio.** Kaggle indica que los datos se rigen por las reglas de la competencia, y los usamos solo con fines académicos. Para ejecutar el proyecto hay que descargarlo:

1. Iniciar sesión en Kaggle y aceptar las reglas de la competencia.
2. Descargar cs-training.csv desde la pestaña Data.
3. Guardarlo en data/raw/cs-training.csv.

## Estructura del repositorio

```text
TrabajoParcial-credit-risk-gmsc/
|-- data/
|   |-- raw/            <- aquí va cs-training.csv (no se sube a git)
|   `-- processed/
|-- models/
|-- notebooks/
|   `-- TP1_credit_risk_gmsc.ipynb
|-- reports/
|   `-- figures/
|-- src/
|-- README.md
|-- requirements.txt
`-- .gitignore
```

Las carpetas models, src y reports están vacías por ahora; las vamos a usar en el Trabajo Final.

## Cómo ejecutarlo

Se necesita Python 3.10 o superior.

1. Crear y activar un entorno virtual.

   En Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
   En macOS o Linux:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Descargar el dataset y dejarlo en data/raw/ (ver la sección anterior).

4. Abrir Jupyter y ejecutar el notebook completo (Restart & Run All):
   ```bash
   jupyter notebook
   ```
   El notebook está en notebooks/TP1_credit_risk_gmsc.ipynb. La ruta de los datos es relativa a esa carpeta, así que hay que abrirlo desde ahí.

Todos los pasos aleatorios usan random_state=42, por lo que los resultados deberían repetirse.

## Qué hicimos

- **EDA y calidad de datos.** Revisamos faltantes, valores extremos, duplicados y valores raros. Hallazgos principales: la mora grave es solo 6.68% de los clientes; MonthlyIncome tiene 19.82% de faltantes; hay una edad igual a 0; y los valores 96 y 98 aparecen en 269 filas de las variables de atrasos, con 54.65% de mora frente a 6.60% en el resto.
- **Preprocesamiento.** Pipeline y ColumnTransformer de scikit-learn: MonthlyIncome se imputa con la mediana, NumberOfDependents con 0 (supuesto de negocio) y las variables se escalan. Todo se ajusta solo con train.
- **Separación.** 70% train, 15% validation y 15% test, estratificada por la variable objetivo.
- **Modelos.** Un DummyClassifier como baseline, regresión logística y Random Forest, ambos con class_weight balanceado.
- **Evaluación.** Como la clase positiva es pequeña, no nos basamos en accuracy sino en recall, precision, F1, ROC-AUC y average precision. Los modelos se compararon en validation y el mejor se evaluó una sola vez en test.

## Resultados

Comparación en validation:

| Modelo | ROC-AUC | Average Precision | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Baseline (siempre "sin mora") | 0.500 | 0.067 | 0.000 | 0.000 | 0.000 |
| Regresión logística | 0.798 | 0.323 | 0.652 | 0.176 | 0.278 |
| Random Forest | 0.869 | 0.399 | 0.775 | 0.217 | 0.339 |

Random Forest en test: ROC-AUC 0.869, average precision 0.397, recall 0.779 y precision 0.220. Los resultados son casi iguales a los de validation.

El modelo detecta cerca de ocho de cada diez casos de mora grave, pero tiene muchos falsos positivos: de cada cinco clientes que marca como riesgo, solo uno tuvo mora grave. Parte de esto se debe a usar class_weight balanceado con el umbral de 0.5, que favorece al recall.

## Limitaciones

- No hay documentación de cómo se recolectaron los datos, y tampoco fechas para analizar cambios en el tiempo.
- No sabemos de qué población vienen los datos, así que no podemos asegurar que el modelo funcione en otro contexto.
- No confirmamos qué significan los códigos 96 y 98; por ahora se documentan y se mantienen.
- Hay valores extremos en variables financieras que pueden afectar a la regresión logística.
- La precision es baja, el umbral no está ajustado y no hicimos búsqueda de hiperparámetros.
- Hay 609 filas repetidas (sin contar la columna índice) que dejamos sin revisar.

## Próximos pasos (Trabajo Final)

- Ajustar el umbral con la curva precision-recall, según el costo de cada tipo de error.
- Decidir qué hacer con las filas 96/98 y probar RobustScaler o recorte de valores extremos en la regresión logística.
- Probar un indicador de ingreso faltante y revisar las filas repetidas.
- Buscar hiperparámetros y probar Gradient Boosting.
- Analizar la importancia de variables (por ejemplo con SHAP) y los errores por segmentos de clientes.
- Mover las reglas de limpieza a un FunctionTransformer, guardar el pipeline final y armar una demo simple en Streamlit.