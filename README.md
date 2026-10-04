# TP1 - Prediccion de riesgo crediticio

Proyecto del curso **Data Mining Tools** orientado a construir un flujo preliminar de Data Science para predecir riesgo de mora grave en clientes.

El trabajo utiliza el dataset **Give Me Some Credit** de Kaggle y corresponde al avance de **Trabajo Parcial 1 (TP1)**. El objetivo es analizar la calidad de los datos, realizar EDA, preparar un pipeline reproducible, comparar modelos preliminares y evaluar si es posible identificar clientes con mayor riesgo crediticio.

## Problema

La pregunta principal del proyecto es:

> Es posible predecir, a partir de informacion financiera e historial crediticio, si un cliente presentara una mora grave en los proximos dos anios?

Este es un problema de **clasificacion binaria**:

- `0`: el cliente no presento mora grave.
- `1`: el cliente si presento mora grave en los proximos dos anios.

El resultado se interpreta como una herramienta preliminar de alerta o priorizacion, no como una decision automatica de aprobacion o rechazo de credito.

## Dataset

Fuente: [Give Me Some Credit - Kaggle](https://www.kaggle.com/competitions/GiveMeSomeCredit)

Se utiliza el archivo:

```text
data/raw/cs-training.csv
```

Se trabaja con `cs-training.csv` porque contiene la variable objetivo necesaria para entrenar y evaluar modelos. El archivo de test de Kaggle no se utiliza en este TP1 porque no incluye etiquetas disponibles para evaluacion local.

Condiciones de uso: Kaggle indica que los datos estan sujetos a las reglas de la competencia, por lo que se usan con fines academicos dentro del curso.

## Estructura del repositorio

```text
TrabajoParcial-credit-risk-gmsc/
|-- data/
|   |-- raw/
|   |   `-- cs-training.csv
|   `-- processed/
|       `-- .gitkeep
|-- models/
|   `-- .gitkeep
|-- notebooks/
|   `-- TP1_credit_risk_gmsc.ipynb
|-- reports/
|   `-- figures/
|       `-- .gitkeep
|-- src/
|   `-- __init__.py
|-- README.md
|-- requirements.txt
`-- .gitignore
```

## Como ejecutar el proyecto

1. Crear un entorno virtual:

```bash
python -m venv .venv
```

2. Activar el entorno:

```bash
.venv\Scripts\activate
```

3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

4. Abrir Jupyter Notebook:

```bash
jupyter notebook
```

5. Ejecutar el notebook:

```text
notebooks/TP1_credit_risk_gmsc.ipynb
```

## Resultados preliminares

El dataset presenta una variable objetivo desbalanceada: la clase de mora grave representa una proporcion pequena del total. Por ello, la evaluacion no se basa solo en `accuracy`, sino tambien en `recall`, `precision`, `F1-score`, `ROC-AUC` y `Average Precision`.

En la evaluacion preliminar, Random Forest fue el mejor modelo entre las alternativas probadas. En test obtuvo aproximadamente:

- `ROC-AUC`: 0.869
- `Recall` para mora grave: 0.779
- `Average Precision`: 0.397
- `Precision` para mora grave: 0.220

El modelo detecta una proporcion importante de clientes con mora grave, pero todavia genera falsos positivos. Por eso se interpreta como una herramienta preliminar de priorizacion.

## Principales limitaciones

- No se documenta completamente el contexto de recoleccion de los datos.
- No se dispone de fechas para analizar cambios temporales.
- La variable objetivo esta desbalanceada.
- Existen valores extremos y posibles codificaciones especiales, como valores 96 y 98 en variables de atrasos.
- La precision para la clase positiva sigue siendo baja.

## Trabajo futuro hacia TF1

Para el Trabajo Final se propone:

- ajustar hiperparametros;
- analizar curvas precision-recall y umbrales de clasificacion;
- estudiar falsos positivos y falsos negativos;
- evaluar tratamiento de valores extremos y codificaciones 96/98;
- incorporar interpretabilidad con importancia de variables o SHAP;
- guardar el pipeline final;
- construir una demostracion simple, por ejemplo con Streamlit.
