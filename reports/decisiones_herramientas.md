# Matriz de decisiones de herramientas

El criterio fue usar cada herramienta solo si aporta algo concreto al problema. Las cifras salen de los notebooks 02 y 03.

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| EDA | pandas + matplotlib/seaborn | Reportes automáticos (por ejemplo ydata-profiling) | El enunciado pide un EDA guiado por preguntas con interpretación. Con 11 columnas, las preguntas concretas (¿qué pasa con `DebtRatio` si falta el ingreso? ¿cómo son las filas 96/98?) se responden con agrupaciones y gráficos propios; un reporte automático no las plantea |
| Preparación | scikit-learn `Pipeline` + `ColumnTransformer` + transformer propio (`CreditCleaner`) | Limpieza manual con pandas antes de dividir | Todo lo que se aprende (medianas, percentil de recorte, escalado) se ajusta solo con train o con el fold de entrenamiento: evita data leakage. El mismo objeto se guarda y se usa en la app, así que no hay código de preparación duplicado. Costo: más código que unas líneas de pandas |
| Modelamiento | LightGBM como modelo final; regresión logística como referencia lineal; RF y HistGradientBoosting como comparación | Solo regresión logística o solo Random Forest; redes neuronales | En CV, los tres modelos de árboles empatan dentro del ruido (AP 0.387 a 0.389) y la regresión logística queda algo atrás (AUC 0.852 contra 0.860). LightGBM tuneado tuvo el mejor AP en validation (0.4165) y es rápido (6.3 s la CV completa contra 15 a 16 s del RF). La diferencia con RF es pequeña; la elección es defendible, no obvia |
| Experimentación | Validación cruzada estratificada de 5 folds + Optuna (búsqueda) + MLflow (registro local en SQLite) | `GridSearchCV` / búsqueda manual; MLflow reemplazado por CSV | Optuna explora espacios de varias dimensiones (LightGBM tiene 7 hiperparámetros) con pocos intentos (40) mejor que una malla. MLflow guarda parámetros y métricas de cada corrida, y `reports/optuna_*.csv` deja una copia en el repositorio. Límite: el presupuesto fue distinto por modelo y varios óptimos quedaron en el borde del espacio de búsqueda |
| Interpretabilidad | SHAP (`TreeExplainer`) + importancia por permutación sobre AP | `feature_importances_` nativa de los árboles; LIME | SHAP da dirección y magnitud por cliente (se usa también en la app) y es exacto para árboles. La permutación es una segunda medida independiente: difieren en los atrasos de 90+, lo que muestra la necesidad de contrastar. `feature_importances_` no da dirección. LIME se descartó por ser menos estable y no aportar más que SHAP en árboles |
| Despliegue | Streamlit (`app/app.py`) | FastAPI; Docker | La demo la usa un analista: formulario para un cliente y carga de un CSV, con explicación visual, sin escribir código. Se ejecuta localmente y no depende de internet. FastAPI sería mejor para integrarlo a otro sistema, pero el enunciado pide una demostración utilizable, no infraestructura de producción. Docker no se usó: no era necesario para la demo local |

## Técnicas de la segunda mitad del curso que **no** se usaron (y por qué)

El enunciado pide incorporar una técnica adicional "cuando sea pertinente" y advierte que no se valora forzarla.

- **Clustering:** el problema es supervisado con etiqueta clara. Agrupar clientes no responde a la pregunta del proyecto ni mejoraría la predicción; solo sería una descripción que no usamos.
- **PCA / UMAP:** hay 10 variables (11 con el indicador), pocas y con significado de negocio. Reducir dimensión quitaría interpretabilidad (clave aquí) sin resolver un problema de dimensionalidad. Los modelos de árboles ya manejan las correlaciones.
- **Deep Learning / transfer learning:** son datos tabulares con 105,000 filas de entrenamiento. En ese contexto los modelos de árboles suelen igualar o superar a las redes y son más fáciles de explicar; no se probó una red, así que no podemos afirmar con evidencia propia que sería peor.

En su lugar, la técnica de la segunda mitad del curso que sí es pertinente y se usó es la **interpretabilidad con SHAP**, que responde a una necesidad real: explicar por qué se prioriza a cada cliente.
