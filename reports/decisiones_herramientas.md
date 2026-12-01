# Matriz de decisiones de herramientas

Las celdas marcadas *(propuesta)* son candidatas que todavía hay que confirmar con evidencia del proyecto. Una herramienta solo entra si aporta algo concreto al problema.

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| EDA | pandas + matplotlib/seaborn | _por decidir_ | _por completar_ |
| Preparación | scikit-learn `Pipeline` + `ColumnTransformer` + transformer propio *(propuesta)* | Limpieza manual con pandas | _por completar_ |
| Modelamiento | _por decidir_ (LogReg, Random Forest, boosting) | _por decidir_ | _por completar_ |
| Experimentación | Validación cruzada + _por decidir_ (Optuna / MLflow) | Búsqueda manual / GridSearchCV | _por completar_ |
| Interpretabilidad | _por decidir_ (SHAP / importancia por permutación) | _por decidir_ | _por completar_ |
| Despliegue | _por decidir_ (Streamlit / FastAPI) | _por decidir_ | _por completar_ |
