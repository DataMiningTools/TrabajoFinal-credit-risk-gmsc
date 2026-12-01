# Checklist de la rúbrica del TF1 (20 pts)

Estado: `[ ]` pendiente · `[~]` en curso · `[x]` listo. Se actualiza a medida que avanzamos.

| # | Criterio (pts) | Qué se entrega | Dónde vive | Estado |
|---|---|---|---|---|
| 1 | Evolución respecto al TP1 (2) | Tabla TP1 vs TF1 con motivo de cada cambio | `reports/evolucion_TP1_TF1.md` | [ ] |
| 2 | Flujo completo y calidad técnica (3) | Limpieza en `FunctionTransformer`/transformer propio + pipeline en código reutilizable | `src/` | [ ] |
| 3 | Experimentación y comparación (3) | CV, ajuste de hiperparámetros, tracking de experimentos, comparación justa | `notebooks/02_*`, `src/` | [ ] |
| 4 | Evaluación y análisis de errores (3) | Umbral/escenarios, FP y FN, segmentos, hipótesis vs evidencia | `notebooks/03_*` | [ ] |
| 5 | Interpretabilidad (2) | SHAP / importancia, lectura crítica y precauciones | `notebooks/03_*` | [ ] |
| 6 | Decisiones de herramientas (2) | Matriz necesidad / elegida / alternativa / justificación | `reports/decisiones_herramientas.md` | [ ] |
| 7 | Aplicación / despliegue (3) | Demo conectada al pipeline guardado | `app/` + `models/` | [ ] |
| 8 | Reproducibilidad y documentación (2) | README final, requirements, artefactos, instrucciones | raíz | [ ] |

## Otros puntos que pide el enunciado (no tienen puntaje propio, pero se revisan)

- [ ] Técnica adicional de la 2.ª mitad del curso, solo si se justifica (o justificar por qué no)
- [ ] Diagrama de arquitectura (usuario → app → preprocesamiento → modelo → resultado)
- [ ] Conclusiones: qué se puede y qué no se puede concluir, riesgos fuera de contexto, trabajo futuro
- [ ] Declaración breve del uso de IA generativa
- [ ] Presentación final en PDF/PPTX (12 min con demo + 5 min de preguntas)
- [ ] Plan de contingencia de la demo (que no dependa de internet)

## Decisiones abiertas

- Umbral / escenario por defecto en la app: depende del caso de uso (capacidad de revisión, costo de FP vs FN). El dataset no trae costos.
- Corregir cifras del README del TP1 (recall RF: README 0.791/0.798 vs notebook 0.775/0.779).
