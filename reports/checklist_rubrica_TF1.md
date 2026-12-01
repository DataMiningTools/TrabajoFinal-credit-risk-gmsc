# Checklist de la rúbrica del TF1 (20 pts)

Estado: `[ ]` pendiente · `[~]` en curso · `[x]` listo. Se actualiza a medida que avanzamos.

| # | Criterio (pts) | Qué se entrega | Dónde vive | Estado |
|---|---|---|---|---|
| 1 | Evolución respecto al TP1 (2) | Tabla TP1 vs TF1 con motivo de cada cambio | `reports/evolucion_TP1_TF1.md` | [x] |
| 2 | Flujo completo y calidad técnica (3) | Limpieza en `FunctionTransformer`/transformer propio + pipeline en código reutilizable | `src/` | [x] |
| 3 | Experimentación y comparación (3) | CV, ajuste de hiperparámetros, tracking de experimentos, comparación justa | `notebooks/02_*`, `src/` | [x] |
| 4 | Evaluación y análisis de errores (3) | Umbral/escenarios, FP y FN, segmentos, hipótesis vs evidencia | `notebooks/03_*` | [x] |
| 5 | Interpretabilidad (2) | SHAP / importancia, lectura crítica y precauciones | `notebooks/03_*` | [x] |
| 6 | Decisiones de herramientas (2) | Matriz necesidad / elegida / alternativa / justificación | `reports/decisiones_herramientas.md` | [x] |
| 7 | Aplicación / despliegue (3) | Demo conectada al pipeline guardado | `app/` + `models/` | [x] |
| 8 | Reproducibilidad y documentación (2) | README final, requirements, artefactos, instrucciones | raíz | [x] |

## Otros puntos que pide el enunciado (no tienen puntaje propio, pero se revisan)

- [x] Técnica adicional de la 2.ª mitad del curso: KMeans para estudiar perfiles y errores en el grupo sin atrasos (notebook 03, sección 3.1)
- [x] Diagrama de arquitectura (usuario → app → preprocesamiento → modelo → resultado)
- [x] Conclusiones: qué se puede y qué no se puede concluir, riesgos fuera de contexto, trabajo futuro
- [x] Declaración breve del uso de IA generativa
- [ ] Presentación final en PDF/PPTX (12 min con demo + 5 min de preguntas)
- [~] Plan de contingencia de la demo (está en el README; falta grabar el video de respaldo)

## Decisiones abiertas

- Regla de revisión de la app: en un cliente se muestra el corte ajustado para la meta académica de cobertura del TP; en un lote se pide un cupo explícito y se priorizan exactamente esos expedientes. El dataset no informa capacidad ni costos reales; el 10% del análisis corresponde al primer decil del ranking.
- Cifras del TP1: corregidas en el README y en `reports/evolucion_TP1_TF1.md` (0.775/0.779 en el notebook del TP1; 0.789/0.799 al reconstruirlo).
