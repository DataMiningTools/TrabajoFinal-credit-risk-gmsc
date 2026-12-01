# Conclusiones, límites y riesgos

## 1. ¿Qué puede concluirse?

- **Sí es posible ordenar a los clientes por riesgo de mora grave** con las 10 variables del dataset. En test: ROC-AUC 0.872 (IC95 [0.862, 0.881]) y average precision 0.414 [0.388, 0.439], contra 0.5 y 0.067 del baseline.
- **El 10% de clientes con mayor probabilidad concentra 55% de las moras** (tasa de mora 36.9% contra 6.7% del total, lift 5.5; validation). Con el 17% de clientes marcados se detecta cerca del 70%.
- **La preparación de datos pesó más que el algoritmo.** La regresión logística pasó de ROC-AUC 0.69 a 0.85 en CV solo al tratar los códigos 96/98 y los valores extremos. Entre los modelos de árboles las diferencias están dentro del ruido (AP 0.387 a 0.389 en CV; en validation LightGBM supera a RF por 0.009 de AP).
- **El balanceo de clases no ayudó** a ordenar y deformó las probabilidades (Brier 0.145 contra 0.050). Con probabilidades fieles se puede elegir el umbral según el uso.
- **Mejora frente al TP1, pero moderada.** Al mismo recall (0.789 en validation) hay 6.9% menos falsos positivos. En ranking, AP 0.414 contra 0.397 en test (sin IC de la diferencia).
- **Variables que más usa el modelo:** uso de líneas de crédito, atrasos de 30-59 y de 90+ días, y edad.
- **Clustering exploratorio:** dentro del grupo sin atrasos registrados se distinguen perfiles con diferente concentración de casos omitidos por el modelo final. Ayuda a describir una debilidad, no demuestra causas ni garantiza el mismo patrón en otra población. En el grupo 2 de validation solo hay 26 casos de mora.
- **Resultados de validation y test casi idénticos** (AUC 0.8716 contra 0.8721): sin señal de sobreajuste a validation.

## 2. ¿Qué no puede concluirse?

- **Causalidad.** SHAP y permutación muestran cómo usa el modelo los datos, no por qué un cliente cae en mora. Que la edad avanzada reduzca el riesgo estimado no significa que envejecer proteja.
- **Que el modelo cumpla con holgura el objetivo de recall de 0.70.** En test, el recall es 0.699, ligeramente por debajo de 0.700; el límite inferior del IC95 es 0.675.
- **Cuál escenario de umbral es el correcto.** Dependen de costos que el dataset no trae.
- **Qué significan los códigos 96/98.** No pudimos confirmarlo. Los tratamos como faltantes con un indicador porque su perfil (jóvenes, sin líneas abiertas, 56% de mora en train) no es el de un conteo de atrasos. Es una decisión, no un hecho.
- **Que LightGBM sea claramente mejor que Random Forest.** La diferencia es de 1 punto de AP en validation (ΔAP 0.0087, IC95 [0.0023, 0.0155]) y casi nula en AUC.
- **Que el modelo funcione en otra población, otro país u otra época.** El dataset no documenta cómo se recolectó ni tiene fechas.
- **Que las moras que el modelo no detecta se puedan detectar con otras variables.** El 40.1% de los falsos negativos no tenía señales visibles (sin atrasos y utilización baja). Es una hipótesis que falten variables, no la comprobamos.

## 3. Limitaciones de los datos y del modelo

- Dataset de Kaggle (Give Me Some Credit): 150,000 clientes, sin fechas ni documentación de la recolección. Solo se usó `cs-training.csv` porque es el único con etiqueta.
- Faltantes en `MonthlyIncome` (19.8%) con `DebtRatio` anómalo cuando falta (mediana 1,160 contra 0.30). No sabemos por qué.
- **96/98:** 183 filas en train y solo 46 en validation (22 moras), insuficientes para medir el desempeño en ese grupo.
- **Duplicados:** 371 filas repetidas en train; no se eliminaron. 126 filas de validation (0.56%) tienen copia exacta en train: riesgo pequeño de optimismo.
- **Optuna:** presupuesto distinto por modelo (20, 12 y 40 intentos) y varios óptimos en el borde del espacio de búsqueda (en LightGBM: `n_estimators`=600, `subsample`=0.602 y `learning_rate`=0.0142; en regresión logística: `C`=0.00104). Un espacio más amplio podría mejorar un poco; no se probó.
- **Validation se usó** para elegir entre cuatro modelos y para fijar los umbrales; el bootstrap no corrige esa selección.
- **Desempeño desigual entre grupos:** recall 0.785 en ≤30 años contra 0.539 en 61-70 con un solo umbral. Con atrasos altos casi todos son marcados y el AUC dentro del grupo baja (0.65 a 0.73). Los segmentos pequeños tienen mucha incertidumbre.
- **Precision baja:** de cada 100 clientes marcados en cobertura, 27 tienen mora real (test: 0.274). Varios falsos positivos tienen un perfil de riesgo real (entre quienes tienen utilización mayor que 0.75 y algún atraso, la mora es 36.2%).
- **Capacidad y costos supuestos:** el 10% y la razón de costos 5 a 1 se usaron como ejemplos de análisis; no hay referencia operativa real. La app pide el número de expedientes disponibles en cada lote y no fija un porcentaje por defecto.
- **La app** no tiene autenticación, ni registro, ni monitoreo, ni validación de rangos exhaustiva. Es una demo.

## 4. Riesgos de usar la solución fuera del contexto analizado

- **Uso de la edad en decisiones de crédito.** La edad es la 3.ª variable por SHAP. En varias jurisdicciones su uso en decisiones de crédito está regulado o restringido, y puede generar un trato desigual (el recall cambia con la edad). Antes de cualquier uso real hay que verificar la norma aplicable y evaluar un modelo sin edad (no lo hicimos). La solución se plantea para **priorizar revisiones**, no para aprobar ni rechazar créditos.
- **Cambio de población o de época.** Los umbrales y la calibración corresponden a esta muestra; con otra tasa de mora el umbral dejaría de significar lo mismo. Habría que recalibrar y monitorear.
- **Costos reales distintos a los supuestos.** Cambiarían el escenario adecuado.
- **Datos de entrada distintos.** Si otra fuente usa otros códigos para "sin dato" (como 96/98 aquí) o mide `DebtRatio` de otra forma, el pipeline los leería mal. La app permite un perfil con código 98 para mostrar cómo se trata.
- **Falsa seguridad:** un cliente con probabilidad baja no está libre de riesgo: el modelo no vio ninguna señal en el 40.1% de las moras que dejó pasar.
- **Sin evaluación en el tiempo ni de equidad completa:** solo se miraron segmentos por edad, utilización, ingreso y atrasos, no otros atributos.

## 5. Trabajo futuro razonable

1. Conseguir costos reales (o una capacidad real de revisión) para fijar el escenario por defecto.
2. Evaluar un modelo **sin edad** y medir cuánto se pierde.
3. Ampliar el espacio de Optuna y usar el mismo presupuesto para todos los modelos; repetir la CV con varias semillas.
4. Validar con datos de otro período u otra institución (validación externa) y recalibrar.
5. Averiguar con la fuente qué significan 96/98 y por qué `DebtRatio` es tan grande con ingreso faltante.
6. Probar una calibración explícita (isotónica o Platt) y medir si mejora el Brier.
7. Si se integra a un sistema real: exponer el pipeline como API, registrar las predicciones y monitorear el desplazamiento de datos.

## Declaración de uso de IA generativa

Se usó Claude (Anthropic) como apoyo técnico para organizar el código en `src/`, explorar alternativas de preparación, redactar borradores de la documentación y revisar la coherencia entre las cifras de los textos y las salidas de los notebooks. Las decisiones, las interpretaciones y las conclusiones son responsabilidad del grupo, que debe poder explicarlas y defenderlas con la evidencia del repositorio.
