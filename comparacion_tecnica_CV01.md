# CV01 — Comparación técnica y análisis de resultados

## 1. Resumen ejecutivo

El mejor resultado registrado corresponde a EfficientNet-B0 mediante Feature Extraction: 91,09 % de accuracy y 90,97 % de F1 macro en el conjunto de test de Oxford-IIIT Pet. El Fine-Tuning de EfficientNet-B0 alcanza 91,03 % de accuracy y 90,86 % de F1 macro. La diferencia es mínima y favorece ligeramente a Feature Extraction.

La recomendación para la versión actual del portfolio es conservar EfficientNet-B0 Feature Extraction como modelo principal, sin afirmar que sea estadísticamente superior hasta repetir el experimento con varias semillas.

## 2. Dataset y configuración

| Elemento | Configuración |
|---|---|
| Dataset | Oxford-IIIT Pet |
| Número de clases | 37 |
| Train | 3.128 imágenes |
| Validation | 552 imágenes |
| Test | 3.669 imágenes |
| Entrada | 224 × 224 × 3 |
| Batch size | 32 |
| Semilla del split | 42 |
| Pesos transferidos | ImageNet |
| Normalización de modelos preentrenados | Media/std de ImageNet |

El conjunto de test se mantiene separado de las decisiones de entrenamiento.

## 3. Comparación global

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|---:|
| CNN personalizada | 0,3077 | 0,3349 | 0,3082 | 0,2965 | 0,2962 |
| ResNet18 Feature Extraction | 0,8790 | 0,8819 | 0,8783 | 0,8776 | 0,8782 |
| ResNet18 Fine-Tuning | 0,8801 | 0,8831 | 0,8793 | 0,8785 | 0,8791 |
| EfficientNet-B0 Feature Extraction | **0,9109** | 0,9146 | **0,9103** | **0,9097** | **0,9104** |
| EfficientNet-B0 Fine-Tuning | 0,9103 | **0,9161** | 0,9093 | 0,9086 | 0,9095 |

### Lectura de las métricas
- Accuracy: proporción total de predicciones correctas.
- Precision macro: media de precisión por clase, con el mismo peso para cada clase.
- Recall macro: media de recall por clase.
- F1 macro: media del F1 por clase; útil para observar el comportamiento sin dejar que las clases grandes dominen.
- F1 weighted: media ponderada por el soporte de cada clase.

## 4. CNN personalizada frente a transferencia de aprendizaje

La CNN personalizada alcanza 30,77 % de accuracy. ResNet18 y EfficientNet-B0 superan ampliamente este resultado. La diferencia es coherente con la ventaja de partir de filtros y representaciones visuales aprendidas durante el preentrenamiento en ImageNet.

La CNN sigue siendo útil como baseline didáctica: permite estudiar convoluciones, pooling, activaciones, regularización y entrenamiento desde cero. No es el modelo seleccionado para este dataset.

## 5. ResNet18: Feature Extraction frente a Fine-Tuning

| Estrategia | Parámetros entrenables | Accuracy |
|---|---:|---:|
| Feature Extraction | 18.981 | 87,90 % |
| Fine-Tuning | 8.412.709 | 88,01 % |

El Fine-Tuning solo aumenta 0,11 puntos porcentuales de accuracy. En este experimento, la mejora es muy pequeña en relación con el incremento de parámetros entrenables. Feature Extraction es una alternativa sencilla y eficiente en entrenamiento.

## 6. EfficientNet-B0: Feature Extraction frente a Fine-Tuning

| Estrategia | Parámetros totales | Parámetros entrenables | Accuracy | F1 macro |
|---|---:|---:|---:|---:|
| Feature Extraction | 4.054.945 | 47.397 | **91,09 %** | **90,97 %** |
| Fine-Tuning | 4.054.945 | 1.176.789 | 91,03 % | 90,86 % |

El Fine-Tuning descongeló `features[7]` (último stage MBConv) y `features[8]` (convolución final 1×1), además del clasificador. Se mantuvieron congeladas las estadísticas de BatchNorm.

El número de parámetros entrenables aumenta aproximadamente 24,8 veces. Sin embargo:
- accuracy baja 0,06 puntos porcentuales;
- recall macro baja 0,10 puntos porcentuales;
- F1 macro baja 0,11 puntos porcentuales;
- precision macro sube 0,15 puntos porcentuales.

El Fine-Tuning no ofrece una mejora global consistente en este experimento. La mayor precisión macro indica que puede mejorar ligeramente la precisión media por clase mientras empeora otras métricas; no es contradictorio.

## 7. Evolución del entrenamiento Fine-Tuning EfficientNet-B0

Configuración:
- 20 épocas;
- Adam;
- learning rate backbone: 1e-5;
- learning rate classifier: 1e-4;
- weight decay: 1e-4;
- ReduceLROnPlateau, factor 0,5 y patience 3;
- CrossEntropyLoss.

Resultados finales de entrenamiento:
- Train Accuracy en época 20: 97,06 %.
- Validation Accuracy en época 20: 91,67 %.
- Mejor Validation Loss: 0,2258, época 17.
- Validation Loss en época 20: 0,2395.

La brecha entre train y validation y el deterioro de validation loss tras la época 17 son indicios compatibles con sobreajuste. El checkpoint se seleccionó por menor validation loss, no por mayor accuracy.

## 8. Por qué Feature Extraction puede ser suficiente

El backbone preentrenado ya contiene representaciones visuales transferibles. El clasificador final se adapta a las 37 clases sin modificar los filtros del extractor. Con un conjunto de entrenamiento de 3.128 imágenes, esta estrategia puede ofrecer una relación favorable entre capacidad de adaptación y riesgo de sobreajuste.

El Fine-Tuning permite adaptar las características internas, pero aumenta la libertad del modelo para ajustarse a los datos de entrenamiento. No garantiza una mejora en datos no vistos.

Estas explicaciones son interpretaciones plausibles de los resultados, no una demostración causal.

## 9. Análisis de errores pendiente de completar con el notebook

El análisis debe documentar:
1. Las clases con menor F1 y su soporte.
2. Los pares de clases que más se confunden.
3. Errores de alta confianza y baja confianza.
4. Ejemplos de imágenes ambiguas, ocluidas, pequeñas, borrosas o con fondos complejos.
5. Diferencias por clase entre Feature Extraction y Fine-Tuning.
6. Si una diferencia agregada procede de mejoras en unas clases y pérdidas en otras.

No debe inferirse similitud visual entre razas solo a partir de una matriz de confusión; hay que inspeccionar las imágenes.

## 10. Comparación de coste computacional pendiente de medir

El número de parámetros no basta para deducir la velocidad de inferencia. El notebook mide en el equipo local:
- latencia media por imagen;
- throughput en imágenes por segundo;
- memoria GPU pico;
- tamaño del checkpoint.

Para comparar modelos justamente, deben utilizarse el mismo hardware, resolución, batch size, precisión numérica, número de calentamientos y protocolo de medición. Los tiempos pueden variar con la carga de la GPU y del sistema.

## 11. Conclusión

EfficientNet-B0 Feature Extraction es la configuración seleccionada para el portfolio con los resultados actuales. Obtiene el mayor accuracy y F1 macro registrados, con un número muy inferior de parámetros entrenables frente a su variante Fine-Tuning.

La conclusión correcta no es que Fine-Tuning sea inútil, sino que no aportó una mejora medible en este experimento concreto. Otra cantidad de datos, dominio visual, estrategia de descongelación o tasa de aprendizaje podría cambiar el resultado.

## 12. Trabajo futuro
- Repetir experimentos con varias semillas y reportar media y desviación estándar.
- Medir coste computacional de forma homogénea.
- Inspeccionar errores por clase y ejemplos individuales.
- Evaluar calibración y, si fuera necesario, técnicas de calibración en validation.
- Mantener test como evaluación final y no usarlo para seleccionar hiperparámetros.
