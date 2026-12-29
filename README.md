# CV01 — Clasificación de imágenes con Computer Vision

## Objetivo
Proyecto práctico de clasificación multiclase con Oxford-IIIT Pet (37 categorías). Se comparan una CNN entrenada desde cero y dos arquitecturas preentrenadas mediante transferencia de aprendizaje: ResNet18 y EfficientNet-B0.

El objetivo no es solo obtener una accuracy elevada, sino comprender el flujo de trabajo: preparación de datos, entrenamiento, transferencia de aprendizaje, fine-tuning, evaluación, análisis de errores y coste computacional.

## Dataset y protocolo
- Dataset: Oxford-IIIT Pet.
- Clases: 37 razas de perros y gatos.
- Train: 3.128 imágenes.
- Validation: 552 imágenes.
- Test: 3.669 imágenes.
- División train/validation: 85/15 sobre el conjunto trainval, semilla 42.
- Tamaño de entrada: 224 × 224 RGB.
- Modelos preentrenados: normalización ImageNet.
- El conjunto test se reserva para evaluación final.

## Resultados en test

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|---:|
| CNN personalizada | 30,77 % | 33,49 % | 30,82 % | 29,65 % | 29,62 % |
| ResNet18 Feature Extraction | 87,90 % | 88,19 % | 87,83 % | 87,76 % | 87,82 % |
| ResNet18 Fine-Tuning | 88,01 % | 88,31 % | 87,93 % | 87,85 % | 87,91 % |
| EfficientNet-B0 Feature Extraction | **91,09 %** | 91,46 % | **91,03 %** | **90,97 %** | **91,04 %** |
| EfficientNet-B0 Fine-Tuning | 91,03 % | **91,61 %** | 90,93 % | 90,86 % | 90,95 % |

Las métricas se presentan con cuatro decimales en los archivos JSON originales; la tabla se expresa como porcentaje para facilitar su lectura.

## Conclusiones principales
1. La CNN personalizada sirve como baseline, pero queda muy por debajo de los modelos preentrenados. Esto ilustra el valor de transferir representaciones aprendidas con grandes conjuntos de datos.
2. ResNet18 obtiene un salto importante frente a la CNN desde cero.
3. En este experimento, EfficientNet-B0 Feature Extraction alcanza el mejor accuracy y F1 macro.
4. El fine-tuning de ResNet18 apenas modifica el resultado respecto a Feature Extraction.
5. El fine-tuning de EfficientNet-B0 tampoco aporta una mejora global: 91,03 % frente a 91,09 % de accuracy. La diferencia es muy pequeña y no demuestra superioridad estadística de ninguna configuración.
6. Para EfficientNet-B0, Feature Extraction entrena 47.397 parámetros; Fine-Tuning entrena 1.176.789. El segundo experimento aumenta notablemente los parámetros adaptables sin traducirse en una mejora del test.

## Estructura relevante

```text
CV01-clasificacion-imagenes/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── exploracion_datos.ipynb
│   ├── fundamentos_cnn.ipynb
│   └── CV01_analisis_errores_y_comparacion.ipynb
├── scripts/
├── src/
│   ├── datos/
│   ├── modelos/
│   ├── entrenamiento/
│   ├── evaluacion/
│   └── utilidades/
├── checkpoints/
├── resultados/
└── README.md
```

## Ejecución

Desde la raíz del proyecto y con el entorno virtual activado:

```powershell
python -m scripts.entrenar_cnn
python -m scripts.entrenar_resnet18
python -m scripts.entrenar_efficientnet_b0
```

Los nombres de scripts anteriores son orientativos: utiliza los nombres reales presentes en `scripts/` para los experimentos ya ejecutados.

Evaluación EfficientNet:

```powershell
python -m scripts.evaluar_efficientnet_b0
python -m scripts.evaluar_efficientnet_b0_finetuning
```

Abrir Jupyter desde la raíz del proyecto:

```powershell
jupyter notebook
```

Después abre el notebook de análisis y ejecuta todas las celdas en orden.

## Análisis de errores y eficiencia

El notebook `CV01_analisis_errores_y_comparacion.ipynb`:
- recalcula métricas de EfficientNet-B0 sobre test;
- obtiene métricas por clase y matrices de confusión;
- muestra errores de clasificación y errores de alta confianza;
- estudia la confianza de las predicciones;
- mide latencia, throughput y memoria GPU en el hardware local;
- exporta tablas y figuras a `resultados/analisis_errores/`.

Los tiempos de inferencia no se incluyen en la tabla de resultados hasta medir todos los modelos con un protocolo homogéneo.

## Limitaciones
- Una sola semilla no permite caracterizar la variabilidad del entrenamiento.
- La comparación de arquitecturas incluye diferencias en el número de parámetros del clasificador y en la estrategia de optimización; no aísla una única variable.
- Las diferencias pequeñas deben interpretarse con cautela.
- El conjunto test no debe emplearse para ajustar hiperparámetros.
- Las conclusiones sobre confusiones visuales deben basarse en la inspección de imágenes concretas, no solo en la matriz de confusión.

## Tecnologías
Python, PyTorch, torchvision, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn y Jupyter.
