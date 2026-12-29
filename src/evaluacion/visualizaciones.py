
from pathlib import Path

import matplotlib.pyplot as plt


def graficar_curvas_aprendizaje(
    historial,
    directorio_resultados
):
    directorio_resultados = Path(directorio_resultados)
    directorio_resultados.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(historial["train_loss"]) + 1)

    # Gráfica de Loss
    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        historial["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        epochs,
        historial["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.title("Curvas de pérdida")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        directorio_resultados / "curvas_loss.png",
        dpi=300
    )

    plt.show()
    plt.close()

    # Gráfica de Accuracy
    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        historial["train_accuracy"],
        label="Train Accuracy"
    )

    plt.plot(
        epochs,
        historial["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Época")
    plt.ylabel("Accuracy")
    plt.title("Curvas de accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        directorio_resultados / "curvas_accuracy.png",
        dpi=300
    )

    plt.show()
    plt.close()


import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def graficar_matriz_confusion(
    resultados,
    clases,
    directorio_resultados
):
    directorio_resultados = Path(directorio_resultados)
    directorio_resultados.mkdir(parents=True, exist_ok=True)

    matriz = resultados["confusion_matrix"]

    # Normalizar cada fila para obtener proporciones
    suma_filas = matriz.sum(axis=1, keepdims=True)

    matriz_normalizada = np.divide(
        matriz,
        suma_filas,
        out=np.zeros_like(matriz, dtype=float),
        where=suma_filas != 0
    )

    # Crear visualización
    fig, ax = plt.subplots(figsize=(18, 16))

    visualizacion = ConfusionMatrixDisplay(
        confusion_matrix=matriz_normalizada,
        display_labels=clases
    )

    visualizacion.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f",
        xticks_rotation=90,
        colorbar=True
    )

    ax.set_title("Matriz de confusión normalizada")
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")

    plt.tight_layout()

    plt.savefig(
        directorio_resultados / "matriz_confusion.png",
        dpi=300
    )

    plt.show()
    plt.close()
    