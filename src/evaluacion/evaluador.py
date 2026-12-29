
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluar_modelo(
    modelo,
    dataloader,
    dispositivo,
    clases
):

    modelo.eval()

    etiquetas_reales = []
    predicciones_modelo = []

    # No necesitamos calcular gradientes
    with torch.inference_mode():

        for imagenes, etiquetas in dataloader:

            imagenes = imagenes.to(dispositivo)

            # Obtener predicciones
            logits = modelo(imagenes)

            predicciones = torch.argmax(logits, dim=1)

            # Recopilar resultados en CPU
            etiquetas_reales.extend(
                etiquetas.numpy()
            )

            predicciones_modelo.extend(
                predicciones.cpu().numpy()
            )

    # Calcular métricas con Scikit-learn
    accuracy = accuracy_score(
        etiquetas_reales,
        predicciones_modelo
    )

    precision_macro = precision_score(
        etiquetas_reales,
        predicciones_modelo,
        average="macro",
        zero_division=0
    )

    recall_macro = recall_score(
        etiquetas_reales,
        predicciones_modelo,
        average="macro",
        zero_division=0
    )

    f1_macro = f1_score(
        etiquetas_reales,
        predicciones_modelo,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        etiquetas_reales,
        predicciones_modelo,
        average="weighted",
        zero_division=0
    )

    matriz_confusion = confusion_matrix(
        etiquetas_reales,
        predicciones_modelo,
        labels=list(range(len(clases)))
    )

    informe = classification_report(
        etiquetas_reales,
        predicciones_modelo,
        labels=list(range(len(clases))),
        target_names=clases,
        zero_division=0
    )

    resultados = {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "confusion_matrix": matriz_confusion,
        "classification_report": informe,
        "etiquetas_reales": etiquetas_reales,
        "predicciones": predicciones_modelo
    }

    return resultados
