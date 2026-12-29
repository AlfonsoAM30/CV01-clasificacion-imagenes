import torch


def calcular_accuracy(logits, etiquetas):
    """
    Calcula el porcentaje de predicciones correctas.

    Args:
        logits: predicciones del modelo (batch_size, num_clases).
        etiquetas: clases reales (batch_size,).

    Returns:
        Accuracy entre 0 y 1.
    """

    predicciones = torch.argmax(logits, dim=1)

    correctas = (predicciones == etiquetas).sum().item()

    total = etiquetas.size(0)

    accuracy = correctas / total

    return accuracy