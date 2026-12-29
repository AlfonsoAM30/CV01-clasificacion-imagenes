
from pathlib import Path
import torch

from src.modelos.resnet18 import ResNet18TransferLearning


def main():

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    # Crear modelo
    modelo = ResNet18TransferLearning(num_clases=37)
    modelo = modelo.to(dispositivo)

    print("\nModelo ResNet18 creado correctamente.")

    # Contar parámetros
    parametros_totales = sum(
        p.numel() for p in modelo.parameters()
    )

    parametros_entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    parametros_congelados = (
        parametros_totales - parametros_entrenables
    )

    print("\nParámetros del modelo:")
    print("Totales:", f"{parametros_totales:,}")
    print("Entrenables:", f"{parametros_entrenables:,}")
    print("Congelados:", f"{parametros_congelados:,}")

    # Comprobar dimensiones de entrada y salida
    imagenes = torch.randn(32, 3, 224, 224).to(dispositivo)

    modelo.eval()

    with torch.inference_mode():
        logits = modelo(imagenes)

    print("\nComprobación de dimensiones:")
    print("Entrada:", imagenes.shape)
    print("Salida:", logits.shape)

    assert logits.shape == (32, 37)

    print("\nResNet18 funciona correctamente.")


if __name__ == "__main__":
    main()
