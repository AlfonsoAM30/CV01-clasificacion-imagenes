
import torch

from src.modelos.efficientnet_b0 import EfficientNetB0TransferLearning


def main():

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Dispositivo: {dispositivo}")

    # Crear modelo
    modelo = EfficientNetB0TransferLearning(
        num_clases=37
    ).to(dispositivo)

    print("\nModelo EfficientNet-B0 creado correctamente.")

    # Contar parámetros
    parametros_totales = sum(
        p.numel() for p in modelo.parameters()
    )

    parametros_entrenables = sum(
        p.numel() for p in modelo.parameters()
        if p.requires_grad
    )

    parametros_congelados = (
        parametros_totales - parametros_entrenables
    )

    print(f"\nParámetros totales: {parametros_totales:,}")
    print(f"Parámetros entrenables: {parametros_entrenables:,}")
    print(f"Parámetros congelados: {parametros_congelados:,}")

    # Comprobar dimensiones de entrada y salida
    entrada = torch.randn(
        32, 3, 224, 224
    ).to(dispositivo)

    modelo.eval()

    with torch.no_grad():
        salida = modelo(entrada)

    print(f"\nDimensiones de entrada: {entrada.shape}")
    print(f"Dimensiones de salida: {salida.shape}")

    print("\nComprobación finalizada correctamente.")


if __name__ == "__main__":
    main()
