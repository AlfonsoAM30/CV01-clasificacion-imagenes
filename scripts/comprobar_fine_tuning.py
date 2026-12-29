
import torch

from src.modelos.resnet18 import ResNet18TransferLearning


def main():

    modelo = ResNet18TransferLearning(num_clases=37)

    print("CONFIGURACIÓN INICIAL")
    print("-" * 40)

    entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    print("Parámetros entrenables:", entrenables)

    # Activar fine-tuning
    modelo.activar_fine_tuning()

    print("\nCONFIGURACIÓN FINE-TUNING")
    print("-" * 40)

    entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    congelados = sum(
        p.numel()
        for p in modelo.parameters()
        if not p.requires_grad
    )

    print("Parámetros entrenables:", entrenables)
    print("Parámetros congelados:", congelados)

    print("\nParámetros por bloque:")

    for nombre, modulo in modelo.modelo.named_children():

        total = sum(p.numel() for p in modulo.parameters())

        entrenables = sum(
            p.numel()
            for p in modulo.parameters()
            if p.requires_grad
        )

        print(
            f"{nombre:12} | "
            f"Entrenables: {entrenables:>10} | "
            f"Totales: {total:>10}"
        )


if __name__ == "__main__":
    main()
