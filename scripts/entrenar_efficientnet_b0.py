
from pathlib import Path
import json

import torch
import torch.nn as nn

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.efficientnet_b0 import EfficientNetB0TransferLearning
from src.entrenamiento.entrenador import entrenar_modelo
from src.evaluacion.visualizaciones import graficar_curvas_aprendizaje


# Directorios
DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = DIRECTORIO_PROYECTO / "resultados" / "efficientnet_b0"


def main():

    torch.manual_seed(42)

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Hiperparámetros
    batch_size = 32
    epochs = 20
    learning_rate = 0.001

    # Cargar datos con normalización ImageNet
    (
        train_loader,
        val_loader,
        test_loader,
        clases,
        media,
        desviacion
    ) = crear_dataloaders(
        directorio_datos=DIRECTORIO_DATOS,
        batch_size=batch_size,
        normalizacion="imagenet"
    )

    print("\nDatos cargados correctamente")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))
    print("Número de clases:", len(clases))

    # Crear modelo
    modelo = EfficientNetB0TransferLearning(
        num_clases=len(clases)
    ).to(dispositivo)

    print("\nEfficientNet-B0 creada correctamente")

    # Contar parámetros
    parametros_totales = sum(
        p.numel() for p in modelo.parameters()
    )

    parametros_entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    print("Parámetros totales:", parametros_totales)
    print("Parámetros entrenables:", parametros_entrenables)

    # Función de pérdida
    criterio = nn.CrossEntropyLoss()

    # Optimizar exclusivamente los parámetros entrenables
    optimizador = torch.optim.Adam(
        filter(lambda p: p.requires_grad, modelo.parameters()),
        lr=learning_rate
    )

    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    print("\nComenzando entrenamiento...\n")

    historial = entrenar_modelo(
        modelo=modelo,
        train_loader=train_loader,
        val_loader=val_loader,
        criterio=criterio,
        optimizador=optimizador,
        dispositivo=dispositivo,
        scheduler=scheduler,
        epochs=epochs
    )

    # Crear directorios
    DIRECTORIO_CHECKPOINTS.mkdir(
        parents=True,
        exist_ok=True
    )

    DIRECTORIO_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    # Identificar mejor época
    mejor_epoca = min(
        range(len(historial["val_loss"])),
        key=lambda i: historial["val_loss"][i]
    ) + 1

    mejor_val_loss = min(historial["val_loss"])

    # Guardar checkpoint
    checkpoint = {
        "arquitectura": "EfficientNetB0TransferLearning",
        "model_state_dict": modelo.state_dict(),
        "clases": clases,
        "media": media,
        "desviacion": desviacion,
        "epoch": mejor_epoca,
        "val_loss": mejor_val_loss,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs": epochs
    }

    torch.save(
        checkpoint,
        DIRECTORIO_CHECKPOINTS / "efficientnet_b0_feature_extraction.pth"
    )

    # Guardar historial
    historial["mejor_epoca"] = mejor_epoca
    historial["mejor_val_loss"] = mejor_val_loss
    historial["learning_rate"] = learning_rate
    historial["batch_size"] = batch_size
    historial["epochs"] = epochs

    with open(
        DIRECTORIO_RESULTADOS / "historial_efficientnet_b0.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(historial, archivo, indent=4)

    # Graficar curvas
    graficar_curvas_aprendizaje(
        historial,
        DIRECTORIO_RESULTADOS
    )

    print("\nEntrenamiento finalizado")
    print("Mejor época:", mejor_epoca)
    print("Mejor Val Loss:", mejor_val_loss)
    print("Checkpoint guardado correctamente")
    print("Historial guardado correctamente")


if __name__ == "__main__":
    main()
