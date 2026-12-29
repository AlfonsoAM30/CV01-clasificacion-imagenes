
from pathlib import Path
import json

import torch
import torch.nn as nn

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.cnn_personalizada import CNNPersonalizada
from src.entrenamiento.entrenador import entrenar_modelo

from src.evaluacion.visualizaciones import (
    graficar_curvas_aprendizaje
)


# Directorios
DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = DIRECTORIO_PROYECTO / "resultados"


def main():

    # Reproducibilidad
    torch.manual_seed(42)

    # Seleccionar dispositivo
    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Hiperparámetros
    batch_size = 32
    epochs = 50
    learning_rate = 0.01

    # Cargar datos
    (
        train_loader,
        val_loader,
        test_loader,
        clases,
        media,
        desviacion
    ) = crear_dataloaders(
        directorio_datos=DIRECTORIO_DATOS,
        batch_size=batch_size
    )

    print("\nDatos cargados correctamente")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))
    print("Número de clases:", len(clases))

    # Crear modelo
    modelo = CNNPersonalizada(
        num_clases=len(clases)
    ).to(dispositivo)

    print("\nModelo creado")
    print("Parámetros:", sum(
        p.numel() for p in modelo.parameters()
    ))

    # Función de pérdida
    criterio = nn.CrossEntropyLoss()

    # Optimizador
    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=learning_rate
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    # Entrenamiento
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

    # Crear directorios si no existen
    DIRECTORIO_CHECKPOINTS.mkdir(
        parents=True,
        exist_ok=True
    )

    DIRECTORIO_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )
    
    # Identificar la mejor época
    mejor_epoca = min(
        range(len(historial["val_loss"])),
        key=lambda i: historial["val_loss"][i]
    ) + 1

    mejor_val_loss = min(historial["val_loss"])

    # Crear checkpoint completo
    checkpoint = {
        "arquitectura": "CNNPersonalizada",
        "model_state_dict": modelo.state_dict(),
        "clases": clases,
        "media": media.tolist(),
        "desviacion": desviacion.tolist(),
        "epoch": mejor_epoca,
        "val_loss": mejor_val_loss,
        "learning_rate": learning_rate,
        "batch_size": batch_size
    }

    # Guardar checkpoint
    torch.save(
        checkpoint,
        DIRECTORIO_CHECKPOINTS / "cnn_personalizada.pth"
    )

    print(f"\nMejor época: {mejor_epoca}")
    print(f"Mejor Val Loss: {mejor_val_loss:.4f}")

    # Añadir información del experimento al historial
    historial["mejor_epoca"] = mejor_epoca
    historial["mejor_val_loss"] = mejor_val_loss
    historial["learning_rate"] = learning_rate
    historial["batch_size"] = batch_size
    historial["epochs"] = epochs

    # Guardar historial
    with open(
        DIRECTORIO_RESULTADOS / "historial_cnn.json",
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            historial,
            archivo,
            indent=4
        )

    print("\nEntrenamiento finalizado")
    print("Modelo guardado correctamente")
    print("Historial guardado correctamente")

    graficar_curvas_aprendizaje(
        historial=historial,
        directorio_resultados=DIRECTORIO_RESULTADOS
    )


if __name__ == "__main__":
    main()
