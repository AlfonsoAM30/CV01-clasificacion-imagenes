
from pathlib import Path
import json
import torch
import torch.nn as nn

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.resnet18 import ResNet18TransferLearning
from src.entrenamiento.entrenador import entrenar_modelo
from src.evaluacion.visualizaciones import graficar_curvas_aprendizaje


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = (
    DIRECTORIO_PROYECTO / "resultados" / "resnet18_finetuning"
)


def main():

    torch.manual_seed(42)

    DIRECTORIO_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------
    # 1. Configuración
    # --------------------------------------------------

    batch_size = 32
    epochs = 20

    learning_rate_layer4 = 0.000001
    learning_rate_fc = 0.0001

    # --------------------------------------------------
    # 2. Cargar checkpoint de feature extraction
    # --------------------------------------------------

    ruta_checkpoint = (
        DIRECTORIO_CHECKPOINTS / "resnet18_feature_extraction.pth"
    )

    checkpoint = torch.load(
        ruta_checkpoint,
        map_location=dispositivo,
        weights_only=True
    )

    clases_checkpoint = checkpoint["clases"]

    print("\nCheckpoint de feature extraction cargado.")
    print("Mejor época anterior:", checkpoint["epoch"])

    # --------------------------------------------------
    # 3. Crear DataLoaders
    # --------------------------------------------------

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

    assert clases == clases_checkpoint, (
        "Las clases no coinciden con el checkpoint."
    )

    print("\nDataset:")
    print("Train:", len(train_loader.dataset))
    print("Validation:", len(val_loader.dataset))
    print("Test:", len(test_loader.dataset))
    print("Clases:", len(clases))

    # --------------------------------------------------
    # 4. Reconstruir modelo y recuperar pesos
    # --------------------------------------------------

    modelo = ResNet18TransferLearning(
        num_clases=len(clases)
    )

    modelo.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Descongelar Layer4 y FC
    modelo.activar_fine_tuning()

    modelo = modelo.to(dispositivo)

    # --------------------------------------------------
    # 5. Comprobar parámetros entrenables
    # --------------------------------------------------

    parametros_entrenables = sum(
        p.numel()
        for p in modelo.parameters()
        if p.requires_grad
    )

    print("\nParámetros entrenables:", parametros_entrenables)

    # --------------------------------------------------
    # 6. Función de pérdida
    # --------------------------------------------------

    criterio = nn.CrossEntropyLoss()

    # --------------------------------------------------
    # 7. Optimizador con dos learning rates
    # --------------------------------------------------

    optimizador = torch.optim.Adam(
        [
            {
                "params": modelo.modelo.layer4.parameters(),
                "lr": learning_rate_layer4
            },
            {
                "params": modelo.modelo.fc.parameters(),
                "lr": learning_rate_fc
            }
        ],

        weight_decay=0.0001
    )

    # --------------------------------------------------
    # 8. Scheduler
    # --------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizador,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-7
    )

    # --------------------------------------------------
    # 9. Entrenamiento
    # --------------------------------------------------

    print("\nIniciando fine-tuning...\n")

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

    # --------------------------------------------------
    # 10. Obtener mejor época
    # --------------------------------------------------

    mejor_epoca = (
        min(
            range(len(historial["val_loss"])),
            key=lambda i: historial["val_loss"][i]
        ) + 1
    )

    mejor_val_loss = min(historial["val_loss"])

    print("\nMejor época:", mejor_epoca)
    print("Mejor Val Loss:", mejor_val_loss)

    # --------------------------------------------------
    # 11. Guardar checkpoint
    # --------------------------------------------------

    checkpoint_final = {
        "arquitectura": "ResNet18FineTuning",
        "model_state_dict": modelo.state_dict(),
        "clases": clases,
        "media": media,
        "desviacion": desviacion,
        "epoch": mejor_epoca,
        "val_loss": mejor_val_loss,
        "learning_rate_layer4": learning_rate_layer4,
        "learning_rate_fc": learning_rate_fc,
        "batch_size": batch_size,
        "epochs": epochs
    }

    ruta_salida = (
        DIRECTORIO_CHECKPOINTS / "resnet18_finetuning.pth"
    )

    torch.save(checkpoint_final, ruta_salida)

    print("\nCheckpoint guardado correctamente.")

    # --------------------------------------------------
    # 12. Guardar historial
    # --------------------------------------------------

    ruta_historial = (
        DIRECTORIO_RESULTADOS / "historial_finetuning.json"
    )

    with open(ruta_historial, "w", encoding="utf-8") as archivo:
        json.dump(historial, archivo, indent=4)

    print("Historial guardado correctamente.")

    # --------------------------------------------------
    # 13. Generar gráficas
    # --------------------------------------------------

    graficar_curvas_aprendizaje(
        historial,
        DIRECTORIO_RESULTADOS
    )

    print("Gráficas generadas.")
    print("\nFine-tuning finalizado.")


if __name__ == "__main__":
    main()
