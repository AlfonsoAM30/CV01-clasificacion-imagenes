
from pathlib import Path
import json
import torch

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.efficientnet_b0 import EfficientNetB0TransferLearning
from src.evaluacion.evaluador import evaluar_modelo
from src.evaluacion.visualizaciones import graficar_matriz_confusion


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = (
    DIRECTORIO_PROYECTO / "resultados" / "efficientnet_b0_finetuning"
)


def convertir_a_json(objeto):
    """Convierte tensores y valores NumPy a tipos compatibles con JSON."""

    if hasattr(objeto, "tolist"):
        return objeto.tolist()

    if hasattr(objeto, "item"):
        return objeto.item()

    if isinstance(objeto, dict):
        return {
            clave: convertir_a_json(valor)
            for clave, valor in objeto.items()
        }

    if isinstance(objeto, (list, tuple)):
        return [convertir_a_json(valor) for valor in objeto]

    return objeto


def main():

    DIRECTORIO_RESULTADOS.mkdir(parents=True, exist_ok=True)

    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    if dispositivo.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # 1. Cargar checkpoint
    ruta_checkpoint = (
        DIRECTORIO_CHECKPOINTS / "efficientnet_b0_finetuning.pth"
    )

    checkpoint = torch.load(
        ruta_checkpoint,
        map_location=dispositivo,
        weights_only=True
    )

    clases = checkpoint["clases"]

    print("\nCheckpoint cargado correctamente.")
    print("Mejor época:", checkpoint["epoch"])
    print("Mejor Val Loss:", checkpoint["val_loss"])
    print("Clases:", len(clases))

    # 2. Crear DataLoaders
    (
        train_loader,
        val_loader,
        test_loader,
        clases_dataset,
        media,
        desviacion
    ) = crear_dataloaders(
        directorio_datos=DIRECTORIO_DATOS,
        batch_size=32,
        normalizacion="imagenet"
    )

    assert clases == clases_dataset, (
        "Las clases del checkpoint no coinciden con el dataset."
    )

    print("Imágenes de test:", len(test_loader.dataset))

    # 3. Reconstruir el modelo
    modelo = EfficientNetB0TransferLearning(
        num_clases=len(clases)
    )

    modelo.activar_fine_tuning()

    modelo = modelo.to(dispositivo)

    modelo.load_state_dict(checkpoint["model_state_dict"])

    modelo.eval()

    print("\nModelo Fine-Tuning cargado correctamente.")

    # 4. Evaluar sobre test
    resultados = evaluar_modelo(
        modelo=modelo,
        dataloader=test_loader,
        dispositivo=dispositivo,
        clases=clases
    )

    # 5. Mostrar métricas
    print("\nRESULTADOS EN TEST - EFFICIENTNET-B0 FINE-TUNING")
    print("-" * 50)

    for metrica in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted"
    ]:
        print(f"{metrica}: {resultados[metrica]:.4f}")

    # 6. Guardar métricas
    ruta_metricas = (
        DIRECTORIO_RESULTADOS
        / "metricas_efficientnet_b0_finetuning.json"
    )

    with open(ruta_metricas, "w", encoding="utf-8") as archivo:
        json.dump(
            convertir_a_json(resultados),
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nMétricas guardadas correctamente.")

    # 7. Generar matriz de confusión
    graficar_matriz_confusion(
        resultados,
        clases,
        DIRECTORIO_RESULTADOS
    )

    print("Matriz de confusión generada.")
    print("\nEvaluación finalizada.")


if __name__ == "__main__":
    main()
