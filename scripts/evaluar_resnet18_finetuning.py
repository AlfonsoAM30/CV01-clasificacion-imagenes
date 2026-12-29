
from pathlib import Path
import json
import torch

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.resnet18 import ResNet18TransferLearning
from src.evaluacion.evaluador import evaluar_modelo
from src.evaluacion.visualizaciones import graficar_matriz_confusion


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = (
    DIRECTORIO_PROYECTO / "resultados" / "resnet18_finetuning"
)


def convertir_a_json(objeto):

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

    # 1. Cargar checkpoint
    ruta_checkpoint = (
        DIRECTORIO_CHECKPOINTS / "resnet18_finetuning.pth"
    )

    checkpoint = torch.load(
        ruta_checkpoint,
        map_location=dispositivo,
        weights_only=True
    )

    clases = checkpoint["clases"]

    print("Checkpoint cargado correctamente.")
    print("Mejor época:", checkpoint["epoch"])
    print("Validation loss:", checkpoint["val_loss"])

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
        "Las clases no coinciden con el checkpoint."
    )

    print("Imágenes de test:", len(test_loader.dataset))

    # 3. Reconstruir el modelo
    modelo = ResNet18TransferLearning(
        num_clases=len(clases)
    )

    modelo.activar_fine_tuning()

    modelo.load_state_dict(
        checkpoint["model_state_dict"]
    )

    modelo = modelo.to(dispositivo)

    print("Modelo cargado correctamente.")

    # 4. Evaluación
    resultados = evaluar_modelo(
        modelo=modelo,
        dataloader=test_loader,
        dispositivo=dispositivo,
        clases=clases
    )

    # 5. Mostrar resultados
    print("\nRESULTADOS EN TEST")
    print("-" * 40)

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
        DIRECTORIO_RESULTADOS / "metricas_finetuning.json"
    )

    with open(ruta_metricas, "w", encoding="utf-8") as archivo:
        json.dump(
            convertir_a_json(resultados),
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nMétricas guardadas correctamente.")

    # 7. Matriz de confusión
    graficar_matriz_confusion(
        resultados,
        clases,
        DIRECTORIO_RESULTADOS
    )

    print("Matriz de confusión generada.")
    print("\nEvaluación finalizada.")


if __name__ == "__main__":
    main()
