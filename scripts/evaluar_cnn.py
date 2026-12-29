
from pathlib import Path
import json

import torch

from src.datos.cargador_datos import crear_dataloaders
from src.modelos.cnn_personalizada import CNNPersonalizada
from src.evaluacion.evaluador import evaluar_modelo

from src.evaluacion.visualizaciones import (
    graficar_matriz_confusion, graficar_curvas_aprendizaje
)


DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"
DIRECTORIO_CHECKPOINTS = DIRECTORIO_PROYECTO / "checkpoints"
DIRECTORIO_RESULTADOS = DIRECTORIO_PROYECTO / "resultados"


def main():

    # Seleccionar dispositivo
    dispositivo = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Dispositivo:", dispositivo)

    # Ruta del checkpoint
    ruta_checkpoint = (
        DIRECTORIO_CHECKPOINTS / "cnn_personalizada.pth"
    )

    if not ruta_checkpoint.exists():
        raise FileNotFoundError(
            f"No se encuentra el checkpoint: {ruta_checkpoint}"
        )

    # Cargar checkpoint
    checkpoint = torch.load(
        ruta_checkpoint,
        map_location=dispositivo,
        weights_only=True
    )

    clases = checkpoint["clases"]

    print("\nCheckpoint cargado correctamente")
    print("Arquitectura:", checkpoint["arquitectura"])
    print("Mejor época:", checkpoint["epoch"])
    print("Val Loss:", checkpoint["val_loss"])

    # Crear DataLoaders
    (
        train_loader,
        val_loader,
        test_loader,
        clases_dataset,
        media,
        desviacion
    ) = crear_dataloaders(
        directorio_datos=DIRECTORIO_DATOS,
        batch_size=32
    )

    # Comprobar que el orden de las clases coincide
    if clases != clases_dataset:
        raise ValueError(
            "Las clases del checkpoint no coinciden con el dataset."
        )

    # Reconstruir modelo
    modelo = CNNPersonalizada(
        num_clases=len(clases)
    ).to(dispositivo)

    modelo.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nModelo recuperado correctamente")

    # Evaluación sobre test
    print("\nEvaluando conjunto de test...")

    resultados = evaluar_modelo(
        modelo=modelo,
        dataloader=test_loader,
        dispositivo=dispositivo,
        clases=clases
    )

    # Mostrar métricas
    print("\nRESULTADOS FINALES")
    print("-------------------------")
    print(f"Accuracy:       {resultados['accuracy']:.4f}")
    print(f"Precision macro: {resultados['precision_macro']:.4f}")
    print(f"Recall macro:    {resultados['recall_macro']:.4f}")
    print(f"F1 macro:        {resultados['f1_macro']:.4f}")
    print(f"F1 weighted:     {resultados['f1_weighted']:.4f}")

    # Mostrar informe por clase
    print("\nCLASSIFICATION REPORT")
    print(resultados["classification_report"])

    # Guardar métricas principales
    metricas = {
        "accuracy": resultados["accuracy"],
        "precision_macro": resultados["precision_macro"],
        "recall_macro": resultados["recall_macro"],
        "f1_macro": resultados["f1_macro"],
        "f1_weighted": resultados["f1_weighted"]
    }

    DIRECTORIO_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_metricas = (
        DIRECTORIO_RESULTADOS / "metricas_cnn.json"
    )

    with open(ruta_metricas, "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=4)

    print("\nMétricas guardadas en:", ruta_metricas)

    # Generar matriz de confusión
    graficar_matriz_confusion(
        resultados=resultados,
        clases=clases,
        directorio_resultados=DIRECTORIO_RESULTADOS
    )


if __name__ == "__main__":
    main()
