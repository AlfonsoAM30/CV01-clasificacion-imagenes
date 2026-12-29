from pathlib import Path

from torchvision.datasets import OxfordIIITPet

# Directorio raíz del proyecto
DIRECTORIO_PROYECTO = Path(__file__).resolve().parent.parent

# Directorio donde se almacenarán los datos originales
DIRECTORIO_DATOS = DIRECTORIO_PROYECTO / "data" / "raw"

def descargar_dataset():
    """
    Descarga las particiones de entrenamiento y test.
    """

    print("Directorio de descarga:", DIRECTORIO_DATOS)
    print("\nescargando Oxford-IIIT Pet Dataset...")

    # Partición de entrenamiento y validación
    dataset_train = OxfordIIITPet(
        root=str(DIRECTORIO_DATOS),
        split="trainval",
        target_types="category",
        download=True
    )

    # Participación de tests
    dataset_test = OxfordIIITPet(
        root=str(DIRECTORIO_DATOS),
        split="test",
        target_types="category",
        download=True
    )

    print("\nDescraga completa.")
    print("Imágenes de trainval:", len(dataset_train))
    print("Imágenes de test:", len(dataset_test))
    print("Número de categorías:", len(dataset_train.classes))

    print("\nCategorías disponibles:")
    for categoria in dataset_train.classes:
        print("-", categoria)

if __name__ == "__main__":
    descargar_dataset()