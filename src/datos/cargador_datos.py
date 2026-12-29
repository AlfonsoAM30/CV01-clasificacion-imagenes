
import torch
from torch.utils.data import DataLoader

from torchvision import transforms

from pathlib import Path

from torch.utils.data import random_split, Subset
from torchvision.datasets import OxfordIIITPet

def calcular_estadisticas(dataset, batch_size=32):
    """
    Calcula la media y la desviación estándar
    de los tres canales RGB de un dataset.
    """

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    suma = torch.zeros(3)
    suma_cuadrados = torch.zeros(3)
    total_pixeles = 0

    for imagenes, _ in loader:

        num_pixeles = (
            imagenes.shape[0]
            * imagenes.shape[2]
            * imagenes.shape[3]
        )

        suma += imagenes.sum(dim=(0, 2, 3))
        suma_cuadrados += (imagenes ** 2).sum(dim=(0, 2, 3))

        total_pixeles += num_pixeles

    media = suma / total_pixeles

    varianza = (
        suma_cuadrados / total_pixeles
        - media ** 2
    )

    desviacion = torch.sqrt(varianza.clamp_min(0))

    return media, desviacion


def crear_transformaciones(media=None, desviacion=None):

    # Estadísticas de ImageNet
    if media is None or desviacion is None:
        media = [0.485, 0.456, 0.406]
        desviacion = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            224,
            scale=(0.7, 1.0),
            ratio=(0.9, 1.1)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=media,
            std=desviacion
        )
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=media,
            std=desviacion
        )
    ])

    return train_transform, eval_transform



def crear_dataloaders(
    directorio_datos,
    batch_size=32,
    porcentaje_train=0.85,
    semilla=42,
    normalizacion="dataset"
):
    directorio_datos = Path(directorio_datos)

    # Transformación básica para calcular estadísticas
    transformacion_base = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset_base = OxfordIIITPet(
        root=str(directorio_datos),
        split="trainval",
        target_types="category",
        transform=transformacion_base,
        download=False
    )

    # División reproducible entre train y validation
    tamano_train = int(porcentaje_train * len(dataset_base))
    tamano_val = len(dataset_base) - tamano_train

    generador = torch.Generator().manual_seed(semilla)

    train_base, val_base = random_split(
        dataset_base,
        [tamano_train, tamano_val],
        generator=generador
    )

    # Seleccionar estadísticas de normalización
    if normalizacion == "dataset":

        media, desviacion = calcular_estadisticas(train_base)

        media = media.tolist()
        desviacion = desviacion.tolist()

    elif normalizacion == "imagenet":

        media = [0.485, 0.456, 0.406]
        desviacion = [0.229, 0.224, 0.225]

    else:
        raise ValueError(
            "Normalización no reconocida. "
            "Utiliza 'dataset' o 'imagenet'."
        )

    # Crear transformaciones
    train_transform, eval_transform = crear_transformaciones(
        media,
        desviacion
    )

    # Dataset de entrenamiento
    dataset_train = OxfordIIITPet(
        root=str(directorio_datos),
        split="trainval",
        target_types="category",
        transform=train_transform,
        download=False
    )

    # Dataset de validación
    dataset_val = OxfordIIITPet(
        root=str(directorio_datos),
        split="trainval",
        target_types="category",
        transform=eval_transform,
        download=False
    )

    # Dataset de test oficial
    dataset_test = OxfordIIITPet(
        root=str(directorio_datos),
        split="test",
        target_types="category",
        transform=eval_transform,
        download=False
    )

    # Aplicar los mismos índices de la división inicial
    train_dataset = Subset(
        dataset_train,
        train_base.indices
    )

    val_dataset = Subset(
        dataset_val,
        val_base.indices
    )

    # Crear DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        dataset_test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        dataset_train.classes,
        media,
        desviacion
    )