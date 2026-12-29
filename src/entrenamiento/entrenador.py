import torch
import copy


def entrenar_epoca(
    modelo,
    dataloader,
    criterio,
    optimizador,
    dispositivo
):
    modelo.train()

    perdida_total = 0.0
    predicciones_correctas = 0
    total_imagenes = 0

    for imagenes, etiquetas in dataloader:

        # Enviar datos al dispositivo
        imagenes = imagenes.to(dispositivo)
        etiquetas = etiquetas.to(dispositivo)

        # Limpiar gradientes anteriores
        optimizador.zero_grad()

        # Forward pass
        logits = modelo(imagenes)

        # Calcular pérdida
        perdida = criterio(logits, etiquetas)

        # Backpropagation
        perdida.backward()

        # Actualizar pesos
        optimizador.step()

        # Acumular pérdida
        tamano_batch = etiquetas.size(0)
        perdida_total += perdida.item() * tamano_batch

        # Calcular predicciones correctas
        predicciones = torch.argmax(logits, dim=1)

        predicciones_correctas += (
            predicciones == etiquetas
        ).sum().item()

        total_imagenes += tamano_batch

    # Resultados de la época
    perdida_media = perdida_total / total_imagenes
    accuracy = predicciones_correctas / total_imagenes

    return perdida_media, accuracy


def validar_epoca(
    modelo,
    dataloader,
    criterio,
    dispositivo
):
    modelo.eval()

    perdida_total = 0.0
    predicciones_correctas = 0
    total_imagenes = 0

    # Desactivar el cálculo de gradientes
    with torch.no_grad():

        for imagenes, etiquetas in dataloader:

            # Enviar datos al dispositivo
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            # Forward pass
            logits = modelo(imagenes)

            # Calcular pérdida
            perdida = criterio(logits, etiquetas)

            # Acumular pérdida
            tamano_batch = etiquetas.size(0)
            perdida_total += perdida.item() * tamano_batch

            # Calcular predicciones
            predicciones = torch.argmax(logits, dim=1)

            predicciones_correctas += (
                predicciones == etiquetas
            ).sum().item()

            total_imagenes += tamano_batch

    # Resultados de validación
    perdida_media = perdida_total / total_imagenes
    accuracy = predicciones_correctas / total_imagenes

    return perdida_media, accuracy


def entrenar_modelo(
    modelo,
    train_loader,
    val_loader,
    criterio,
    optimizador,
    dispositivo,
    scheduler=None,
    epochs=20
):

    historial = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    mejor_val_loss = float("inf")
    mejor_epoca = 0

    mejores_pesos = copy.deepcopy(modelo.state_dict())

    for epoca in range(epochs):

        # Entrenamiento
        train_loss, train_accuracy = entrenar_epoca(
            modelo,
            train_loader,
            criterio,
            optimizador,
            dispositivo
        )

        # Validación
        val_loss, val_accuracy = validar_epoca(
            modelo,
            val_loader,
            criterio,
            dispositivo
        )

        if scheduler is not None:
            scheduler.step(val_loss)

        # Guardar métricas
        historial["train_loss"].append(train_loss)
        historial["train_accuracy"].append(train_accuracy)
        historial["val_loss"].append(val_loss)
        historial["val_accuracy"].append(val_accuracy)

        # Comprobar si es el mejor modelo
        if val_loss < mejor_val_loss:

            mejor_val_loss = val_loss
            mejor_epoca = epoca + 1

            mejores_pesos = copy.deepcopy(
                modelo.state_dict()
            )

        print(
            f"Época [{epoca + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Mejor Val Loss: {mejor_val_loss:.4f}"
        )

    # Recuperar los pesos de la mejor época
    modelo.load_state_dict(mejores_pesos)

    print(f"\nMejor época: {mejor_epoca}")
    print(f"Mejor Val Loss: {mejor_val_loss:.4f}")

    return historial
