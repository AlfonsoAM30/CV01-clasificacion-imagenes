
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


class EfficientNetB0TransferLearning(nn.Module):

    def __init__(self, num_clases=37):

        super().__init__()

        # Cargar EfficientNet-B0 preentrenada
        self.modelo = efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT
        )

        # Congelar todos los parámetros inicialmente
        for parametro in self.modelo.parameters():
            parametro.requires_grad = False

        # Obtener características de entrada del clasificador
        num_caracteristicas = (
            self.modelo.classifier[1].in_features
        )

        # Sustituir clasificador
        self.modelo.classifier[1] = nn.Linear(
            num_caracteristicas,
            num_clases
        )

        # Estado del fine-tuning
        self.fine_tuning_activado = False

    def activar_fine_tuning(self):

        # Descongelar el último stage MBConv
        for parametro in self.modelo.features[7].parameters():
            parametro.requires_grad = True

        # Descongelar la convolución final 1x1
        for parametro in self.modelo.features[8].parameters():
            parametro.requires_grad = True

        self.fine_tuning_activado = True

    def forward(self, x):

        return self.modelo(x)

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Mantener inicialmente todo el backbone en evaluación
            self.modelo.eval()

            # El clasificador siempre se entrena
            self.modelo.classifier.train()

            if self.fine_tuning_activado:

                # Activar entrenamiento en las últimas etapas
                self.modelo.features[7].train()
                self.modelo.features[8].train()

                # Mantener BatchNorm congeladas
                for modulo in self.modelo.features.modules():

                    if isinstance(modulo, nn.BatchNorm2d):
                        modulo.eval()

        return self
