
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18TransferLearning(nn.Module):

    def __init__(self, num_clases=37):

        super().__init__()

        # Cargar ResNet18 con pesos preentrenados de ImageNet
        self.modelo = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Congelar todos los parámetros originales
        for parametro in self.modelo.parameters():
            parametro.requires_grad = False

        # Sustituir la capa clasificadora original
        num_caracteristicas = self.modelo.fc.in_features

        self.modelo.fc = nn.Linear(
            num_caracteristicas,
            num_clases
        )

        # La red comienza en modo feature extraction
        self.fine_tuning = False

    def activar_fine_tuning(self):

        # Descongelar Layer4
        for parametro in self.modelo.layer4.parameters():
            parametro.requires_grad = True

        # La capa clasificadora también permanece entrenable
        for parametro in self.modelo.fc.parameters():
            parametro.requires_grad = True

        self.fine_tuning = True

    def forward(self, x):

        return self.modelo(x)

    def train(self, mode=True):

        super().train(mode)

        if mode:

            # Mantener el backbone en evaluación
            self.modelo.eval()

            if self.fine_tuning:

                # Permitir entrenamiento de Layer4
                self.modelo.layer4.train()

                # Permitir entrenamiento de la capa clasificadora
                self.modelo.fc.train()

                # Mantener BatchNorm congelado
                for modulo in self.modelo.layer4.modules():

                    if isinstance(modulo, nn.BatchNorm2d):
                        modulo.eval()

            else:

                # Feature extraction: solo entrenar la capa final
                self.modelo.fc.train()

        return self
