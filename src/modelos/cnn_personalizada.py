import torch
import torch.nn as nn

class CNNPersonalizada(nn.Module):

    def __init__(self, num_clases=37):

        super().__init__()

        # Bloque convolucional 1
        self.bloque1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque convolucional 2
        self.bloque2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Bloque convolucional 3
        self.bloque3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Reducción espacial
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Clasificador
        self.clasificador = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_clases)
        )

    def forward(self, x):

        x = self.bloque1(x)
        x = self.bloque2(x)
        x = self.bloque3(x)

        x = self.global_pool(x)

        x = self.clasificador(x)

        return x

    