# Contenido de cnn_localizer.py

import torch
import torch.nn as nn


class SimpleCNNLocalizer(nn.Module):
    """
        CNN ultra-básica para máxima velocidad de inferencia.
        """

    def __init__(self):
        super(SimpleCNNLocalizer, self).__init__()

        # 1. Bloque de Extracción de Características (Menos Canales)
        # -----------------------------------------------------------
        self.features = nn.Sequential(
            # Conv 1: 3 -> 16 canales
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x128 -> 64x64

            # Conv 2: 16 -> 32 canales
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
        )

        # 2. Bloque Clasificador/Regresor (Sin Capas Ocultas Lineales)
        # -----------------------------------------------------------
        # Entrada: 32 canales * 32 * 32 = 32768
        # Esta capa es ahora la ÚNICA Capa Totalmente Conectada.
        self.classifier = nn.Sequential(
            # Eliminamos la capa oculta de 1024 nodos. Vamos directo a la salida.
            nn.Linear(32 * 32 * 32, 15)  # 4 coords * 3 personas = 12, + 3 scores = 15
        )

    def forward(self, x):
        x = self.features(x)
        # El Aplanado ocurre aquí
        x = torch.flatten(x, 1)  # Aplanar tensor 32x32x32 a vector 32,768
        x = self.classifier(x)
        return x


class BinaryPersonClassifier(nn.Module):
    """
    CNN simple diseñada SÓLO para Clasificación Binaria (Persona / No Persona).
    """

    def __init__(self):
        super(BinaryPersonClassifier, self).__init__()

        # 1. Bloque de Extracción de Características (Misma estructura que el modelo "Turbo")
        self.features = nn.Sequential(
            # Conv 1: 3 -> 16 canales
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x128 -> 64x64

            # Conv 2: 16 -> 32 canales
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
        )

        # 2. Bloque Clasificador (Solo una capa lineal para la salida)
        # Entrada: 32 canales * 32 * 32 = 32768
        self.classifier = nn.Sequential(
            # Capa de salida: 1 valor (el logit de la clasificación binaria)
            nn.Linear(32 * 32 * 32, 1)
        )

    def forward(self, x):
        x = self.features(x)
        # Aplanar para la capa totalmente conectada
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class MultiPersonLocalizer(nn.Module):
    """
    CNN para Localización de Múltiples Personas (3 cajas candidatas).
    Salida: 15 valores (3 * [x_c, y_c, w, h, score])
    """

    def __init__(self):
        super(MultiPersonLocalizer, self).__init__()

        # 1. Bloque de Extracción de Características (Rápido: 16 y 32 canales)
        self.features = nn.Sequential(
            # Conv 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 128x128 -> 64x64

            # Conv 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
        )

        # 2. Bloque Clasificador/Regresor
        # Entrada: 32 canales * 32 * 32 = 32768
        self.classifier = nn.Sequential(
            # Capa de salida: 15 valores (3 cajas * 5 valores)
            nn.Linear(32 * 32 * 32, 15)
        )

    def forward(self, x):
        x = self.features(x)
        # Aplanar para la capa totalmente conectada
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x