import torch
import torch.nn as nn

IMG_SIZE = 128
GRID = 4          # 4x4 → 16 celdas
NUM_CELLS = GRID * GRID
BOX_ATTRS = 5     # xc, yc, w, h, score


class MultiPersonLocalizer(nn.Module):
    """
    Detector muy sencillo tipo YOLO-mini:
    - Entrada: imagen 3x128x128
    - Salida: 16 celdas × 5 valores = 80
      (xc_norm, yc_norm, w_norm, h_norm, score_logit) por celda
    """

    def __init__(self):
        super(MultiPersonLocalizer, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 128 -> 64

            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 64 -> 32

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 32 -> 16

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 16 -> 8
        )

        # Predicción: de 8x8 a 4x4, 5 canales (xc,yc,w,h,score)
        self.head = nn.Conv2d(128, BOX_ATTRS, kernel_size=2, stride=2)  # 8->4

    def forward(self, x):
        x = self.features(x)       # (B,128,8,8)
        x = self.head(x)           # (B,5,4,4)
        x = x.view(x.size(0), -1)  # (B, 5*4*4 = 80)
        return x
