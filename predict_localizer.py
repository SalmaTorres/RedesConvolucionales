import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from cnn_localizer import MultiPersonLocalizer

IMG_SIZE = 128
GRID = 4
NUM_CELLS = GRID * GRID
CONF_THRESH = 0.5


def predict(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiPersonLocalizer().to(device)
    model.load_state_dict(torch.load("multi_person_localizer.pth",
                                     map_location=device))
    model.eval()

    # Imagen original para dibujar
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"No se pudo cargar la imagen: {image_path}")
        return

    H, W = img_bgr.shape[:2]

    # Preprocesar igual que en entrenamiento
    img_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])
    img_t = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img_t).squeeze(0).cpu().numpy()

    out = out.reshape(NUM_CELLS, 5)

    detections = []

    for i in range(NUM_CELLS):
        xc_n, yc_n, w_n, h_n, score_logit = out[i]
        score = 1.0 / (1.0 + np.exp(-score_logit))

        if score < CONF_THRESH:
            continue

        # De normalizado [0,1] a pixeles de la imagen original
        xc = xc_n * W
        yc = yc_n * H
        ww = w_n * W
        hh = h_n * H

        x1 = int(xc - ww / 2)
        y1 = int(yc - hh / 2)
        x2 = int(xc + ww / 2)
        y2 = int(yc + hh / 2)

        detections.append((score, x1, y1, x2, y2))

    # Dibujar
    for score, x1, y1, x2, y2 in detections:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(W - 1, x2)
        y2 = min(H - 1, y2)

        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_bgr, f"{score:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Detecciones", img_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    predict("dataset/images/val/image (148).jpg")
