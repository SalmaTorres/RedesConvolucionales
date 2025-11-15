import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from cnn_localizer import MultiPersonLocalizer
from custom_dataset import PersonDetectionDataset, get_transform, collate_fn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 128
GRID = 4
NUM_CELLS = GRID * GRID

LAMBDA_COORD = 5.0
criterion_reg = nn.MSELoss()
criterion_cls = nn.BCEWithLogitsLoss()


def calculate_total_loss(output, target):
    """
    output: tensor (80,) → (16,5) [xc, yc, w, h, score_logit]
    target: lista con un dict; target[0]["boxes"] tiene (N,4) en pixeles 0..128
    """
    output = output.view(NUM_CELLS, 5)      # (16,5)
    gt_boxes = target[0]["boxes"].to(device)

    loss_reg = 0.0
    loss_cls = 0.0

    obj_mask = torch.zeros(NUM_CELLS, dtype=torch.bool, device=device)

    # Asignar cada GT a una celda (como YOLO v1)
    for box in gt_boxes:
        xmin, ymin, xmax, ymax = box

        xc = ((xmin + xmax) / 2) / IMG_SIZE   # 0–1
        yc = ((ymin + ymax) / 2) / IMG_SIZE   # 0–1
        w  = (xmax - xmin) / IMG_SIZE         # 0–1
        h  = (ymax - ymin) / IMG_SIZE         # 0–1

        col = int(xc * GRID)
        row = int(yc * GRID)
        col = max(0, min(col, GRID - 1))
        row = max(0, min(row, GRID - 1))

        cell_id = row * GRID + col

        pred_xywh = output[cell_id, :4]
        pred_logit = output[cell_id, 4]

        gt_xywh = torch.tensor([xc, yc, w, h], device=device)

        loss_reg += criterion_reg(pred_xywh, gt_xywh)
        loss_cls += criterion_cls(pred_logit.unsqueeze(0),
                                  torch.tensor([1.0], device=device))

        obj_mask[cell_id] = True

    # Celdas sin objeto → score debe ir a 0
    for i in range(NUM_CELLS):
        if not obj_mask[i]:
            pred_logit = output[i, 4]
            loss_cls += criterion_cls(pred_logit.unsqueeze(0),
                                      torch.tensor([0.0], device=device))

    total_loss = LAMBDA_COORD * loss_reg + loss_cls
    return total_loss


def get_loader():
    transform = get_transform(train=True)
    dataset = PersonDetectionDataset("dataset", "train", transform)
    loader = DataLoader(dataset,
                        batch_size=1,
                        shuffle=True,
                        num_workers=0,
                        collate_fn=collate_fn)
    return loader


def train_model():
    loader = get_loader()
    model = MultiPersonLocalizer().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    EPOCHS = 10

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        count = 0

        for images, targets in loader:
            img = images[0].to(device)           # (3,128,128)
            output = model(img.unsqueeze(0)).squeeze(0)

            loss = calculate_total_loss(output, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()
            count += 1

        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total / max(count,1):.4f}")

    torch.save(model.state_dict(), "multi_person_localizer.pth")
    print("Modelo guardado como multi_person_localizer.pth")


if __name__ == "__main__":
    train_model()
