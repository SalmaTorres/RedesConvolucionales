import os
import torch
import xml.etree.ElementTree as ET
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PersonDetectionDataset(Dataset):

    CLASSES = ['__background__', 'person']
    CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

    def __init__(self, root_dir, subset='train', transforms=None):
        self.root_dir = root_dir
        self.subset = subset

        self.image_dir = os.path.join(root_dir, 'images', subset)
        self.annotation_dir = os.path.join(root_dir, 'annotations', subset)
        self.transforms = transforms

        self.imgs = sorted([
            f for f in os.listdir(self.image_dir)
            if f.endswith(('.jpg', '.jpeg', '.png'))
        ])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):

        img_name = self.imgs[idx]
        img_path = os.path.join(self.image_dir, img_name)
        xml_path = os.path.join(
            self.annotation_dir,
            img_name.replace(os.path.splitext(img_name)[1], '.xml')
        )

        # --- Cargar imagen original ---
        img = Image.open(img_path).convert("RGB")
        W, H = img.size  # tamaño original
        size = root.find('size')
        orig_w = float(size.find('width').text)
        orig_h = float(size.find('height').text)
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h


        # --- Leer XML ---
        boxes = []

        if os.path.exists(xml_path):
            root = ET.parse(xml_path).getroot()

            for obj in root.findall('object'):
                if obj.find('name').text == "person":
                    bbox = obj.find('bndbox')

                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)

                    boxes.append([xmin, ymin, xmax, ymax])

        # --- Convertir a tensores ---
        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.ones((len(boxes),), dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        # --- Aplicar transformaciones (Resize 128×128) ---
        # Guardamos el tamaño antiguo para escalar las cajas
        old_w, old_h = W, H

        if self.transforms:
            img = self.transforms(img)
            new_h, new_w = img.shape[1], img.shape[2]
        else:
            new_w, new_h = W, H

        # Escalar bounding boxes
        if len(boxes) > 0:
            scale_x = new_w / old_w
            scale_y = new_h / old_h

            boxes_tensor[:, 0] *= scale_x  # xmin
            boxes_tensor[:, 1] *= scale_y  # ymin
            boxes_tensor[:, 2] *= scale_x  # xmax
            boxes_tensor[:, 3] *= scale_y  # ymax

        # Construir target
        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([idx])
        }

        return img, target


# -----------------------------------------------------------
# COLLATE FN
# -----------------------------------------------------------

def collate_fn(batch):
    return tuple(zip(*batch))


# -----------------------------------------------------------
# TRANSFORM
# -----------------------------------------------------------

def get_transform(train):
    transform_list = [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ]
    if train:
        transform_list.append(transforms.RandomHorizontalFlip(0.5))
    return transforms.Compose(transform_list)
