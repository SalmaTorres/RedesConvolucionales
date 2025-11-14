import os
import torch
import xml.etree.ElementTree as ET  # Para parsear archivos XML (PASCAL VOC)
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PersonDetectionDataset(Dataset):
    """Dataset compatible con modelos Multi-Objeto (como Faster R-CNN)."""

    CLASSES = ['__background__', 'person']
    CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

    def __init__(self, root_dir, subset='train', transforms=None):
        self.root_dir = root_dir
        self.subset = subset

        self.image_dir = os.path.join(root_dir, 'images', subset)
        self.annotation_dir = os.path.join(root_dir, 'annotations', subset)
        self.transforms = transforms

        self.imgs = sorted([f for f in os.listdir(self.image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.image_dir, img_name)
        xml_name = img_name.replace(os.path.splitext(img_name)[1], '.xml')
        annotation_path = os.path.join(self.annotation_dir, xml_name)

        # 1. Cargar imagen
        img = Image.open(img_path).convert("RGB")

        # 2. Parsear XML para obtener TODAS las cajas
        boxes = []
        labels = []

        if os.path.exists(annotation_path):
            tree = ET.parse(annotation_path)
            root = tree.getroot()

            # ** ESTE BUCLE COLECTA TODAS LAS PERSONAS **
            for obj in root.findall('object'):
                class_name = obj.find('name').text

                if class_name == 'person':
                    bbox = obj.find('bndbox')
                    xmin = float(bbox.find('xmin').text)
                    ymin = float(bbox.find('ymin').text)
                    xmax = float(bbox.find('xmax').text)
                    ymax = float(bbox.find('ymax').text)

                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(self.CLASS_TO_IDX['person'])

        # 3. Crear el TARGET en formato PyTorch (Diccionario)
        if boxes:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros(0, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes_tensor
        target["labels"] = labels_tensor
        target["image_id"] = torch.tensor([idx])
        target["area"] = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * (
                    boxes_tensor[:, 2] - boxes_tensor[:, 0]) if boxes_tensor.numel() > 0 else torch.zeros(0)
        target["iscrowd"] = torch.zeros((len(boxes_tensor),), dtype=torch.uint8)

        # 4. Aplicar transformaciones
        if self.transforms is not None:
            img = self.transforms(img)

        return img, target


# Helper functions (se mantienen)
def collate_fn(batch):
    return tuple(zip(*batch))


def get_transform(train):
    transform_list = [
        # AGREGAR ESTA LÍNEA CRÍTICA: Asegura que todas las imágenes son 256x256
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ]
    if train:
        transform_list.append(transforms.RandomHorizontalFlip(0.5))
    return transforms.Compose(transform_list)