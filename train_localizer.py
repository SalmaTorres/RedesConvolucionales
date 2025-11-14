# Contenido de train_localizer.py (Localización Multi-Persona - Corregido)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os

# Importamos el modelo correcto de Localización Multi-Persona
from cnn_localizer import MultiPersonLocalizer
from custom_dataset import PersonDetectionDataset, get_transform, collate_fn

# Configuración del dispositivo
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Constantes para Estabilización ---
# ¡CRÍTICO! Asumimos un tamaño de imagen original para NORMALIZAR las coordenadas.
# Si tus imágenes tienen un tamaño fijo conocido (ej. 500x500), usa ese valor.
IMAGE_SIZE_ORIGINAL = 1000.0

# --- Definición de las funciones de Pérdida ---

# Para la Clasificación (si es persona o no)
criterion_cls = nn.BCEWithLogitsLoss()
# Para la Localización (coordenadas: Mean Squared Error)
criterion_reg = nn.MSELoss()
LAMBDA_COORD = 5.0  # Peso de la pérdida de regresión (puede ser alto, pero ahora con datos normalizados es seguro)


def calculate_total_loss(output, target):
    """
    Calcula la pérdida combinada (Clasificación + Regresión) para MultiPersonLocalizer.
    CORRECCIÓN CRÍTICA: Normaliza el Ground Truth (GT) al rango [0, 1].
    SIMPLIFICACIÓN: Se asume que la PRIMERA predicción es responsable si hay un objeto.
    """

    # output: tensor de 15 valores (3 * [x_c, y_c, w, h, score_logit])

    # 1. CASO: HAY PERSONA(S)
    if len(target[0]['boxes']) > 0:

        # -- Pérdida de REGRESIÓN (Solo para la caja responsable: la primera [0:4])
        pred_box_xywh = output[
            :4]  # [x_c, y_c, w, h] de la primera predicción (ya normalizados si la red aprendió bien)

        # 1.1. Obtener la primera caja GT (en píxeles absolutos)
        target_box_xyxy_pix = target[0]['boxes'][0].to(output.device)  # [xmin, ymin, xmax, ymax]

        # 1.2. NORMALIZACIÓN CRÍTICA: Convertir de PÍXELES ABSOLUTOS a PROPORCIONES [0, 1]
        target_box_xyxy_norm = target_box_xyxy_pix / IMAGE_SIZE_ORIGINAL

        # 1.3. CONVERSIÓN CRÍTICA: XYXY_norm a XYWH_norm (Centro, Ancho, Alto)
        xmin_n, ymin_n, xmax_n, ymax_n = target_box_xyxy_norm
        width_n = xmax_n - xmin_n
        height_n = ymax_n - ymin_n
        x_center_n = xmin_n + width_n / 2
        y_center_n = ymin_n + height_n / 2

        target_box_xywh_norm = torch.stack([x_center_n, y_center_n, width_n, height_n], dim=0)

        # Calcular Pérdida de Regresión (MSE entre la predicción [0,1] y el target [0,1])
        loss_reg = criterion_reg(pred_box_xywh, target_box_xywh_norm)

        # -- Pérdida de CLASIFICACIÓN
        pred_score_logit = output[4].unsqueeze(0)  # Score logit de la primera predicción
        target_cls = torch.tensor([1.0], device=output.device)  # Target 1.0 (Hay persona)

        loss_cls = criterion_cls(pred_score_logit, target_cls)

        # 1.4. Pérdida Total (Regresión y Clasificación)
        total_loss = LAMBDA_COORD * loss_reg + loss_cls

    # 2. CASO: NO HAY PERSONAS (FONDO)
    else:
        # La pérdida de regresión es CERO
        # (Aunque el modelo sigue prediciendo coordenadas, no hay pérdida para ellas)

        # -- Pérdida de CLASIFICACIÓN para los 3 scores
        # Índices de los 3 scores logits en el vector de 15 salidas: [4, 9, 14]
        all_scores_logits = output[[4, 9, 14]]

        # Todos los targets son 0.0 (No Person)
        target_cls_all = torch.zeros_like(all_scores_logits)

        loss_cls = criterion_cls(all_scores_logits, target_cls_all)

        # 2.1. Pérdida Total (Solo Clasificación)
        total_loss = loss_cls

    return total_loss


# -----------------------------------------------------------
# 1. PREPARACIÓN Y CARGA DE DATOS (Mismos datos)
# -----------------------------------------------------------
def get_data_loaders(batch_size=1):  # Usamos Batch Size 1 para la simplificación de pérdida
    transform_train = get_transform(train=True)

    dataset_train = PersonDetectionDataset(root_dir='dataset', subset='train', transforms=transform_train)

    data_loader_train = DataLoader(
        dataset_train,
        batch_size=batch_size,  # Se fuerza a 1
        shuffle=True,
        num_workers=os.cpu_count() // 2,
        collate_fn=collate_fn
    )

    return data_loader_train, dataset_train


# -----------------------------------------------------------
# 2. CICLO PRINCIPAL DE ENTRENAMIENTO
# -----------------------------------------------------------
def train_model():
    data_loader_train, _ = get_data_loaders(batch_size=1)

    model = MultiPersonLocalizer().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 10

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        for i, (images, targets) in enumerate(data_loader_train):
            # images[0] es el tensor de la imagen
            images_tensor = images[0].to(device)

            optimizer.zero_grad()

            # El forward pass devuelve 15 valores [3 * (x,y,w,h,score)]
            output = model(images_tensor.unsqueeze(0)).squeeze(0)

            # Calcular la pérdida TOTAL (Regresión + Clasificación)
            loss = calculate_total_loss(output, targets)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

            if i % 10 == 0:
                print(f'Epoch: {epoch + 1} | Iteration: {i} | Loss: {loss.item():.4f}')

        avg_loss = total_loss / num_batches
        print(f"--- Época {epoch + 1} Finalizada. Pérdida promedio: {avg_loss:.4f} ---")

    # 3. Guardar el modelo entrenado
    torch.save(model.state_dict(), 'multi_person_localizer.pth')
    print("Modelo Multi-Persona guardado como 'multi_person_localizer.pth'")


if __name__ == "__main__":
    train_model()