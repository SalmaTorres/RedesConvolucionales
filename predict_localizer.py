# Contenido de predict_localizer_unified.py (UNIFICADO con Imagen de Prueba)

import torch
import cv2
import numpy as np
import argparse
from PIL import Image
from torchvision import transforms

# Importamos las clases de la CNN (Asegúrate de que SimpleCNNLocalizer y
# MultiPersonLocalizer están en tu archivo cnn_localizer.py)
from cnn_localizer import SimpleCNNLocalizer, MultiPersonLocalizer

# --- Constantes ---
CONF_THRESHOLD = 0.5  # Umbral de confianza para dibujar una caja
IMAGE_SIZE_ORIGINAL = 1000.0  # CRÍTICO: Debe coincidir con la normalización usada en el entrenamiento


# --- Función: Supresión No Máxima (NMS) ---
def non_max_suppression(boxes, scores, iou_threshold):
    """
    Aplica Supresión No Máxima para eliminar cajas superpuestas.
    """
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


# --- Función Principal de Predicción y Visualización ---
def predict_and_visualize(image_path, model_name, model_class):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"--- Ejecutando predicción para: {model_name} ({model_class.__name__}) ---")
    print(f"Usando imagen de prueba: {image_path}")

    # 1. Cargar el modelo y los pesos entrenados
    model = model_class().to(device)

    try:
        model.load_state_dict(torch.load(model_name, map_location=device))
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo de pesos en {model_name}.")
        print("Asegúrate de haber entrenado y guardado este modelo primero.")
        return
    except RuntimeError as e:
        print(f"Error de compatibilidad de modelo: {e}")
        return

    model.eval()  # Modo evaluación (CRÍTICO)

    # 2. Preprocesar la imagen de prueba
    img_cv2 = cv2.imread(image_path)
    if img_cv2 is None:
        print(f"Error: No se pudo cargar la imagen en {image_path}")
        return

    # Usamos las mismas transformaciones que en el entrenamiento (asumimos 128x128)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # 3. Forward Pass
    with torch.no_grad():
        output = model(img_tensor).squeeze(0).cpu().numpy()

        # --- 4. Post-procesamiento según el TIPO DE MODELO ---

    if model_name == 'binary_person_classifier.pth':
        # Modelo Clasificador Binario (1 salida)
        score_logit = output[0]
        confidence_score = 1 / (1 + np.exp(-score_logit))

        print(f"Resultado Clasificador Binario: {confidence_score:.4f}")

        if confidence_score > CONF_THRESHOLD:
            print("Resultado: ¡Persona detectada!")
            # Dibujar caja roja en el centro
            H, W, _ = img_cv2.shape
            x_min, y_min, x_max, y_max = W // 4, H // 4, W * 3 // 4, H * 3 // 4

            COLOR_CLASSIFIER = (0, 0, 255)
            cv2.rectangle(img_cv2, (x_min, y_min), (x_max, y_max), COLOR_CLASSIFIER, 2)
            cv2.putText(img_cv2, f"CLF: {confidence_score:.2f}", (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_CLASSIFIER, 2)
        else:
            print("Resultado: No se detectó persona.")
            return

    else:  # Modelos Localizadores (Simple o Multi: 5 o 15 salidas)

        candidate_detections = []  # [(score, xmin, ymin, xmax, ymax)]

        if model_name == 'simple_cnn_localizer.pth':
            output_boxes = [output]
            print(f"Prediciendo 1 caja candidata.")
        else:
            output_boxes = [output[i:i + 5] for i in range(0, len(output), 5)]
            print(f"Prediciendo {len(output_boxes)} cajas candidatas.")

        # Procesar cada predicción de caja
        for box_output in output_boxes:
            score_logit = box_output[4]
            confidence_score = 1 / (1 + np.exp(-score_logit))

            if confidence_score > CONF_THRESHOLD:
                # Extraer coordenadas normalizadas [0, 1]
                x_center_n, y_center_n, width_n, height_n = box_output[:4].tolist()

                # REESCALAR A PÍXELES ORIGINALES
                x_center = x_center_n * IMAGE_SIZE_ORIGINAL
                y_center = y_center_n * IMAGE_SIZE_ORIGINAL
                width = width_n * IMAGE_SIZE_ORIGINAL
                height = height_n * IMAGE_SIZE_ORIGINAL

                # Convertir de XYWH a XYXY (píxeles)
                x_min = int(x_center - width / 2)
                y_min = int(y_center - height / 2)
                x_max = int(x_center + width / 2)
                y_max = int(y_center + height / 2)

                candidate_detections.append((confidence_score, x_min, y_min, x_max, y_max))

        # 4.2. Aplicar Supresión No Máxima (NMS) si es el modelo Multi-Persona
        final_detections = []

        if model_name == 'multi_person_localizer.pth' and candidate_detections:
            scores = np.array([d[0] for d in candidate_detections])
            boxes = np.array([d[1:] for d in candidate_detections])

            keep_indices = non_max_suppression(boxes, scores, iou_threshold=0.5)

            for i in keep_indices:
                final_detections.append(candidate_detections[i])

            print(f"Detectadas {len(final_detections)} persona(s) después de NMS.")

        else:
            final_detections = candidate_detections

        # 5. Visualizar Detecciones Finales
        if not final_detections:
            print("No se encontraron detecciones con confianza > 0.5")
            return

        for score, x_min, y_min, x_max, y_max in final_detections:
            # Asegurar que las coordenadas estén dentro de los límites
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(img_cv2.shape[1], x_max)
            y_max = min(img_cv2.shape[0], y_max)

            COLOR_PERSONA = (0, 255, 0)  # Verde
            cv2.rectangle(img_cv2, (x_min, y_min), (x_max, y_max), COLOR_PERSONA, 2)

            text = f"P: {score:.2f}"
            cv2.putText(img_cv2, text, (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_PERSONA, 2)

            print(f"Detectada: Persona | Score: {score:.2f} | Coords: ({x_min}, {y_min}, {x_max}, {y_max})")

    # Mostrar imagen
    cv2.imshow("Prediccion del Localizador", img_cv2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":

    # -------------------------------------------------------------------
    # VARIABLE DE IMAGEN DE PRUEBA ESPECIFICADA POR EL USUARIO
    # -------------------------------------------------------------------
    TEST_IMAGE_PATH = 'dataset/images/val/image (1).jpg'
    # -------------------------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Script unificado para predicción de modelos de detección de personas.")

    parser.add_argument('model_type', type=str,
                        choices=['binary', 'simple', 'multi'],
                        help="Tipo de modelo a cargar: 'binary', 'simple', o 'multi'.")

    # Se usa la variable TEST_IMAGE_PATH como valor por defecto
    parser.add_argument('--image', type=str, default=TEST_IMAGE_PATH,
                        help="Ruta a la imagen de prueba.")

    args = parser.parse_args()

    # Mapeo del tipo de modelo a su nombre de archivo y clase
    if args.model_type == 'binary':
        model_file = 'binary_person_classifier.pth'
        model_class = SimpleCNNLocalizer
    elif args.model_type == 'simple':
        model_file = 'simple_cnn_localizer.pth'
        model_class = SimpleCNNLocalizer
    elif args.model_type == 'multi':
        model_file = 'multi_person_localizer.pth'
        model_class = MultiPersonLocalizer
    else:
        raise ValueError("Tipo de modelo no reconocido.")

    predict_and_visualize(args.image, model_file, model_class)