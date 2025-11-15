# detect_yolo.py
import cv2
from ultralytics import YOLO

# 1. Cargar el modelo YOLO pre-entrenado (versión pequeña)
model = YOLO("yolov8n.pt")   # se descarga solo la primera vez

# 2. Ruta de la imagen a probar
IMAGE_PATH = "dataset/images/val/image (2).jpg"   # cambia esto si quieres

def main():
    # 3. Ejecutar detección SOLO de personas (clase 0 en COCO)
    results = model(IMAGE_PATH, classes=[0], conf=0.5)   # 0 = person

    # 4. Obtener la imagen con las cajas dibujadas
    result = results[0]
    annotated = result.plot()   # numpy array BGR con cajas y labels

    # 5. Contar cuántas personas detectó
    num_personas = len(result.boxes)
    print(f"Personas detectadas: {num_personas}")

    # 6. Mostrar la imagen
    cv2.imshow("Detecciones YOLO", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    

if __name__ == "__main__":
    main()
