import time
from ultralytics import YOLO
import torchvision
from torchvision import transforms
from PIL import Image
import torch
import numpy as np

IMAGE_PATH = "perros.jpg"

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB-xA) * max(0, yB-yA)
    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea)

# YOLO
print("="*50)
print("Ejecutando YOLO...")
start_yolo = time.time()
model_yolo = YOLO("yolov8n.pt")
yolo_results = model_yolo(IMAGE_PATH)
end_yolo = time.time()

yolo_boxes = []
yolo_classes = []
for r in yolo_results:
    boxes = r.boxes.xyxy.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)
    yolo_boxes.extend(boxes)
    yolo_classes.extend(classes)

print(f"YOLO:")
print(f"  Detecciones: {len(yolo_boxes)}")
print(f"  Clases detectadas: {sorted(set(yolo_classes))}")
print(f"  Tiempo de inferencia: {end_yolo - start_yolo:.3f} s")

# SSD
print("\n" + "="*50)
print("Ejecutando SSD...")
start_ssd = time.time()
model_ssd = torchvision.models.detection.ssd300_vgg16(weights='DEFAULT')
model_ssd.eval()
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
])
img = Image.open(IMAGE_PATH)
img_width, img_height = img.size
x = transform(img).unsqueeze(0)
with torch.no_grad():
    ssd_preds = model_ssd(x)[0]
end_ssd = time.time()

# Filtrar detecciones con umbral de confianza
threshold = 0.5
ssd_scores = ssd_preds['scores'].cpu().numpy()
ssd_labels = ssd_preds['labels'].cpu().numpy()
ssd_boxes_raw = ssd_preds['boxes'].cpu().numpy()

# Escalar las cajas de SSD de 300x300 a tamaño original
scale_x = img_width / 300
scale_y = img_height / 300
ssd_boxes = []
ssd_classes = []
for i, score in enumerate(ssd_scores):
    if score > threshold:
        box = ssd_boxes_raw[i]
        scaled_box = [box[0] * scale_x, box[1] * scale_y, box[2] * scale_x, box[3] * scale_y]
        ssd_boxes.append(scaled_box)
        ssd_classes.append(ssd_labels[i])

print(f"SSD:")
print(f"  Detecciones: {len(ssd_boxes)}")
print(f"  Clases detectadas: {sorted(set(ssd_classes))}")
print(f"  Tiempo de inferencia: {end_ssd - start_ssd:.3f} s")

# Comparación de IoU
print("\n" + "="*50)
print("Comparación de IoU para objetos similares:")
if len(yolo_boxes) > 0 and len(ssd_boxes) > 0:
    # Tomar la primera caja de cada modelo para comparar
    yolo_box = yolo_boxes[0]
    ssd_box = ssd_boxes[0]
    
    iou_value = iou(yolo_box, ssd_box)
    
    print(f"\nCaja YOLO (primera detección):")
    print(f"  Coordenadas: [{yolo_box[0]:.1f}, {yolo_box[1]:.1f}, {yolo_box[2]:.1f}, {yolo_box[3]:.1f}]")
    print(f"  Clase: {yolo_classes[0]}")
    
    print(f"\nCaja SSD (primera detección):")
    print(f"  Coordenadas: [{ssd_box[0]:.1f}, {ssd_box[1]:.1f}, {ssd_box[2]:.1f}, {ssd_box[3]:.1f}]")
    print(f"  Clase: {ssd_classes[0]}")
    
    print(f"\nIoU entre ambas cajas: {iou_value:.4f}")
    
    if iou_value > 0.5:
        print("  → Alta coincidencia (IoU > 0.5)")
    elif iou_value > 0.3:
        print("  → Coincidencia moderada (0.3 < IoU < 0.5)")
    else:
        print("  → Baja coincidencia (IoU < 0.3)")
else:
    print("No hay suficientes detecciones para comparar")
print("="*50)