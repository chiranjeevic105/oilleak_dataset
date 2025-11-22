import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
import config

# -------------------- YOLOv5 Import Setup --------------------
YOLO_PATH = config.YOLO_REPO_PATH  # Path to your local yolov5 folder
if YOLO_PATH not in sys.path:
    sys.path.append(YOLO_PATH)

from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes, check_img_size
from utils.torch_utils import select_device
from utils.augmentations import letterbox

# -------------------- Global Variables --------------------
_model = None
_device = None


# -------------------- Load YOLOv5 Model --------------------
def load_model(force_reload=False):
    """Load YOLOv5 model using DetectMultiBackend."""
    global _model, _device

    if _model is not None and not force_reload:
        return _model

    weights_path = config.MODEL_PATH
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    _device = select_device('cuda' if torch.cuda.is_available() else 'cpu')
    _model = DetectMultiBackend(weights_path, device=_device, dnn=False)
    _model.eval()

    print(f"[INFO] ✅ YOLOv5 model loaded successfully on {_device}")
    return _model


# -------------------- Run Detection --------------------
def run_detection_on_image(image_path):
    """Run YOLOv5 detection and calculate oil leak percentage."""
    model = load_model()
    device = _device

    # Read image
    img0 = cv2.imread(image_path)
    if img0 is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Preprocess
    imgsz = 640
    stride = model.stride if hasattr(model, 'stride') else 32
    imgsz = check_img_size(imgsz, s=stride)

    img = letterbox(img0, new_shape=imgsz, stride=stride, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).to(device)
    img = img.float() / 255.0
    if len(img.shape) == 3:
        img = img[None]

    # Inference
    with torch.no_grad():
        pred = model(img)
        pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, max_det=1000)

    detections = []
    h, w = img0.shape[:2]
    total_area = h * w
    leak_area = 0

    # Process detections
    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], img0.shape).round()
            for *xyxy, conf, cls in reversed(det):
                x1, y1, x2, y2 = map(int, xyxy)
                leak_area += (x2 - x1) * (y2 - y1)
                cv2.rectangle(img0, (x1, y1), (x2, y2), (255, 0, 0), 3)
                detections.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'confidence': float(conf), 'class': int(cls)
                })

    # Leak percentage
    percent = (leak_area / total_area) * 100 if total_area > 0 else 0.0
    percent = float(np.clip(percent, 0.0, 100.0))

    # Annotate output
    cv2.putText(img0, f"Leak: {percent:.2f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    # Save result
    os.makedirs(config.RESULT_FOLDER, exist_ok=True)
    result_path = os.path.join(config.RESULT_FOLDER, os.path.basename(image_path))
    cv2.imwrite(result_path, img0)

    print(f"[INFO] Leak area: {percent:.2f}% | Detections: {len(detections)}")
    return result_path, percent, detections
