import subprocess
from flask import Flask, render_template, request, redirect
from werkzeug.utils import secure_filename
import os
import numpy as np
import cv2
import shutil
import json
import csv
import datetime
import config

app = Flask(__name__)

# -------------------- Directory Setup --------------------
os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
os.makedirs(config.RESULT_FOLDER, exist_ok=True)

# CSV file path to store detection history
HISTORY_CSV = os.path.join(os.path.dirname(__file__), "detections.csv")

# Create CSV file with header if not exists
if not os.path.exists(HISTORY_CSV):
    with open(HISTORY_CSV, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "leak_percent", "image_path"])  # header

# -------------------- Load Color Codes --------------------
COLOR_CODES = {}
if os.path.exists(config.COLOR_CODES_PATH):
    with open(config.COLOR_CODES_PATH, "r") as f:
        COLOR_CODES = json.load(f)
    print(f"[INFO] Loaded HEX color codes: {len(COLOR_CODES)}")
else:
    print("[WARN] No color_codes.json found at", config.COLOR_CODES_PATH)


# -------------------- Utility Functions --------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS


def hex_to_bgr(hex_code):
    """Convert HEX (#RRGGBB) → BGR tuple."""
    hex_code = hex_code.strip().lstrip("#")
    r, g, b = tuple(int(hex_code[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def parse_yolo_results(result_dir, filename):
    leak_count, avg_conf, leak_percent = 0, 0.0, 0.0
    label_file = os.path.join(result_dir, "labels", os.path.splitext(filename)[0] + ".txt")
    if os.path.exists(label_file):
        try:
            with open(label_file, "r") as f:
                lines = [list(map(float, l.strip().split())) for l in f if l.strip()]
            detections = []
            for det in lines:
                if len(det) == 5:
                    det.append(1.0)
                elif len(det) > 6:
                    det = det[:6]
                detections.append(det)
            detections = np.array(detections)
            leak_count = len(detections)
            avg_conf = round(float(np.mean(detections[:, 5])) * 100, 2)
            areas = detections[:, 3] * detections[:, 4]
            leak_percent = min(round(float(np.sum(areas) * 100), 2), 100.0)
        except Exception as e:
            print(f"[WARN] Could not parse detections file: {e}")
    return leak_count, avg_conf, leak_percent


# -------------------- CSV Helper Functions --------------------
def save_to_csv(leak_percent, image_path):
    """Save detection result to CSV file."""
    with open(HISTORY_CSV, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            leak_percent,
            image_path
        ])
    print(f"[INFO] Saved to CSV: {leak_percent}% → {image_path}")


def read_csv_history():
    """Read detection history from CSV."""
    data = []
    if os.path.exists(HISTORY_CSV):
        with open(HISTORY_CSV, mode="r") as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                try:
                    data.append((row[0], float(row[1]), row[2]))
                except Exception:
                    continue
    return list(reversed(data))  # latest first


# -------------------- Postprocessing --------------------
def postprocess_leak_mask(yolo_detected_image, label_path, result_dir, filename):
    """Apply color/HSV-based leak masking inside YOLO bounding boxes."""
    img = cv2.imread(yolo_detected_image)
    if img is None:
        print(f"[ERROR] Cannot read {yolo_detected_image}")
        return None, None, 0.0

    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    final_img = img.copy()
    base_name = os.path.splitext(filename)[0]

    if not os.path.exists(label_path):
        print(f"[WARN] Label file not found: {label_path}")
        return None, None, 0.0

    with open(label_path, "r") as f:
        lines = [list(map(float, l.strip().split())) for l in f if l.strip()]
    detections = []
    for det in lines:
        if len(det) == 5:
            det.append(1.0)
        elif len(det) > 6:
            det = det[:6]
        detections.append(det)
    detections = np.array(detections).reshape(-1, 6)

    has_ref = base_name in COLOR_CODES
    target_bgr_list = [hex_to_bgr(hx) for hx in COLOR_CODES.get(base_name, [])]

    for det in detections:
        _, cx, cy, bw, bh, conf = det
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        if has_ref:
            print(f"[INFO] HEX color matching for {base_name} inside bounding box.")
            roi_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            for color in target_bgr_list:
                tol = getattr(config, "COLOR_TOLERANCE", 40)
                lower = np.array([max(c - tol, 0) for c in color], dtype=np.uint8)
                upper = np.array([min(c + tol, 255) for c in color], dtype=np.uint8)
                color_mask = cv2.inRange(roi, lower, upper)
                roi_mask = cv2.bitwise_or(roi_mask, color_mask)
            kernel = np.ones((5, 5), np.uint8)
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            final_img[y1:y2, x1:x2][roi_mask == 255] = (0, 0, 0)
            mask[y1:y2, x1:x2] = roi_mask
        else:
            print(f"[INFO] HSV fallback detection for {filename}")
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            dark_blue_mask = cv2.inRange(hsv, (97, 38, 28), (129, 255, 195))
            light_blue_mask = cv2.inRange(hsv, (88, 28, 110), (104, 120, 245))
            wet_black_mask = cv2.inRange(hsv, (0, 40, 44), (180, 255, 150))
            brown_mask = cv2.inRange(hsv, (10, 28, 20), (28, 180, 190))
            wet_black_mask = cv2.bitwise_and(wet_black_mask, cv2.bitwise_not(brown_mask))
            combined = cv2.bitwise_or(cv2.bitwise_or(dark_blue_mask, light_blue_mask), wet_black_mask)
            kernel = np.ones((5, 5), np.uint8)
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
            final_img[y1:y2, x1:x2][combined == 255] = (0, 0, 0)
            mask[y1:y2, x1:x2] = combined

    # Invert mask before saving (white ↔ black)
    mask = cv2.bitwise_not(mask)

    # Save final images
    mask_path = os.path.join(result_dir, f"mask_{filename}")
    black_path = os.path.join(result_dir, f"blackened_{filename}")
    cv2.imwrite(mask_path, mask)
    cv2.imwrite(black_path, final_img)

    leak_pixel_coverage = round((np.sum(mask == 0) / (h * w)) * 100, 2)
    return mask_path, black_path, leak_pixel_coverage


# -------------------- Flask Routes --------------------
@app.route('/')
def home():
    return render_template('upload.html')


@app.route('/dashboard')
def dashboard():
    """Dashboard showing detection history from CSV."""
    data = read_csv_history()
    return render_template("dashboard.html", data=data)


@app.route('/upload', methods=['POST'])
def upload():
    file = request.files.get('image')
    if not file or file.filename == '':
        return redirect(request.url)
    if not allowed_file(file.filename):
        return 'Invalid file type', 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(config.UPLOAD_FOLDER, filename)
    file.save(filepath)

    yolov5_detect = os.path.join(config.YOLO_REPO_PATH, 'detect.py')
    venv_python = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '.venv', 'Scripts', 'python.exe')
    )

    result_dir = os.path.join(config.YOLO_REPO_PATH, 'runs', 'detect', 'flask_results')
    os.makedirs(result_dir, exist_ok=True)

    command = [
        venv_python, yolov5_detect,
        '--weights', config.MODEL_PATH,
        '--img', '416',
        '--conf-thres', '0.25',
        '--source', filepath,
        '--project', os.path.join(config.YOLO_REPO_PATH, 'runs', 'detect'),
        '--name', 'flask_results',
        '--exist-ok',
        '--save-txt',
        '--save-conf'
    ]
    subprocess.run(command, capture_output=True, text=True, check=True)

    result_image_path = None
    for ext in ['.jpg', '.png']:
        possible = os.path.join(result_dir, os.path.splitext(filename)[0] + ext)
        if os.path.exists(possible):
            result_image_path = possible
            break

    if not result_image_path:
        return "Detection output not found.", 500

    label_file = os.path.join(result_dir, "labels", os.path.splitext(filename)[0] + ".txt")

    mask_path, black_path, pixel_coverage = postprocess_leak_mask(
        result_image_path, label_file, result_dir, filename
    )

    static_results = os.path.join(os.path.dirname(__file__), 'static', 'flask_results')
    os.makedirs(static_results, exist_ok=True)

    def move_to_static(path):
        if path and os.path.exists(path):
            dst = os.path.join(static_results, os.path.basename(path))
            shutil.copy(path, dst)
            return f"flask_results/{os.path.basename(path)}"
        return None

    rel_result = move_to_static(result_image_path)
    rel_mask = move_to_static(mask_path)
    rel_black = move_to_static(black_path)

    leak_count, avg_conf, leak_percent = parse_yolo_results(result_dir, filename)

    # Save result to CSV history
    save_to_csv(leak_percent, rel_black)

    return render_template(
        'result.html',
        result_image=rel_result,
        mask_image=rel_mask,
        blackened_image=rel_black,
        percentage=round(leak_percent, 2),
        leak_count=leak_count,
        avg_conf=round(avg_conf, 2),
        pixel_coverage=pixel_coverage
    )


if __name__ == '__main__':
    app.run(debug=True)
