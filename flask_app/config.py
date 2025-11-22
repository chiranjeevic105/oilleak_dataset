import os

# -------------------- BASE PATHS --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Flask folders
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

# Database (optional)
DB_PATH = os.path.join(BASE_DIR, "database", "detections.db")

# -------------------- YOLOv5 CONFIG --------------------
YOLO_REPO_PATH = r"C:\Users\chira\OneDrive\Desktop\OILLEAK_DATASET\yolov5"
MODEL_PATH = os.path.join(YOLO_REPO_PATH, "runs", "train", "oil_leak_model4", "weights", "best.pt")

# -------------------- Reference & Color Settings --------------------
REF_CROPS_DIR = r"C:\Users\chira\OneDrive\Desktop\OILLEAK_DATASET\color_refs"

# JSON file containing HEX color codes for each reference image
COLOR_CODES_PATH = os.path.join(REF_CROPS_DIR, "color_codes.json")

# Tolerance for matching HEX colors (0–255)
COLOR_TOLERANCE = 40  # ↑ increase for looser match, decrease for stricter match

# -------------------- DETECTION SETTINGS --------------------
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALERT_THRESHOLD_PERCENT = 5.0
ALERT_COOLDOWN = 30

# -------------------- EMAIL ALERT SETTINGS --------------------
EMAIL_SENDER = "your_email@gmail.com"
EMAIL_PASSWORD = "your_app_password"
EMAIL_RECEIVER = "receiver_email@gmail.com"

# -------------------- TWILIO SMS CONFIG --------------------
TWILIO_SID = "your_twilio_account_sid"
TWILIO_AUTH = "your_twilio_auth_token"
TWILIO_FROM = "+1234567890"
TWILIO_TO = "+919876543210"

# -------------------- AUTO-CREATE FOLDERS --------------------
for path in [UPLOAD_FOLDER, RESULT_FOLDER, os.path.dirname(DB_PATH), REF_CROPS_DIR]:
    os.makedirs(path, exist_ok=True)

# -------------------- DEBUG INFO --------------------
print("[CONFIG] Base Directory:", BASE_DIR)
print("[CONFIG] YOLO Repo Path:", YOLO_REPO_PATH)
print("[CONFIG] Model Path:", MODEL_PATH)
print("[CONFIG] Upload Folder:", UPLOAD_FOLDER)
print("[CONFIG] Result Folder:", RESULT_FOLDER)
print("[CONFIG] Reference Crops Folder:", REF_CROPS_DIR)
print("[CONFIG] Color Codes Path:", COLOR_CODES_PATH)
print("[CONFIG] Color Tolerance:", COLOR_TOLERANCE)
