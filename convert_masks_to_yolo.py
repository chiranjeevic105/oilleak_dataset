import os
import cv2
import numpy as np
from tqdm import tqdm

def find_image_for_mask(mask_name, images_dir):
    """Finds a matching image (.jpg, .jpeg, .png) for a given mask name."""
    # Remove '_mask' and extension
    base_name = mask_name.replace('_mask', '').split('.')[0].lower()
    for ext in ['.jpg', '.jpeg', '.png']:
        for file in os.listdir(images_dir):
            if file.split('.')[0].lower() == base_name:
                if file.lower().endswith(ext):
                    return os.path.join(images_dir, file)
    return None


def convert_masks_to_yolo(images_dir, masks_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    mask_files = [f for f in os.listdir(masks_dir) if f.lower().endswith('.png')]

    for mask_name in tqdm(mask_files, desc=f"Converting {os.path.basename(os.path.dirname(images_dir))} set"):
        mask_path = os.path.join(masks_dir, mask_name)
        image_path = find_image_for_mask(mask_name, images_dir)

        if image_path is None:
            print(f"⚠️ No matching image found for {mask_name}")
            continue

        # Read mask
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            print(f"⚠️ Could not read mask {mask_path}")
            continue

        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        # Normalize + threshold
        mask = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX)
        _, thresh = cv2.threshold(mask, 50, 255, cv2.THRESH_BINARY)

        # Find contours
        contours, _ = cv2.findContours(thresh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"⚠️ No objects found in mask {mask_name}")
            continue

        # Load image for size reference
        image = cv2.imread(image_path)
        if image is None:
            print(f"⚠️ Could not read image {image_path}")
            continue
        h, w = image.shape[:2]

        # Save YOLO label
        label_path = os.path.join(output_dir, os.path.splitext(mask_name)[0].replace('_mask', '') + '.txt')
        with open(label_path, 'w') as f:
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < 5 or bh < 5:
                    continue

                # Normalize for YOLO format
                x_center = (x + bw / 2) / w
                y_center = (y + bh / 2) / h
                width = bw / w
                height = bh / h
                f.write(f"0 {x_center} {y_center} {width} {height}\n")

    print(f"✅ Conversion complete for {os.path.basename(os.path.dirname(images_dir))} set → {output_dir}\n")


# ---------------- MAIN -----------------
base_path = r"C:\Users\chira\OneDrive\Desktop\OILLEAK_DATASET"

convert_masks_to_yolo(
    images_dir=os.path.join(base_path, "train", "images"),
    masks_dir=os.path.join(base_path, "train", "labels"),
    output_dir=os.path.join(base_path, "train", "yolo_labels")
)

convert_masks_to_yolo(
    images_dir=os.path.join(base_path, "test", "images"),
    masks_dir=os.path.join(base_path, "test", "labels"),
    output_dir=os.path.join(base_path, "test", "yolo_labels")
)

print("🎯 All sets converted successfully!")
