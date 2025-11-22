import cv2, numpy as np, os

ref_dir = r"C:\Users\chira\OneDrive\Desktop\OILLEAK_DATASET\color_refs"
ranges = []

for file in os.listdir(ref_dir):
    if not file.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue
    img = cv2.imread(os.path.join(ref_dir, file))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)
    hmin, hmax = np.min(h), np.max(h)
    smin, smax = np.min(s), np.max(s)
    vmin, vmax = np.min(v), np.max(v)

    ranges.append(((hmin, smin, vmin), (hmax, smax, vmax)))
    print(f"{file} → H:{hmin}-{hmax}, S:{smin}-{smax}, V:{vmin}-{vmax}")

np.save(os.path.join(ref_dir, "hsv_bounds.npy"), np.array(ranges))
print("✅ Saved HSV ranges to hsv_bounds.npy")
