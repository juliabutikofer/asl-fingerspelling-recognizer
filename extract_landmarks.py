import os
import csv
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── CONFIG ────────────────────────────────────────────────────────────────────
TRAIN_DIR   = "data/archive (1)/asl_alphabet_train/asl_alphabet_train"
OUTPUT_CSV  = "landmarks.csv"
MODEL_PATH  = "hand_landmarker.task"
MAX_SAMPLES_PER_CLASS = 500   # set to None to process every image
# ─────────────────────────────────────────────────────────────────────────────

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    classes = sorted(os.listdir(TRAIN_DIR))
    print(f"Found {len(classes)} classes: {classes}\n")

    for label in classes:
        class_dir = os.path.join(TRAIN_DIR, label)
        if not os.path.isdir(class_dir):
            continue

        image_files = [
            fn for fn in os.listdir(class_dir)
            if fn.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if MAX_SAMPLES_PER_CLASS:
            image_files = image_files[:MAX_SAMPLES_PER_CLASS]

        saved = 0
        for filename in image_files:
            path = os.path.join(class_dir, filename)
            image = cv2.imread(path)
            if image is None:
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                row = [label] + [coord for lm in landmarks for coord in (lm.x, lm.y, lm.z)]
                writer.writerow(row)
                saved += 1

        print(f"  {label}: {saved}/{len(image_files)} images processed")

detector.close()
print(f"\nDone! Landmarks saved to {OUTPUT_CSV}")