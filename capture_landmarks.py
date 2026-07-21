import csv
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── CONFIG ────────────────────────────────────────────────────────────────────
HAND_MODEL      = "hand_landmarker.task"
OUTPUT_CSV      = "my_landmarks.csv"
SAMPLES_PER_LETTER = 300
LETTERS         = ["A","B","C","D","E","F","G","H","I","K","L","M","N","O","P","Q","R","S","T","U","V","W","X","Y"]
# ─────────────────────────────────────────────────────────────────────────────

# If output file doesn't exist yet, write the header
write_header = not os.path.exists(OUTPUT_CSV)
header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

with open(OUTPUT_CSV, "a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow(header)

    for letter in LETTERS:
        captured = 0
        capturing = False

        print(f"\n── Letter: {letter} ──  Press SPACE to start, S to skip, Q to quit")

        while captured < SAMPLES_PER_LETTER:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_image)

            hand_detected = bool(result.hand_landmarks)

            # Draw landmarks if hand found
            if hand_detected:
                h, w, _ = frame.shape
                for lm in result.hand_landmarks[0]:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Capture landmarks if active
            if capturing and hand_detected:
                landmarks = result.hand_landmarks[0]
                row = [letter] + [coord for lm in landmarks for coord in (lm.x, lm.y, lm.z)]
                writer.writerow(row)
                captured += 1

            # ── UI overlay ───────────────────────────────────────────────────
            # Background bar for readability
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 110), (0, 0, 0), -1)

            # Letter
            cv2.putText(frame, f"Sign:  {letter}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)

            # Status
            if capturing:
                bar_w = int((captured / SAMPLES_PER_LETTER) * (frame.shape[1] - 40))
                cv2.rectangle(frame, (20, 70), (20 + bar_w, 95), (0, 200, 0), -1)
                cv2.putText(frame, f"{captured}/{SAMPLES_PER_LETTER}", (20, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if not hand_detected:
                    cv2.putText(frame, "No hand detected", (20, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)
            else:
                cv2.putText(frame, "SPACE = start   S = skip   Q = quit", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)

            cv2.imshow("Capture Landmarks", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("Quitting early.")
                cap.release()
                detector.close()
                cv2.destroyAllWindows()
                exit()
            elif key == ord("s"):
                print(f"  Skipped {letter}")
                break
            elif key == ord(" ") and not capturing:
                capturing = True
                print(f"  Capturing {letter}...")

        if captured > 0:
            print(f"  ✓ Saved {captured} samples for {letter}")

cap.release()
detector.close()
cv2.destroyAllWindows()
print(f"\nDone! Samples saved to {OUTPUT_CSV}")
print("Next: merge into landmarks.csv and retrain.")