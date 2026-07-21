import csv
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── CONFIG ────────────────────────────────────────────────────────────────────
HAND_MODEL         = "hand_landmarker.task"
OUTPUT_CSV         = "jz_sequences.csv"
FRAMES_PER_SEQ     = 25    # frames captured per motion clip
SEQUENCES_PER_LETTER = 100
LETTERS            = ["J", "Z"]
COUNTDOWN_SECONDS  = 3
# ─────────────────────────────────────────────────────────────────────────────

# Header: label + f0_x0, f0_y0, f0_z0, ..., f24_x20, f24_y20, f24_z20
header = ["label"] + [
    f"f{f}_{axis}{i}"
    for f in range(FRAMES_PER_SEQ)
    for i in range(21)
    for axis in ("x", "y", "z")
]

write_header = not os.path.exists(OUTPUT_CSV)

base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

def draw_overlay(frame, letter, seq_count, state, countdown=None, frame_count=None):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 120), (0, 0, 0), -1)
    cv2.putText(frame, f"Sign:  {letter}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)

    if state == "waiting":
        cv2.putText(frame, f"Sequences: {seq_count}/{SEQUENCES_PER_LETTER}   SPACE = record   S = skip   Q = quit",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
    elif state == "countdown":
        cv2.putText(frame, f"Get ready...  {countdown}", (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
    elif state == "capturing":
        bar_w = int((frame_count / FRAMES_PER_SEQ) * (frame.shape[1] - 40))
        cv2.rectangle(frame, (20, 75), (20 + bar_w, 100), (0, 200, 0), -1)
        cv2.putText(frame, "GO! Make the motion now", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

with open(OUTPUT_CSV, "a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow(header)

    for letter in LETTERS:
        seq_count = 0
        print(f"\n── Letter: {letter} ──  Press SPACE before each motion, S to skip, Q to quit")

        while seq_count < SEQUENCES_PER_LETTER:
            # ── WAITING STATE ─────────────────────────────────────────────
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Draw landmarks
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)
                if result.hand_landmarks:
                    h, w, _ = frame.shape
                    for lm in result.hand_landmarks[0]:
                        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), -1)

                draw_overlay(frame, letter, seq_count, "waiting")
                cv2.imshow("Capture Sequences", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    cap.release()
                    detector.close()
                    cv2.destroyAllWindows()
                    print(f"\nSaved to {OUTPUT_CSV}")
                    exit()
                elif key == ord("s"):
                    print(f"  Skipped {letter}")
                    seq_count = SEQUENCES_PER_LETTER  # break outer loop
                    break
                elif key == ord(" "):
                    break  # go to countdown

            if seq_count >= SEQUENCES_PER_LETTER:
                break

            # ── COUNTDOWN STATE ───────────────────────────────────────────
            import time
            for count in range(COUNTDOWN_SECONDS, 0, -1):
                deadline = time.time() + 1.0
                while time.time() < deadline:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = detector.detect(mp_image)
                    if result.hand_landmarks:
                        h, w, _ = frame.shape
                        for lm in result.hand_landmarks[0]:
                            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), -1)
                    draw_overlay(frame, letter, seq_count, "countdown", countdown=count)
                    cv2.imshow("Capture Sequences", frame)
                    cv2.waitKey(1)

            # ── CAPTURE STATE ─────────────────────────────────────────────
            sequence = []
            while len(sequence) < FRAMES_PER_SEQ:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)

                if result.hand_landmarks:
                    lms = result.hand_landmarks[0]
                    frame_landmarks = [coord for lm in lms for coord in (lm.x, lm.y, lm.z)]
                    sequence.append(frame_landmarks)

                    h, w, _ = frame.shape
                    for lm in lms:
                        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), -1)

                draw_overlay(frame, letter, seq_count, "capturing", frame_count=len(sequence))
                cv2.imshow("Capture Sequences", frame)
                cv2.waitKey(1)

            if len(sequence) == FRAMES_PER_SEQ:
                row = [letter] + [coord for frame_lms in sequence for coord in frame_lms]
                writer.writerow(row)
                seq_count += 1
                print(f"  {letter}: {seq_count}/{SEQUENCES_PER_LETTER}")
            else:
                print(f"  Hand lost during capture — try again")

        print(f"  ✓ Done with {letter}")

cap.release()
detector.close()
cv2.destroyAllWindows()
print(f"\nDone! Sequences saved to {OUTPUT_CSV}")
print("Next: run python train_lstm.py")