import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import pickle
from collections import deque

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_PATH        = "asl_model.keras"
ENCODER_PATH      = "label_encoder.pkl"
JZ_MODEL_PATH     = "jz_model.keras"
JZ_ENCODER_PATH   = "jz_label_encoder.pkl"
HAND_MODEL        = "hand_landmarker.task"
CONFIDENCE_THRESHOLD     = 0.6
JZ_CONFIDENCE_THRESHOLD  = 0.5
MOTION_THRESHOLD         = 2.5    # total fingertip movement to trigger capture
SEQUENCE_LENGTH          = 25
# ─────────────────────────────────────────────────────────────────────────────

# Load static model
model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "rb") as f:
    encoder = pickle.load(f)

# Load J/Z LSTM model
jz_model = tf.keras.models.load_model(JZ_MODEL_PATH)
with open(JZ_ENCODER_PATH, "rb") as f:
    jz_encoder = pickle.load(f)

# MediaPipe hand detector
base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# Rolling buffer for J/Z motion detection
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

cap = cv2.VideoCapture(0)
print("Starting webcam... press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    prediction_text = ""

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        # Draw hand dots
        h, w, _ = frame.shape
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # Flatten landmarks for this frame
        coords = [coord for lm in landmarks for coord in (lm.x, lm.y, lm.z)]
        frame_buffer.append(coords)

        # ── Check for J/Z motion ──────────────────────────────────────────
        jz_prediction = None
        fingertip_idx = [4, 8, 12, 16, 20]

        if len(frame_buffer) == SEQUENCE_LENGTH:
            fingertip_positions = np.array([
                [f[i * 3], f[i * 3 + 1]] for f in frame_buffer for i in fingertip_idx
            ]).reshape(SEQUENCE_LENGTH, len(fingertip_idx), 2)
            motion = np.sum([
                np.sum(np.linalg.norm(np.diff(fingertip_positions[:, i, :], axis=0), axis=1))
                for i in range(len(fingertip_idx))
            ])

            cv2.putText(frame, f"motion: {motion:.2f}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

            if motion > MOTION_THRESHOLD:
                # Run LSTM on the rolling buffer — it already contains the motion
                seq = np.array(frame_buffer, dtype=np.float32).reshape(1, SEQUENCE_LENGTH, 63)
                jz_probs = jz_model.predict(seq, verbose=0)[0]
                jz_confidence = np.max(jz_probs)
                cv2.putText(frame, f"J:{jz_probs[0]:.2f} Z:{jz_probs[1]:.2f} conf:{jz_confidence:.2f}", (20, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
                if jz_confidence >= JZ_CONFIDENCE_THRESHOLD:
                    jz_prediction = jz_encoder.inverse_transform([np.argmax(jz_probs)])[0]

        # ── Static model prediction ───────────────────────────────────────
        flat_coords = np.array(coords, dtype=np.float32).reshape(1, -1)
        probs = model.predict(flat_coords, verbose=0)[0]
        confidence = np.max(probs)
        predicted_class = encoder.inverse_transform([np.argmax(probs)])[0]

        # ── Pick final prediction ─────────────────────────────────────────
        if jz_prediction:
            prediction_text = f"{jz_prediction}  (motion)"
        elif confidence >= CONFIDENCE_THRESHOLD:
            prediction_text = f"{predicted_class}  ({confidence:.0%})"

    cv2.putText(frame, prediction_text, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    cv2.imshow("ASL Alphabet Recognizer", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()