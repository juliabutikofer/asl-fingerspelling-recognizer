# ASL Fingerspelling Recognizer

A real-time American Sign Language (ASL) alphabet recognizer built in Python. Uses MediaPipe for hand landmark detection, TensorFlow for classification, and OpenCV for webcam capture.

## Models

**Static letter classifier** — trained on hand landmark data captured from personal webcam footage. Achieves 98.9% accuracy across 26 letters.

**LSTM motion model** — secondary model for motion-based letters (J, Z) that require movement to distinguish.

## Files

- `sign_language.py` — main script, runs real-time recognition via webcam
- `capture_landmarks.py` — captures hand landmark data for training
- `train_model.py` — trains the static classifier
- `capture_sequences.py` — captures motion sequences for J/Z
- `train_lstm.py` — trains the LSTM model

## Requirements
``
 mediapipe
tensorflow
opencv-python
numpy
scikit-learn
```
