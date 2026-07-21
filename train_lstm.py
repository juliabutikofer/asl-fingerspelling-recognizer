import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH     = "jz_sequences.csv"
MODEL_PATH   = "jz_model.keras"
ENCODER_PATH = "jz_label_encoder.pkl"
FRAMES       = 25
LANDMARKS    = 21
COORDS       = 3                      # x, y, z
EPOCHS       = 50
BATCH_SIZE   = 32
# ─────────────────────────────────────────────────────────────────────────────

print("Loading sequences...")
df = pd.read_csv(CSV_PATH)

# Each row = one sequence: label + 25*21*3 = 1575 values
X = df.drop("label", axis=1).values.astype(np.float32)
y = df["label"].values

# Reshape into (n_samples, 25 frames, 63 landmark coords)
X = X.reshape(-1, FRAMES, LANDMARKS * COORDS)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)
print(f"Classes ({num_classes}): {list(encoder.classes_)}")

with open(ENCODER_PATH, "wb") as f:
    pickle.dump(encoder, f)

X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Training: {len(X_train)}  |  Validation: {len(X_val)}\n")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(FRAMES, LANDMARKS * COORDS)),
    tf.keras.layers.LSTM(64, return_sequences=False),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(num_classes, activation="softmax"),
])
model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=8, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
)

model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")
print(f"Final val accuracy: {max(history.history['val_accuracy']):.2%}")