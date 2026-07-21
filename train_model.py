import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# ── CONFIG ────────────────────────────────────────────────────────────────────
CSV_PATH    = "my_landmarks.csv"
MODEL_PATH  = "asl_model.keras"
ENCODER_PATH = "label_encoder.pkl"
EPOCHS      = 30
BATCH_SIZE  = 32
# ─────────────────────────────────────────────────────────────────────────────

# Load data
print("Loading landmarks...")
df = pd.read_csv(CSV_PATH)
X = df.drop("label", axis=1).values.astype(np.float32)
y = df["label"].values

# Encode labels (A→0, B→1, ...)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(encoder.classes_)
print(f"Classes ({num_classes}): {list(encoder.classes_)}")

# Save encoder so sign_language.py can decode predictions
with open(ENCODER_PATH, "wb") as f:
    pickle.dump(encoder, f)

# Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Training samples: {len(X_train)}  |  Validation samples: {len(X_val)}\n")

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax"),
])
model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Train
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=5, restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
)

# Save model
model.save(MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")
print(f"Final val accuracy: {max(history.history['val_accuracy']):.2%}")