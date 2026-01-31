import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

X = np.load("ecg_only_X.npy")
y = np.load("ecg_only_y.npy")

print("Loaded X:", X.shape, "y:", y.shape)

num = X.shape[0]
split = int(num * 0.8) if num > 1 else num
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

window_size = X.shape[1]

inputs = layers.Input(shape=(window_size, 1))
x = layers.Conv1D(32, 5, padding="same", activation="relu")(inputs)
x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
x = layers.Conv1D(32, 5, padding="same", activation="relu")(x)
outputs = layers.Conv1D(1, 1, padding="same")(x)

model = models.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=["mae"]
)

model.summary()

history = model.fit(
    X_train, y_train[..., np.newaxis],
    validation_data=(X_val, y_val[..., np.newaxis]) if split < num else None,
    epochs=10,
    batch_size=4
)

model.save("ecg_only_model.keras")
print("Saved ecg_only_model.keras")


