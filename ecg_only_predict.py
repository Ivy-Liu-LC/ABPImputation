import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import tensorflow as tf

WINDOW_SIZE = 320
STRIDE = 160

model = load_model("ecg_only_model.keras",compile=False)
print("Model loaded.")

# Optional: recompile if you ever want to evaluate/continue training
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="mse",
    metrics=["mae"]
)

df = pd.read_csv("p049780_ecg_art_ecgonly.csv")
ekg = df["ekg"].values
art_true = df["art"].values

N = len(ekg)
pred_abp = np.zeros_like(art_true, dtype=float)
counts = np.zeros_like(art_true, dtype=float)

for start in range(0, N - WINDOW_SIZE + 1, STRIDE):
    end = start + WINDOW_SIZE
    window = ekg[start:end]
    X_win = window[np.newaxis, :, np.newaxis]
    y_win = model.predict(X_win, verbose=0)[0, :, 0]
    pred_abp[start:end] += y_win
    counts[start:end] += 1.0

mask = counts > 0
pred_abp[mask] /= counts[mask]

out_df = pd.DataFrame({"art_true": art_true, "art_pred": pred_abp})
out_df.to_csv("p049780_ecg_only_pred.csv", index=False)
print("Saved p049780_ecg_only_pred.csv")

