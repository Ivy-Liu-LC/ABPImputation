import numpy as np
import pandas as pd

WINDOW_SIZE = 320
STRIDE = 160

df = pd.read_csv("p049780_ecg_art_ecgonly.csv")
ekg = df["ekg"].values
art = df["art"].values

N = len(ekg)
Xs = []
ys = []

for start in range(0, N - WINDOW_SIZE + 1, STRIDE):
    end = start + WINDOW_SIZE
    Xs.append(ekg[start:end])
    ys.append(art[start:end])

X = np.array(Xs)               # (num_windows, window_size)
y = np.array(ys)               # (num_windows, window_size)
X = X[..., np.newaxis]         # (num_windows, window_size, 1)

print("X shape:", X.shape)
print("y shape:", y.shape)

np.save("ecg_only_X.npy", X)
np.save("ecg_only_y.npy", y)
print("Saved ecg_only_X.npy and ecg_only_y.npy")


