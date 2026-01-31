import os
import numpy as np
import pandas as pd

DATA_DIR = "/Users/qiongzhang/data/abp_mimic"
FILENAME = "p049780_matrix.npy"
in_path = os.path.join(DATA_DIR, FILENAME)

arr = np.load(in_path, allow_pickle=True)
print("Full array shape:", arr.shape)

# Use first segment
seg = arr[0]  # (time, channels)
print("Segment shape:", seg.shape)

# Assume: channel 0 = ekg, channel 6 = art
ekg = seg[:, 0]
art = seg[:, 6]

df = pd.DataFrame({"ekg": ekg, "art": art})
print(df.head())

df.to_csv("p049780_ecg_art_ecgonly.csv", index=False)
print("Saved p049780_ecg_art_ecgonly.csv")


