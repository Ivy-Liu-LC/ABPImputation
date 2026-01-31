import os
import numpy as np
import pandas as pd
from abpimputation.ABPImputer import ABPImputer

# Paths
DATA_DIR = "/Users/qiongzhang/data/abp_mimic"
FILENAME = "p049780_matrix.npy"
in_path = os.path.join(DATA_DIR, FILENAME)

# Load full 3D array: (segments, time, channels)
arr = np.load(in_path, allow_pickle=True)
print("Full array shape:", arr.shape)  # expect (550, 3200, 7)

# Use first segment: (time, channels)
seg = arr[0]
print("Segment shape:", seg.shape)     # expect (3200, 7)

# Add batch axis: (1, time, channels)
X = np.expand_dims(seg, axis=0)
print("Input to model X shape:", X.shape)

# Instantiate imputer and predict
abp = ABPImputer()
y_pred = abp.predict(X)

print("Prediction raw shape:", y_pred.shape)

# Assume last channel (index 6) is true ABP, as in project_configs.abp_col = 6
true_abp = seg[:, 6]
n_samples = min(len(true_abp), y_pred.shape[0])

out_df = pd.DataFrame(
    {
        "art_true": true_abp[:n_samples],
        "art_pred": y_pred[:n_samples].flatten(),
    }
)
out_df.to_csv("p049780_abp_pred_from_npy.csv", index=False)
print("Saved p049780_abp_pred_from_npy.csv")

