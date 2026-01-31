import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("p049780_ecg_only_pred.csv")

# Plot first 5 seconds (assuming 100 Hz -> 500 samples)
n = 500
t = range(n)

plt.figure(figsize=(10, 4))
plt.plot(t, df["art_true"].values[:n], label="True ABP")
plt.plot(t, df["art_pred"].values[:n], label="Predicted ABP", alpha=0.7)
plt.xlabel("Sample")
plt.ylabel("ABP")
plt.title("ECG-only ABP prediction (first 5 s)")
plt.legend()
plt.tight_layout()
plt.show()

