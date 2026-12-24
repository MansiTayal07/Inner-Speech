import numpy as np
from pathlib import Path
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

print("Script started")

root = Path(__file__).resolve().parent.parent
d = np.load(root / "data" / "processed" / "sub01_ses01_cond1.npz")
X, y, times = d["X"], d["y"], d["times"]
fs = 256

bands = [(4, 8), (8, 13), (13, 30), (30, 45)]

def bandpower(X):
    f, psd = welch(X, fs=fs, nperseg=256, axis=-1)
    feats = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(psd[:, :, m].mean(axis=-1)))
    return np.concatenate(feats, axis=1)

model = make_pipeline(StandardScaler(),
                      LogisticRegression(alpha=100, max_iter=2000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)

# The part of the recording where the person is thinking the word
t0, t1 = 1.0, 3.0
idx = (times >= t0) & (times < t1)
feats = bandpower(X[:, :, idx])
scores = cross_val_score(model, feats, y, cv=cv)
print(f"Thinking window: accuracy={scores.mean():.3f} +/- {scores.std():.3f}")
print("Chance level: 0.250")