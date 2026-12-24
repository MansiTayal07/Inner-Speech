import warnings
warnings.filterwarnings("ignore")

import numpy as np
from pathlib import Path
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (StratifiedKFold, LeaveOneGroupOut,
                                     cross_val_score, permutation_test_score)

print("Script started")

root = Path(__file__).resolve().parent.parent
d = np.load(root / "data" / "processed" / "sub01_all_cond1.npz")
X, y, session, times = d["X"], d["y"], d["session"], d["times"]
fs = 256

bands = [(4, 8), (8, 13), (13, 30), (30, 45)]

def bandpower(X):
    f, psd = welch(X, fs=fs, nperseg=min(256, X.shape[-1]), axis=-1)
    feats = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(psd[:, :, m].mean(axis=-1)))
    return np.concatenate(feats, axis=1)

# The cue window: the arrow is on screen (chosen before looking at results)
idx = (times >= 0.0) & (times < 0.5)
feats = bandpower(X[:, :, idx])
print("Feature matrix:", feats.shape)

model = make_pipeline(StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=2000))

logo = LeaveOneGroupOut()
s2 = cross_val_score(model, feats, y, cv=logo, groups=session)
print("Session held out: per session", np.round(s2, 3), f"mean {s2.mean():.3f}")

sc, perm, p = permutation_test_score(
    model, feats, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
    n_permutations=100, random_state=0)
print(f"Mixed sessions: real {sc:.3f} | shuffled mean {perm.mean():.3f} | p = {p:.3f}")
print("Chance level: 0.250")