import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from pathlib import Path
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     LeaveOneGroupOut, cross_val_score,
                                     permutation_test_score)

print("Script started")

root = Path(__file__).resolve().parent.parent
d = np.load(root / "data" / "processed" / "sub01_all_cond1.npz")
X, y, session, times = d["X"], d["y"], d["session"], d["times"]
fs = 256
print("Trials:", X.shape[0], "| per direction:", np.bincount(y))

bands = [(4, 8), (8, 13), (13, 30), (30, 45)]

def bandpower(X):
    f, psd = welch(X, fs=fs, nperseg=256, axis=-1)
    feats = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(psd[:, :, m].mean(axis=-1)))
    return np.concatenate(feats, axis=1)

# Thinking window chosen in advance from the paper (trial 1.5-3.5 s)
idx = (times >= 1.0) & (times < 3.0)
feats = bandpower(X[:, :, idx])
print("Feature matrix:", feats.shape)

model = make_pipeline(StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=2000))

# Test 1: trials from all sessions mixed
cv1 = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
s1 = cross_val_score(model, feats, y, cv=cv1)
print(f"Test 1 (mixed sessions):      {s1.mean():.3f} +/- {s1.std():.3f}")

# Test 2: train on two sessions, test on the third
logo = LeaveOneGroupOut()
s2 = cross_val_score(model, feats, y, cv=logo, groups=session)
print("Test 2 (session held out):    per session", np.round(s2, 3),
      f"mean {s2.mean():.3f}")

# Permutation tests: shuffle the labels 100 times
print("Running permutation tests (about a minute)...")
sc1, perm1, p1 = permutation_test_score(
    model, feats, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
    n_permutations=100, random_state=0)
print(f"Test 1 real {sc1:.3f} | shuffled mean {perm1.mean():.3f} | p = {p1:.3f}")

sc2, perm2, p2 = permutation_test_score(
    model, feats, y, cv=logo, groups=session,
    n_permutations=100, random_state=0)
print(f"Test 2 real {sc2:.3f} | shuffled mean {perm2.mean():.3f} | p = {p2:.3f}")

print("Chance level for 4 balanced classes: 0.250")