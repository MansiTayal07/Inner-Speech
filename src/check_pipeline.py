import warnings
warnings.filterwarnings("ignore")

import mne
import numpy as np
from pathlib import Path
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (LeaveOneGroupOut, cross_val_score,
                                     permutation_test_score)

print("Script started")
root = Path(__file__).resolve().parent.parent
fs = 256
bands = [(4, 8), (8, 13), (13, 30), (30, 45)]

def bandpower(X):
    f, psd = welch(X, fs=fs, nperseg=256, axis=-1)
    feats = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        feats.append(np.log(psd[:, :, m].mean(axis=-1)))
    return np.concatenate(feats, axis=1)

F, cond, sess = [], [], []
for s in ["01", "02", "03"]:
    base = root / "data" / "ds003626" / "derivatives" / "sub-01" / f"ses-{s}"
    epochs = mne.read_epochs(base / f"sub-01_ses-{s}_eeg-epo.fif",
                             preload=True, verbose=False)
    events = np.load(base / f"sub-01_ses-{s}_events.dat", allow_pickle=True)
    t = epochs.times
    idx = (t >= 1.0) & (t < 3.0)               # same window as before
    F.append(bandpower(epochs.get_data()[:, :, idx]))
    cond.append(events[:, 2])                  # 0=pronounced, 1=inner, 2=visualized
    sess.append(np.full(len(events), int(s)))
    print("Session", s, "trials per condition:", np.bincount(events[:, 2]))

F = np.concatenate(F)
cond = np.concatenate(cond)
sess = np.concatenate(sess)

model = make_pipeline(StandardScaler(),
                      LogisticRegression(C=0.01, max_iter=2000,
                                         class_weight="balanced"))
logo = LeaveOneGroupOut()
s = cross_val_score(model, F, cond, cv=logo, groups=sess,
                    scoring="balanced_accuracy")
print("Condition decoding, session held out:", np.round(s, 3),
      f"mean {s.mean():.3f}")

print("Permutation test (about a minute)...")
score, perm, p = permutation_test_score(
    model, F, cond, cv=logo, groups=sess, scoring="balanced_accuracy",
    n_permutations=50, random_state=0)
print(f"Real {score:.3f} | shuffled mean {perm.mean():.3f} | p = {p:.3f}")
print("Chance level for 3 balanced classes: 0.333")