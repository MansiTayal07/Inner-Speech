import mne
import numpy as np
from pathlib import Path

print("Script started")

root = Path(__file__).resolve().parent.parent
Xs, ys, sess = [], [], []

for s in ["01", "02", "03"]:
    base = root / "data" / "ds003626" / "derivatives" / "sub-01" / f"ses-{s}"
    epo = base / f"sub-01_ses-{s}_eeg-epo.fif"
    evt = base / f"sub-01_ses-{s}_events.dat"
    if not (epo.exists() and evt.exists()):
        print("Missing files for session", s)
        continue
    epochs = mne.read_epochs(epo, preload=True, verbose=False)
    events = np.load(evt, allow_pickle=True)
    mask = events[:, 2] == 1          # 1 = inner speech
    Xs.append(epochs.get_data()[mask])
    ys.append(events[mask, 1])        # 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT
    sess.append(np.full(mask.sum(), int(s)))
    times = epochs.times
    print("Session", s, "inner-speech trials:", mask.sum())

X = np.concatenate(Xs)
y = np.concatenate(ys)
session = np.concatenate(sess)
print("X shape:", X.shape)
print("Trials per direction:", np.bincount(y))

out = root / "data" / "processed"
out.mkdir(exist_ok=True)
np.savez(out / "sub01_all_cond1.npz", X=X, y=y, session=session, times=times)
print("Saved.")