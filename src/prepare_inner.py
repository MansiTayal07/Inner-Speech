import mne
import numpy as np
from pathlib import Path

print("Script started")

root = Path(__file__).resolve().parent.parent
base = root / "data" / "ds003626" / "derivatives" / "sub-01" / "ses-01"

epochs = mne.read_epochs(base / "sub-01_ses-01_eeg-epo.fif", preload=True, verbose=False)
events = np.load(base / "sub-01_ses-01_events.dat", allow_pickle=True)

direction = events[:, 1]
condition = events[:, 2]

mask = condition == 1          # candidate inner-speech trials (to be verified)
X = epochs.get_data()[mask]    # (trials, channels, samples)
y = direction[mask]            # 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Trials per direction:", np.bincount(y))

out = root / "data" / "processed"
out.mkdir(exist_ok=True)
np.savez(out / "sub01_ses01_cond1.npz", X=X, y=y, times=epochs.times)
print("Saved to:", out / "sub01_ses01_cond1.npz")