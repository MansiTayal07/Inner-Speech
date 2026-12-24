import mne
import numpy as np
from pathlib import Path

base = (Path(__file__).resolve().parent.parent
        / "data" / "ds003626" / "derivatives" / "sub-01" / "ses-01")

epochs = mne.read_epochs(base / "sub-01_ses-01_eeg-epo.fif", preload=True)
events = np.load(base / "sub-01_ses-01_events.dat", allow_pickle=True)

print(epochs)
print("Data shape (trials, channels, samples):", epochs.get_data().shape)
print("Sampling rate:", epochs.info["sfreq"])
print("Time range (s):", epochs.tmin, "to", epochs.tmax)
print("Events shape:", events.shape)
print("First 5 events:\n", events[:5])