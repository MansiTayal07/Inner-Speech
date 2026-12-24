import mne
import numpy as np
from pathlib import Path

base = (Path(__file__).resolve().parent.parent
        / "data" / "ds003626" / "derivatives" / "sub-01" / "ses-01")

epochs = mne.read_epochs(base / "sub-01_ses-01_eeg-epo.fif", preload=True, verbose=False)

print("Event ID mapping:", epochs.event_id)

codes, counts = np.unique(epochs.events[:, 2], return_counts=True)
print("Codes in the data:", dict(zip(codes, counts)))

events = np.load(base / "sub-01_ses-01_events.dat", allow_pickle=True)
print("Unique values per events column:")
for i in range(events.shape[1]):
    print("  column", i, ":", np.unique(events[:, i]))