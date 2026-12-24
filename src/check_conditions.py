import mne
import numpy as np
import pandas as pd
from pathlib import Path

print("Script started")

base = (Path(__file__).resolve().parent.parent
        / "data" / "ds003626" / "derivatives" / "sub-01" / "ses-01")

epochs = mne.read_epochs(base / "sub-01_ses-01_eeg-epo.fif", preload=False, verbose=False)
events = np.load(base / "sub-01_ses-01_events.dat", allow_pickle=True)

word_codes = epochs.events[:, 2]          # 31..34
direction = events[:, 1]                  # 0..3
condition = events[:, 2]                  # 0..2

print("\nTrials per condition:")
print(pd.Series(condition).value_counts().sort_index())

print("\nCondition x direction (events.dat):")
print(pd.crosstab(condition, direction))

print("\nWord code (from .fif) x direction (from .dat):")
print(pd.crosstab(word_codes, direction))