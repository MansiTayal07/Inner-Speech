import openneuro as on
from pathlib import Path

target = Path(__file__).resolve().parent.parent / "data" / "ds003626"
target.mkdir(parents=True, exist_ok=True)

print("Starting download to:", target)

on.download(
    dataset="ds003626",
    target_dir=target,
    include=["sub-01/*"],
)

print("Finished.")s