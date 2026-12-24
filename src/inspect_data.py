from pathlib import Path
from collections import Counter

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

if not DATA_DIR.exists():
    raise SystemExit(f"{DATA_DIR} does not exist")

files = [p for p in DATA_DIR.rglob("*") if p.is_file()]
print(f"Data folder: {DATA_DIR}")
print(f"Total files: {len(files)}")

if not files:
    print("The folder is empty. The dataset still needs to be downloaded.")
else:
    ext_counts = Counter(p.suffix.lower() for p in files)
    print("\nFile types:")
    for ext, n in ext_counts.most_common():
        print(f"  {ext or '(no extension)'}: {n}")

    total_gb = sum(p.stat().st_size for p in files) / 1e9
    print(f"\nTotal size: {total_gb:.2f} GB")

    print("\nSample of files:")
    for p in files[:15]:
        print(" ", p.relative_to(DATA_DIR))