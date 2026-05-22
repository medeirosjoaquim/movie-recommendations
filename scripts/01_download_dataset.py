import shutil
from pathlib import Path

import kagglehub

from app.config import DATASET_SLUG, RAW_DIR

RAW_DIR.mkdir(parents=True, exist_ok=True)

path = Path(kagglehub.dataset_download(DATASET_SLUG))
print(f"Downloaded dataset path: {path}")

csv_files = list(path.rglob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {path}")

csv_files = sorted(csv_files, key=lambda p: p.stat().st_size, reverse=True)
source_csv = csv_files[0]

target_csv = RAW_DIR / source_csv.name
if not target_csv.exists():
    shutil.copy2(source_csv, target_csv)

print(f"Using CSV: {target_csv}")
print("All discovered CSV files:")

for file in csv_files:
    size_mb = file.stat().st_size / 1024 / 1024
    print(f"  - {file} ({size_mb:.2f} MB)")
