from pathlib import Path

import pandas as pd

from app.config import PROCESSED_DIR, RAW_DIR

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")

csv_path = csv_files[0]
df = pd.read_csv(csv_path, nrows=5000, low_memory=False)

report = []
report.append("# Dataset Schema Report\n")
report.append(f"CSV: `{csv_path}`\n")
report.append("## Columns\n")

for col in df.columns:
    null_rate = df[col].isna().mean()
    report.append(f"- `{col}`: `{df[col].dtype}` null={null_rate:.2%}")

sample_cols = [
    c for c in [
        "id", "title", "original_title", "overview", "tagline", "genres",
        "release_date", "runtime", "vote_average", "vote_count",
        "popularity", "original_language", "adult", "status",
    ]
    if c in df.columns
]

report.append("\n## Sample Rows\n")
report.append(df[sample_cols].head(10).to_markdown(index=False))

out = PROCESSED_DIR / "schema_report.md"
out.write_text("\n".join(report), encoding="utf-8")

print("\n".join(report))
print(f"\nWrote {out}")
