"""Build submission_code.zip for hackathon upload."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "submission_code.zip"

FILES = [
    "feature_engineering.py",
    "train_pipeline.py",
    "cleanup.py",
    "run.bat",
    "requirements.txt",
    "solution_notebook.ipynb",
    "APPROACH.txt",
]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for name in FILES:
        p = ROOT / name
        if p.exists():
            zf.write(p, name)
            print(f"  Added: {name}")
        else:
            print(f"  SKIP (missing): {name}")

print(f"\nCreated: {OUT}")
print(f"Size: {OUT.stat().st_size:,} bytes")
