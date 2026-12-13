"""
Remove bad clips from your recorded session files (a backup is saved first).

Run from the SignBridge folder. Use the clip names exactly as check_custom_data prints them:
    python -m src.preprocessing.drop_clips 20261212-185947_029 20261212-185947_030

Backups go to datasets/custom_static/backup/ (they are NOT used for training).
"""
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

WEBCAM_DIR = Path("datasets/custom_static/webcam")
BACKUP_DIR = Path("datasets/custom_static/backup")

clips = sys.argv[1:]
if not clips:
    print(__doc__)
    raise SystemExit

BACKUP_DIR.mkdir(parents=True, exist_ok=True)
stamp = time.strftime("%H%M%S")
removed_total = 0
for f in sorted(WEBCAM_DIR.glob("session_*.csv")):
    df = pd.read_csv(f)
    mask = df["source"].apply(lambda s: any(str(s).endswith(c) for c in clips))
    if not mask.any():
        continue
    shutil.copy(f, BACKUP_DIR / f"{f.stem}_{stamp}.bak")
    labels = sorted(df.loc[mask, "label"].unique())
    df[~mask].to_csv(f, index=False)
    print(f"{f.name}: removed {int(mask.sum())} rows (letters {', '.join(labels)})")
    removed_total += int(mask.sum())

if removed_total == 0:
    print("No matching clips found. Use names like 20261212-185947_029 (as printed by check_custom_data).")
