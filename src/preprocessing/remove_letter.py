"""
Remove all samples of one letter from the custom static recording files.

Run from the SignBridge folder:
    python -m src.preprocessing.remove_letter Q --person rumaisa

A backup copy (.bak) of each file is made first.
Close the recording window before running this.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

WEBCAM_DIR = Path("datasets/custom_static/webcam")

parser = argparse.ArgumentParser()
parser.add_argument("letter", help="the letter to remove, for example Q")
parser.add_argument("--person", required=True, help="your name, for example rumaisa")
args = parser.parse_args()

letter = args.letter.strip().upper()
person = args.person.strip().lower()

files = sorted(WEBCAM_DIR.glob(f"session_{person}_*.csv"))
if not files:
    print("No session files found for", person)

for file in files:
    data = pd.read_csv(file)
    before = int((data["label"] == letter).sum())
    if before == 0:
        print(f"{file.name}: no {letter} samples, nothing changed")
        continue
    shutil.copy(file, str(file) + ".bak")
    data[data["label"] != letter].to_csv(file, index=False)
    print(f"{file.name}: removed {before} samples of {letter}")