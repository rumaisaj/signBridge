"""
Check the custom data you recorded with collect_static_data.py.

Run from the SignBridge folder:
    python -m src.preprocessing.check_custom_data

For every clip it shows: letter, number of samples, what the current model thinks
the letter is (most common guess) and how often the model agrees.

How to read it:
- agree 80%+          : clip looks normal.
- agree under 50%     : either that sign was shaped wrongly, or it is a way of signing
                        the model has not seen (which is exactly what the new data is for).
                        Compare the clip's letter with the ASL chart. If your sign is
                        right, KEEP the clip. If it was wrong, re-record that letter.
"""
from pathlib import Path

import joblib
import pandas as pd

WEBCAM_DIR = Path("datasets/custom_static/webcam")
MODEL_PATH = "models/static_best_model_mirror.joblib"
FEATURES = [f"f{i}" for i in range(63)]

files = sorted(WEBCAM_DIR.glob("session_*.csv"))
if not files:
    print(f"No session files found in {WEBCAM_DIR}")
    raise SystemExit

model = joblib.load(MODEL_PATH)["model"]

print("Session files:")
parts = []
for f in files:
    df = pd.read_csv(f)
    print(f"  {f.name}: {len(df)} rows")
    if len(df):
        parts.append(df)
if not parts:
    raise SystemExit
data = pd.concat(parts, ignore_index=True)
data["pred"] = model.predict(data[FEATURES])

rows = []
for source, g in data.groupby("source", sort=True):
    letter = g["label"].iloc[0]
    top = g["pred"].value_counts()
    rows.append(
        {
            "clip": source.split("_")[-2] + "_" + source.split("_")[-1],
            "letter": letter,
            "samples": len(g),
            "model_says": top.index[0],
            "agree": f"{(g['pred'] == letter).mean() * 100:.0f}%",
            "flag": "CHECK" if (g["pred"] == letter).mean() < 0.5 else "",
        }
    )
table = pd.DataFrame(rows).sort_values(["letter", "clip"])
print()
print(table.to_string(index=False))
print()
print("Total samples per letter:")
print(data["label"].value_counts().sort_index().to_string())
bad = table[table["flag"] == "CHECK"]
if len(bad):
    print()
    print("CHECK clips (letters):", ", ".join(sorted(set(bad["letter"]))))
