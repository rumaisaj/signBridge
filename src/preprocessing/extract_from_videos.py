"""
Turn phone videos into landmark rows for the static-letter model.

Put videos in datasets/custom_static/videos/ and name them:
    LETTER_variant_person_number.mp4      e.g.  M_v1_maryam_01.mp4

Run from the SignBridge folder:
    python -m src.preprocessing.extract_from_videos

Options:
    --step 3                use every 3rd frame (default 3)
    --mirror auto|yes|no    mirror the hand (x flip) so it matches the mirrored
                            webcam view used in live_static_test.py.
                            auto = pick the orientation your current model
                            recognises better.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

VIDEO_DIR = Path("datasets/custom_static/videos")
OUT_CSV = Path("datasets/custom_static/video_landmarks.csv")
MODEL_PATH = "models/static_best_model.joblib"
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"  # J and Z are not used here
FEATURE_NAMES = [f"f{i}" for i in range(63)]
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".3gp"}

parser = argparse.ArgumentParser()
parser.add_argument("--step", type=int, default=3, help="use every Nth frame")
parser.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto")
args = parser.parse_args()

model = joblib.load(MODEL_PATH)["model"]

videos = sorted(p for p in VIDEO_DIR.rglob("*") if p.suffix.lower() in EXTENSIONS)
if not videos:
    print(f"No videos found in {VIDEO_DIR}")
    raise SystemExit

labels, persons, variants, sources, features = [], [], [], [], []

for video in videos:
    parts = video.stem.split("_")
    if len(parts) < 3 or len(parts[0]) != 1 or parts[0].upper() not in LETTERS:
        print(f"SKIP {video.name}: name should look like M_v1_maryam_01.mp4 (letter A-Y, not J/Z)")
        continue
    label, variant, person = parts[0].upper(), parts[1].lower(), parts[2].lower()

    # a fresh tracker per video, so nothing carries over from the previous video
    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video))
    index = checked = used = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        index += 1
        if index % args.step != 0:
            continue
        checked += 1
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if result.multi_hand_landmarks:
            feats = normalize_landmarks(landmarks_to_array(result.multi_hand_landmarks[0]))
            labels.append(label)
            persons.append(person)
            variants.append(variant)
            sources.append(video.name)
            features.append(feats)
            used += 1
    cap.release()
    hands.close()
    print(f"{video.name}: hand found in {used}/{checked} frames")

if not features:
    print("No hand landmarks were found in any video.")
    raise SystemExit

X = np.array(features)
y = np.array(labels)

# mirrored copy = what the same hand looks like in a flipped (selfie) frame
X_mirror = X.reshape(-1, 21, 3).copy()
X_mirror[:, :, 0] *= -1
X_mirror = X_mirror.reshape(-1, 63)

acc_asis = float((model.predict(pd.DataFrame(X, columns=FEATURE_NAMES)) == y).mean())
acc_mirror = float((model.predict(pd.DataFrame(X_mirror, columns=FEATURE_NAMES)) == y).mean())
print()
print(f"Current model accuracy on these videos, as recorded : {acc_asis * 100:.0f}%")
print(f"Current model accuracy on these videos, mirrored    : {acc_mirror * 100:.0f}%")

if args.mirror == "yes":
    use_mirror = True
elif args.mirror == "no":
    use_mirror = False
else:
    use_mirror = acc_mirror > acc_asis
    if abs(acc_mirror - acc_asis) < 0.10:
        print("WARNING: the two numbers are close, so auto cannot be sure.")
        print("         Run again with --mirror yes or --mirror no after a quick live check.")
print("Using mirrored landmarks:", "YES" if use_mirror else "NO")

final_X = X_mirror if use_mirror else X

df = pd.DataFrame(final_X, columns=FEATURE_NAMES)
df.insert(0, "source", sources)
df.insert(0, "variant", variants)
df.insert(0, "person", persons)
df.insert(0, "label", labels)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False)

pred = model.predict(pd.DataFrame(final_X, columns=FEATURE_NAMES))
check = pd.DataFrame({"label": y, "source": sources, "correct": pred == y})
summary = check.groupby("label").agg(
    videos=("source", "nunique"),
    frames=("label", "size"),
    model_accuracy=("correct", "mean"),
)
summary["model_accuracy"] = (summary["model_accuracy"] * 100).round(0).astype(int).astype(str) + "%"

print()
print(summary.to_string())
print()
print("Saved:", OUT_CSV, f"({len(df)} rows)")
print("Low model_accuracy for a letter = the current model has not seen that way of signing it.")
