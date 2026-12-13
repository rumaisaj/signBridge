import random
import string
import time
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

DATASET_DIR = Path("datasets/raw/asl_alphabet_train/asl_alphabet_train")
OUTPUT_CSV = Path("datasets/processed/static_landmarks.csv")
MAX_PER_CLASS = 1000  # images used per letter

# J and Z are moving signs, so they are handled later by the GRU model
LETTERS = [c for c in string.ascii_uppercase if c not in "JZ"]

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

hands = mp.solutions.hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5,
)

rng = random.Random(42)
rows = []
start_time = time.time()

for letter in LETTERS:
    image_files = sorted((DATASET_DIR / letter).glob("*.jpg"))
    selected = rng.sample(image_files, min(MAX_PER_CLASS, len(image_files)))

    found = 0
    for image_path in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_image)

        if result.multi_hand_landmarks:
            points = landmarks_to_array(result.multi_hand_landmarks[0])
            features = normalize_landmarks(points)
            rows.append([letter] + features.tolist())
            found += 1

    minutes = (time.time() - start_time) / 60
    print(f"Letter {letter}: hand found in {found}/{len(selected)} images  ({minutes:.1f} min elapsed)")

hands.close()

columns = ["label"] + [f"f{i}" for i in range(63)]
data = pd.DataFrame(rows, columns=columns)
data.to_csv(OUTPUT_CSV, index=False)

print()
print("Saved:", OUTPUT_CSV)
print("Total rows:", len(data))
print("Total columns:", len(data.columns))