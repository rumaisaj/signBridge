"""
Webcam collector for custom static-letter data.

Run from the SignBridge folder:
    python -m src.preprocessing.collect_static_data --person maryam

Keys:
    A-Y        choose the letter (J and Z are not used here)
    1-4        choose the variant (v1..v4) of that letter
    SPACE      start / stop recording a clip
    BACKSPACE  delete the last clip
    ESC        quit

Every clip is saved to datasets/custom_static/webcam/session_<person>_<time>.csv
"""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"  # J and Z are moving signs (GRU)
SPECIAL_KEYS = {"0": "Backspace"}      # extra sign that is not a letter: key 0 picks it
OUT_DIR = Path("datasets/custom_static/webcam")
COLUMNS = ["label", "person", "variant", "source"] + [f"f{i}" for i in range(63)]
REC_EVERY = 2            # keep every 2nd frame (neighbouring frames are almost identical)
MAX_CLIP_SAMPLES = 150   # a clip stops by itself after this many samples
WINDOW = "SignBridge - Collect static data"

parser = argparse.ArgumentParser()
parser.add_argument("--person", required=True, help="your name, no spaces, e.g. maryam")
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()
person = args.person.strip().lower().replace(" ", "-").replace("_", "-")

OUT_DIR.mkdir(parents=True, exist_ok=True)
stamp = time.strftime("%Y%m%d-%H%M%S")
session_file = OUT_DIR / f"session_{person}_{stamp}.csv"

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
if not cap.isOpened():
    print("Could not open the camera. Try --camera 1")
    raise SystemExit

cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 825)

clips = []       # finished clips, each clip is a list of rows
current = []     # rows of the clip that is being recorded
recording = False
frame_no = 0
letter = "A"
variant = "v1"


def save_session():
    rows = [row for clip in clips for row in clip]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(session_file, index=False)


def draw_text(frame, text, y, color=(255, 255, 255), scale=0.7, thick=2):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


print("Person:", person)
print("Keys: A-Y letter | 1-4 variant | SPACE start/stop | BACKSPACE delete last clip | ESC quit")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read a frame from the camera.")
        break

    # same mirrored view as live_static_test.py, so the data matches live use
    frame = cv2.flip(frame, 1)
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    hand_found = bool(result.multi_hand_landmarks)

    if hand_found:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        if recording:
            frame_no += 1
            if frame_no % REC_EVERY == 0:
                features = normalize_landmarks(landmarks_to_array(hand))
                source = f"webcam_{person}_{stamp}_{len(clips) + 1:03d}"
                current.append([letter, person, variant, source] + features.tolist())

    total = sum(len(c) for c in clips)
    letter_total = sum(len(c) for c in clips if c[0][0] == letter)

    if recording:
        draw_text(frame, f"REC  {len(current)}/{MAX_CLIP_SAMPLES}", 40, (0, 0, 255), 0.9)
    else:
        draw_text(frame, "Not recording (SPACE to start)", 40, (0, 200, 0), 0.8)
    draw_text(frame, f"Letter: {letter}   Variant: {variant}   Person: {person}", 80)
    draw_text(frame, f"Samples for {letter}: {letter_total}   All letters: {total}", 115)
    if not hand_found:
        draw_text(frame, "No hand detected", 150, (0, 0, 255))
    h = frame.shape[0]
    draw_text(frame, "A-Y letter | 0 Backspace sign | 1-4 variant | SPACE start/stop", h - 45, scale=0.55, thick=1)
    draw_text(frame, "BACKSPACE delete last clip | ESC quit", h - 20, scale=0.55, thick=1)
    cv2.imshow(WINDOW, frame)

    key = cv2.waitKey(1) & 0xFF
    toggle = key == 32 or (recording and len(current) >= MAX_CLIP_SAMPLES)

    if toggle:
        if recording:
            if current:
                clips.append(current)
                save_session()
            current = []
            recording = False
        else:
            current = []
            frame_no = 0
            recording = True
    elif key == 27:
        if recording and current:
            clips.append(current)
        break
    elif key == 8 and not recording and clips:
        clips.pop()
        save_session()
    elif not recording and ord("1") <= key <= ord("4"):
        variant = f"v{key - ord('0')}"
    elif not recording and chr(key) in SPECIAL_KEYS:
        letter = SPECIAL_KEYS[chr(key)]
    elif not recording and chr(key).upper() in LETTERS:
        letter = chr(key).upper()

save_session()
cap.release()
hands.close()
cv2.destroyAllWindows()

counts = {}
for clip in clips:
    counts[clip[0][0]] = counts.get(clip[0][0], 0) + len(clip)
print()
print("Saved:", session_file)
for k in sorted(counts):
    print(f"  {k}: {counts[k]} samples")

