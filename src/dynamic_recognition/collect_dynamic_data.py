"""
Record dynamic gesture clips for SignBridge (moving letters, words, Idle).

Run from the SignBridge folder:
    python -m src.dynamic_recognition.collect_dynamic_data --person rumaisa

Every person has his / her own list of words (TEAM_WORDS below). The number keys 1-9 and 0
are the 10 words of that list, and I is Idle. Every other gesture folder is reached with N / P.

Record the words of another team member (so every word has two different signers):
    python -m src.dynamic_recognition.collect_dynamic_data --person rumaisa --words maryam

Add a new word:
    python -m src.dynamic_recognition.collect_dynamic_data --person rumaisa --add "Water"

See which key is which word (no camera):
    python -m src.dynamic_recognition.collect_dynamic_data --person rumaisa --show-keys

Keys:
    1-9, 0, I   the 10 words of the list + Idle
    N / P       next / previous gesture
    SPACE       start a clip (2 second countdown, then 1.5 seconds of recording)
                press SPACE again to cancel
    BACKSPACE   delete the last clip you saved in this run
    ESC         quit

Every clip is saved as a (30, 130) array in datasets/custom_dynamic/<Gesture>/<person>_<time>.npy
One frame = 2 hand slots x (63 normalized landmarks + 2 wrist position numbers).
The slots follow the Left/Right label that MediaPipe gives for the frame, so the app
must process its frames in the same way (not mirrored).

Special gestures (the app does the job, folder names must stay exactly like this):
    Space  -> adds a space to the sentence
    Clear  -> removes only the latest word of the sentence (like a backspace for a whole word)
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

OUT_DIR = Path("datasets/custom_dynamic")
SEQ_LEN = 30            # frames in one clip
CLIP_SECONDS = 1.5      # recording time of one clip
COUNTDOWN_SECONDS = 2   # get-ready time before each clip
LIST_ROWS = 15          # how many gestures are shown in the list on the screen
WINDOW = "SignBridge - Record dynamic gestures"

# Word split of the team: each person records his / her own words (+ Idle). Folder names, no spaces.
TEAM_WORDS = {
        "rumaisa": ["Please", "Yes", "No", "Okay", "Help", "I_Am_Fine", "Space", "Clear", "Welcome", "Sorry"],
    "maryam": ["Hello", "Thank_You", "Name", "How_Are_You", "Whats_Your_Name", "Wait", "Stop", "Repeat", "I_Dont_Know", "Why"],
    "maheer": ["Money", "Love", "You", "Stop", "Sick", "Pain", "Sad", "Happy", "Excited", "Miss"],
}
FALLBACK_GESTURES = ["J", "Z", "Hello", "Thank_You", "Yes", "No", "Please", "Help", "Idle"]
WORD_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]


def clean_name(text):
    """'good morning' -> 'Good_Morning' (safe folder name)."""
    words = [w for w in re.split(r"[^A-Za-z0-9]+", text.strip()) if w]
    return "_".join(w.capitalize() for w in words)


parser = argparse.ArgumentParser()
parser.add_argument("--person", required=True, help="your name, no spaces, e.g. rumaisa")
parser.add_argument("--words", default=None, help="show the word list of this team member on the number keys (default: your own list)")
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--add", nargs="*", default=[], help='new words, e.g. --add "Good Morning" Water')
parser.add_argument("--two", nargs="*", default=[], help='two-hand gestures, e.g. --two Help Done (clips need BOTH hands). Key T also toggles it')
parser.add_argument("--show-keys", action="store_true", help="print which key is which gesture and exit (no camera)")
args = parser.parse_args()
two_hand = {clean_name(w) for w in args.two}
person = args.person.strip().lower().replace(" ", "-").replace("_", "-")
owner = (args.words or person).strip().lower()
if args.words and owner not in TEAM_WORDS:
    print(f"Unknown team member '{owner}'. Choose one of: {', '.join(TEAM_WORDS)}")
    raise SystemExit

# Which gestures are on the keys: the 10 words of the list (keys 1-9, 0) and Idle (key I)
if owner in TEAM_WORDS:
    key_words = TEAM_WORDS[owner]
else:
    key_words = [g for g in FALLBACK_GESTURES if g != "Idle"]
key_words = key_words[: len(WORD_KEYS)]
key_gestures = key_words + ["Idle"]
key_labels = WORD_KEYS[: len(key_words)] + ["i"]

# The full gesture list: keys first, then words given with --add, then every folder that already exists
gestures = list(key_gestures)
for word in args.add:
    name = clean_name(word)
    if name and name not in gestures:
        gestures.append(name)
        print("Added new gesture:", name)
if OUT_DIR.exists():
    for folder in sorted(OUT_DIR.iterdir()):
        if folder.is_dir() and folder.name not in gestures:
            gestures.append(folder.name)
for name in gestures:
    (OUT_DIR / name).mkdir(parents=True, exist_ok=True)

KEY_TO_GESTURE = {}
for label, name in zip(key_labels, key_gestures):
    KEY_TO_GESTURE[ord(label.lower())] = name
    KEY_TO_GESTURE[ord(label.upper())] = name
KEY_LABEL_OF = dict(zip(key_gestures, key_labels))


def count_clips(name):
    """All clips in the folder (every person)."""
    return len(list((OUT_DIR / name).glob("*.npy")))


def count_mine(name):
    """Only the clips recorded by this person."""
    return len(list((OUT_DIR / name).glob(f"{person}_*.npy")))


print("Person:", person, "| number keys show the words of:", owner if owner in TEAM_WORDS else "the default list")
for label, name in zip(key_labels, key_gestures):
    print(f"  [{label}] {name}   (mine: {count_mine(name)}, all: {count_clips(name)})")
if args.show_keys:
    raise SystemExit


def frame_features(result):
    """One frame -> 130 numbers: 2 hand slots x (63 shape numbers + 2 wrist position numbers).
    The slot follows MediaPipe's Left/Right label. If both hands get the SAME label (this happens
    when the hands overlap) the less sure hand takes the free slot, so no hand is lost.
    Keep this function identical in src/webcam/dynamic_recognizer.py"""
    slots = [np.zeros(65, dtype=np.float32), np.zeros(65, dtype=np.float32)]
    if result.multi_hand_landmarks:
        found = []
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            label = handedness.classification[0]
            found.append((float(label.score), 0 if label.label == "Left" else 1, hand_landmarks))
        found.sort(key=lambda item: -item[0])
        used = set()
        for score, slot, hand_landmarks in found:
            if slot in used:
                slot = 1 - slot
            if slot in used:
                continue
            used.add(slot)
            points = landmarks_to_array(hand_landmarks)
            shape = normalize_landmarks(points)
            slots[slot] = np.concatenate([shape, points[0, :2]]).astype(np.float32)
    return np.concatenate(slots)


def draw_text(img, text, y, color=(255, 255, 255), scale=0.7, thick=2, x=20):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)  # MSMF is much faster than DSHOW
if not cap.isOpened():
    print("Could not open the camera. Close other apps that use it, or try --camera 1")
    raise SystemExit

total = {name: count_clips(name) for name in gestures}
mine = {name: count_mine(name) for name in gestures}


def refresh(name):
    total[name] = count_clips(name)
    mine[name] = count_mine(name)


index = 0
state = "idle"          # idle | countdown | recording
state_start = 0.0
frames = []
hand_frames = 0
both_frames = 0
message = ""
saved_paths = []        # clips saved in this run (for BACKSPACE)

print("Keys: 1-9, 0, I gesture | N/P next/previous | SPACE record | BACKSPACE delete last | ESC quit")

while True:
    success, frame = cap.read()
    if not success:
        print("Could not read a frame from the camera.")
        break

    gesture = gestures[index]

    # Process the real (not mirrored) frame, the same way the app does it
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    hand_found = bool(result.multi_hand_landmarks)
    hands_now = len(result.multi_hand_landmarks) if hand_found else 0
    if hand_found:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    now = time.time()
    if state == "countdown":
        if now - state_start >= COUNTDOWN_SECONDS:
            state = "recording"
            state_start = now
            frames = []
            hand_frames = 0
            both_frames = 0
    elif state == "recording":
        frames.append(frame_features(result))
        hand_frames += int(hand_found)
        both_frames += int(hands_now >= 2)
        if now - state_start >= CLIP_SECONDS:
            if len(frames) < 10:
                message = "Clip discarded: the camera was too slow"
            elif gesture != "Idle" and hand_frames < 0.6 * len(frames):
                message = f"Clip discarded: hand seen in only {hand_frames}/{len(frames)} frames"
            elif gesture in two_hand and both_frames < 0.6 * len(frames):
                message = f"Clip discarded: BOTH hands seen in only {both_frames}/{len(frames)} frames"
            else:
                chosen = np.linspace(0, len(frames) - 1, SEQ_LEN).round().astype(int)
                clip = np.stack([frames[i] for i in chosen])
                path = OUT_DIR / gesture / f"{person}_{int(time.time() * 1000)}.npy"
                np.save(path, clip)
                saved_paths.append((gesture, path))
                refresh(gesture)
                message = f"Saved clip {mine[gesture]} of yours for {gesture}"
            state = "idle"

    # ---- drawing (mirrored view, so it feels like a mirror) ----
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]

    if state == "idle":
        draw_text(view, "Press SPACE to record", 35, (0, 220, 0), 0.9)
    elif state == "countdown":
        remaining = COUNTDOWN_SECONDS - (now - state_start)
        draw_text(view, f"Get ready ... {max(remaining, 0):.0f}", 35, (0, 200, 255), 1.0)
    else:
        draw_text(view, "RECORDING - do the sign now", 35, (0, 0, 255), 0.9)
        fraction = min((now - state_start) / CLIP_SECONDS, 1.0)
        cv2.rectangle(view, (20, 50), (20 + int(300 * fraction), 65), (0, 0, 255), -1)
        cv2.rectangle(view, (20, 50), (320, 65), (255, 255, 255), 1)

    draw_text(view, f"Gesture: {gesture.replace('_', ' ')}   mine {mine[gesture]}  all {total[gesture]}", 100,
              (255, 255, 255), 0.8)
    if message:
        draw_text(view, message, 130, (0, 255, 255), 0.6, 1)
    if not hand_found:
        draw_text(view, "No hand detected", 160, (0, 0, 255), 0.6, 1)
    if gesture in two_hand:
        draw_text(view, f"TWO-HAND sign: hands seen {hands_now}/2", 190,
                  (0, 255, 0) if hands_now >= 2 else (0, 0, 255), 0.6, 1)

    first = max(0, min(index - LIST_ROWS // 2, len(gestures) - LIST_ROWS))
    for row, name in enumerate(gestures[first:first + LIST_ROWS]):
        color = (0, 255, 0) if name == gesture else (200, 200, 200)
        key_label = KEY_LABEL_OF.get(name, "-")
        draw_text(view, f"[{key_label}] {name.replace('_', ' ')}: {total[name]}", 195 + row * 22,
                  color, 0.5, 1, x=w - 260)

    draw_text(view, "1-9,0,I or N/P gesture | SPACE record/cancel", h - 40, scale=0.5, thick=1)
    draw_text(view, "BACKSPACE delete last | T two-hand sign on/off | ESC quit", h - 15, scale=0.5, thick=1)
    cv2.imshow(WINDOW, view)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key == 32:
        if state == "idle":
            state = "countdown"
            state_start = time.time()
            message = ""
        else:
            state = "idle"
            message = "Cancelled"
    elif state == "idle":
        if key in KEY_TO_GESTURE:
            index = gestures.index(KEY_TO_GESTURE[key])
            message = ""
        elif key in (ord("n"), ord("N")):
            index = (index + 1) % len(gestures)
            message = ""
        elif key in (ord("p"), ord("P")):
            index = (index - 1) % len(gestures)
            message = ""
        elif key in (ord("t"), ord("T")):
            if gesture in two_hand:
                two_hand.discard(gesture)
                message = f"{gesture}: two-hand check OFF"
            else:
                two_hand.add(gesture)
                message = f"{gesture}: two-hand check ON (both hands must be seen)"
        elif key == 8 and saved_paths:
            last_gesture, last_path = saved_paths.pop()
            last_path.unlink(missing_ok=True)
            refresh(last_gesture)
            message = f"Deleted the last clip of {last_gesture}"

cap.release()
hands.close()
cv2.destroyAllWindows()

print()
print(f"Clips saved so far (mine / all) for {person}:")
for name in gestures:
    if mine[name] or total[name]:
        print(f"  {name}: {mine[name]} / {total[name]}")