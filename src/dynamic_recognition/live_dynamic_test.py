"""
Live test of the GRU model. Press-to-record, same steps as recording the training clips.

Run from the SignBridge folder:
    python -m src.dynamic_recognition.live_dynamic_test

Keys:
    N / P      choose the gesture you are going to sign (the "expected" one)
    SPACE      start a test (2 second countdown, then 1.5 seconds of recording)
    R          reset the score
    ESC        quit
"""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch import nn

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

MODEL_PATH = Path("models/gru_dynamic.pt")
CLIP_SECONDS = 1.5
COUNTDOWN_SECONDS = 2
WINDOW = "SignBridge - Live GRU test"


class GRUClassifier(nn.Module):  # must be the same as in train_gru.py
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=0.3)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.drop(out[:, -1, :]))


def frame_features(result):
    """Must stay the same as in collect_dynamic_data.py: 2 hand slots x (63 shape + 2 wrist position)."""
    slots = [np.zeros(65, dtype=np.float32), np.zeros(65, dtype=np.float32)]
    if result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            side = handedness.classification[0].label
            slot = 0 if side == "Left" else 1
            points = landmarks_to_array(hand_landmarks)
            shape = normalize_landmarks(points)
            slots[slot] = np.concatenate([shape, points[0, :2]]).astype(np.float32)
    return np.concatenate(slots)


def draw_text(img, text, y, color=(255, 255, 255), scale=0.7, thick=2, x=20):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()

checkpoint = torch.load(MODEL_PATH, map_location="cpu")
classes = checkpoint["classes"]
seq_len = checkpoint["seq_len"]
model = GRUClassifier(
    checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], len(classes)
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
print("Model classes:", classes)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5
)
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open the camera. Close other apps that use it, or try --camera 1")
    raise SystemExit

expected_index = 0
state = "idle"  # idle | countdown | recording
state_start = 0.0
frames, hand_frames = [], 0
message, top_line, message_color = "", "", (255, 255, 255)
stats = {name: [0, 0] for name in classes}  # name -> [correct, total]

while True:
    success, frame = cap.read()
    if not success:
        print("Could not read a frame from the camera.")
        break

    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # real (not mirrored) frame
    hand_found = bool(result.multi_hand_landmarks)
    if hand_found:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    expected = classes[expected_index]
    now = time.time()
    if state == "countdown" and now - state_start >= COUNTDOWN_SECONDS:
        state, state_start, frames, hand_frames = "recording", now, [], 0
    elif state == "recording":
        frames.append(frame_features(result))
        hand_frames += int(hand_found)
        if now - state_start >= CLIP_SECONDS:
            state = "idle"
            if len(frames) < 10:
                message, top_line, message_color = "Camera too slow, try again", "", (0, 0, 255)
            elif expected != "Idle" and hand_frames < 0.6 * len(frames):
                message, top_line, message_color = "Hand not seen well, try again", "", (0, 0, 255)
            else:
                chosen = np.linspace(0, len(frames) - 1, seq_len).round().astype(int)
                clip = np.stack([frames[i] for i in chosen]).astype(np.float32)
                with torch.no_grad():
                    probs = torch.softmax(model(torch.from_numpy(clip[None])), dim=1)[0].numpy()
                order = np.argsort(probs)[::-1]
                predicted = classes[order[0]]
                right = predicted == expected
                stats[expected][0] += int(right)
                stats[expected][1] += 1
                message = f"Predicted: {predicted} ({probs[order[0]] * 100:.0f}%)  Expected: {expected}  "
                message += "OK" if right else "WRONG"
                message_color = (0, 255, 0) if right else (0, 0, 255)
                top_line = "Top 3: " + ", ".join(f"{classes[i]} {probs[i] * 100:.0f}%" for i in order[:3])

    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]
    if state == "idle":
        draw_text(view, "Press SPACE to test", 35, (0, 220, 0), 0.9)
    elif state == "countdown":
        draw_text(view, f"Get ready ... {max(COUNTDOWN_SECONDS - (now - state_start), 0):.0f}", 35, (0, 200, 255), 1.0)
    else:
        draw_text(view, "RECORDING - do the sign now", 35, (0, 0, 255), 0.9)
    draw_text(view, f"You will sign: {expected.replace('_', ' ')}  (N/P to change)", 75, (255, 255, 255), 0.7)
    if message:
        draw_text(view, message, 110, message_color, 0.7)
    if top_line:
        draw_text(view, top_line, 140, (255, 255, 255), 0.55, 1)
    if not hand_found:
        draw_text(view, "No hand detected", 170, (0, 0, 255), 0.6, 1)
    total_correct = sum(v[0] for v in stats.values())
    total_tests = sum(v[1] for v in stats.values())
    draw_text(view, f"Score: {total_correct}/{total_tests}", h - 40, (0, 255, 255), 0.7)
    draw_text(view, "SPACE test | N/P gesture | R reset | ESC quit", h - 15, scale=0.5, thick=1)
    cv2.imshow(WINDOW, view)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if key == 32:
        if state == "idle":
            state, state_start, message, top_line = "countdown", time.time(), "", ""
        else:
            state, message = "idle", "Cancelled"
    elif state == "idle":
        if key in (ord("n"), ord("N")):
            expected_index = (expected_index + 1) % len(classes)
        elif key in (ord("p"), ord("P")):
            expected_index = (expected_index - 1) % len(classes)
        elif key in (ord("r"), ord("R")):
            stats = {name: [0, 0] for name in classes}
            message = top_line = ""

cap.release()
hands.close()
cv2.destroyAllWindows()
print()
print("Live test score per gesture (correct/total):")
for name, (right, total) in stats.items():
    print(f"  {name}: {right}/{total}")