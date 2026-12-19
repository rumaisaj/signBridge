"""
Quick test of the neon skeleton view (no GUI needed).

Run from the SignBridge folder:
    python -m src.webcam.skeleton_demo

Keys:
    T       switch  Camera view  <->  Skeleton view
    Q / ESC quit

Camera view uses the light Hands-only tracker, Skeleton view uses Holistic
(hands + body + face). The FPS on screen shows how much heavier Holistic is.
Options:  --camera 1   --complexity 0   (0 = fastest, 1 = default, 2 = best)
"""
import argparse
import time

import cv2
import mediapipe as mp

from src.webcam.skeleton_view import HolisticTracker, feature_vector, render_neon

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
args = parser.parse_args()

WINDOW = "SignBridge - skeleton demo"
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open the camera. Try --camera 1")
    raise SystemExit

hands = mp.solutions.hands.Hands(
    static_image_mode=False, max_num_hands=1,
    min_detection_confidence=0.6, min_tracking_confidence=0.5,
)
holistic = None          # created the first time you press T (takes a second)
skeleton_mode = False
fps = 0.0
last = time.time()
print("T = switch view | Q/ESC = quit")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read a frame from the camera.")
        break
    frame = cv2.flip(frame, 1)          # same mirrored view as the app
    h, w = frame.shape[:2]

    if skeleton_mode:
        tracked = holistic.process(frame)
        view = render_neon(tracked, w, h)
        vec = feature_vector(tracked)   # shape (156,), this is what the GRU will get
        label = f"SKELETON  features={vec.shape[0]}"
    else:
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        view = frame
        if result.multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                view, result.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS)
        label = "CAMERA"

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-3))
    last = now
    cv2.putText(view, f"{label}   {fps:.0f} FPS", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow(WINDOW, view)

    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        break
    if key == ord("t"):
        if holistic is None:
            print("Loading Holistic ...")
            holistic = HolisticTracker(args.complexity)
        skeleton_mode = not skeleton_mode

cap.release()
hands.close()
if holistic:
    holistic.close()
cv2.destroyAllWindows()
