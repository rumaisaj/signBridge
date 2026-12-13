"""
Live sentence builder test (letters only).

Run from the SignBridge folder:
    python -m src.webcam.live_sentence_test

Keys:
    SPACE      add a space
    BACKSPACE  delete last character
    c          clear everything
    ENTER      done (finish the sentence and SPEAK it)
    r          repeat (speak the last finished sentence again)
    f          flip camera view
    q / ESC    quit

Hold a letter steady for about 1 second to type it (the bar fills up).
To type the same letter twice (LL), take your hand away for a moment in between.
"""
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks
from src.speech.speaker import Speaker
from src.text_processing.sentence_builder import SentenceBuilder

MODEL_PATH = "models/static_best_model_mirror.joblib"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.70
FEATURE_NAMES = [f"f{i}" for i in range(63)]
WINDOW = "SignBridge - Sentence Builder"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
print("Loaded model:", bundle["name"])
print("SPACE space | BACKSPACE delete | c clear | ENTER done+speak | r repeat | f flip | q quit")

builder = SentenceBuilder(hold_seconds=1.0, min_confidence=CONFIDENCE_THRESHOLD)
speaker = Speaker(rate=160)  # voice_hint="Zira" for a female voice on Windows

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Could not open the camera. Try changing CAMERA_INDEX to 1.")
    raise SystemExit

flip_view = True
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1100, 825)

last_done = ""
last_done_time = 0.0


def put(frame, text, pos, scale=0.9, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


while True:
    success, frame = cap.read()
    if not success:
        print("Could not read a frame from the camera.")
        break
    if flip_view:
        frame = cv2.flip(frame, 1)

    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    letter, confidence = None, 0.0

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        features = normalize_landmarks(landmarks_to_array(hand)).reshape(1, -1)
        features = pd.DataFrame(features, columns=FEATURE_NAMES)
        probabilities = model.predict_proba(features)[0]
        best = int(np.argmax(probabilities))
        letter, confidence = str(model.classes_[best]), float(probabilities[best])

        color = (0, 200, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 165, 255)
        put(frame, f"Letter: {letter} ({confidence * 100:.0f}%)", (20, 50), 1.1, color, 3)
    else:
        put(frame, "No hand detected", (20, 50), 1.0, (0, 0, 255))

    builder.update(letter, confidence)

    h, w = frame.shape[:2]

    # hold progress bar
    bar_x, bar_y, bar_w, bar_h = 20, 70, 300, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
    fill = int(bar_w * builder.progress())
    if fill > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 0), -1)

    # sentence box at the bottom
    cv2.rectangle(frame, (0, h - 110), (w, h), (30, 30, 30), -1)
    shown = builder.text[-40:]  # last 40 characters fit on screen
    put(frame, shown + "_", (20, h - 60), 1.3, (255, 255, 255), 3)
    if time.time() - last_done_time < 3 and last_done:
        put(frame, f"DONE: {last_done}", (20, h - 20), 0.8, (0, 255, 255), 2)
    else:
        put(frame, "SPACE | BACKSPACE | c clear | ENTER speak | r repeat | f flip | q quit",
            (20, h - 20), 0.55, (180, 180, 180), 1)

    cv2.imshow(WINDOW, frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    elif key == 32:
        builder.add_space()
    elif key == 8:
        builder.delete()
    elif key == ord("c"):
        builder.clear()
    elif key == 13:
        sentence = builder.done()
        if sentence:
            print("DONE:", sentence)
            speaker.speak(sentence.lower())  # lower case is read more naturally
            last_done, last_done_time = sentence, time.time()
    elif key == ord("r") and last_done:
        speaker.speak(last_done.lower())
        last_done_time = time.time()
    elif key == ord("f"):
        flip_view = not flip_view

cap.release()
hands.close()
cv2.destroyAllWindows()
speaker.close()  # lets the last sentence finish
print("Sentences:", builder.history)
