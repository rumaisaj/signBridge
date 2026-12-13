import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

MODEL_PATH = "models/static_best_model.joblib"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.70
FEATURE_NAMES = [f"f{i}" for i in range(63)]

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
print("Loaded model:", bundle["name"])
print("Press 'f' to flip the camera view, 'q' to quit.")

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
cv2.namedWindow("SignBridge - Static Test", cv2.WINDOW_NORMAL)
cv2.resizeWindow("SignBridge - Static Test", 1100, 825)

while True:
    success, frame = cap.read()
    if not success:
        print("Could not read a frame from the camera.")
        break

    if flip_view:
        frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        features = normalize_landmarks(landmarks_to_array(hand)).reshape(1, -1)
        features = pd.DataFrame(features, columns=FEATURE_NAMES)

        probabilities = model.predict_proba(features)[0]
        best_index = int(np.argmax(probabilities))
        letter = model.classes_[best_index]
        confidence = probabilities[best_index]

        if confidence >= CONFIDENCE_THRESHOLD:
            color = (0, 200, 0)  # green: confident
        else:
            color = (0, 165, 255)  # orange: not sure

        cv2.putText(
            frame,
            f"Letter: {letter}  ({confidence * 100:.0f}%)",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3,
        )
    else:
        cv2.putText(
            frame, "No hand detected", (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
        )

    cv2.putText(
        frame, "f = flip view | q = quit", (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
    )
    cv2.imshow("SignBridge - Static Test", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("f"):
        flip_view = not flip_view

cap.release()
hands.close()
cv2.destroyAllWindows()