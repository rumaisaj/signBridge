"""
Hand landmarks -> letter prediction in one small class (no GUI, no sentence logic).

Where to put it: src/webcam/recognizer.py

Two ways to use it:

    rec = StaticRecognizer("models/static_best_model_mirror.joblib")

    # 1) old way: the class runs MediaPipe itself (used by the live test scripts)
    letter, confidence = rec.process(frame)      # frame = BGR image from OpenCV

    # 2) fast way (used by the app): MediaPipe runs ONCE per frame outside, the result is shared
    letter, confidence = rec.classify(result, mirror=True, draw_on=frame)

    rec.close()

letter is None when no hand is found.
"""
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

FEATURE_NAMES = [f"f{i}" for i in range(63)]


class StaticRecognizer:
    def __init__(self, model_path):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.model_name = bundle.get("name", "model")

        self._mp_hands = mp.solutions.hands
        self._draw = mp.solutions.drawing_utils
        self.hands = None  # created only if process() is used

    def _predict(self, points):
        features = normalize_landmarks(points).reshape(1, -1)
        features = pd.DataFrame(features, columns=FEATURE_NAMES)
        probabilities = self.model.predict_proba(features)[0]
        best = int(np.argmax(probabilities))
        return str(self.model.classes_[best]), float(probabilities[best])

    def process(self, frame_bgr):
        """Old way. Returns (letter, confidence). Landmarks are drawn on frame_bgr."""
        if self.hands is None:
            self.hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
        result = self.hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not result.multi_hand_landmarks:
            return None, 0.0

        hand = result.multi_hand_landmarks[0]
        self._draw.draw_landmarks(frame_bgr, hand, self._mp_hands.HAND_CONNECTIONS)
        return self._predict(landmarks_to_array(hand))

    def classify(self, result, mirror=False, draw_on=None):
        """
        Fast way. result = MediaPipe Hands result of the NOT mirrored frame (it may hold 2 hands).
        mirror=True gives the same landmarks as if the picture had been flipped before MediaPipe.
        draw_on = the NOT mirrored frame; the skeleton is drawn on it (flip the frame afterwards).
        Returns (letter, confidence).
        """
        if not result.multi_hand_landmarks:
            return None, 0.0

        index = 0
        if result.multi_handedness and len(result.multi_hand_landmarks) > 1:
            scores = [h.classification[0].score for h in result.multi_handedness]
            index = int(np.argmax(scores))  # two hands: use the one MediaPipe is surest about
        hand = result.multi_hand_landmarks[index]
        if draw_on is not None:
            self._draw.draw_landmarks(draw_on, hand, self._mp_hands.HAND_CONNECTIONS)

        points = landmarks_to_array(hand)
        if mirror:
            points[:, 0] = 1.0 - points[:, 0]  # same as flipping the picture left-right
        return self._predict(points)

    def close(self):
        if self.hands is not None:
            self.hands.close()