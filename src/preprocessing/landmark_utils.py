import numpy as np


def landmarks_to_array(hand_landmarks):
    """Convert MediaPipe hand landmarks into a NumPy array of shape (21, 3)."""
    return np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )


def normalize_landmarks(points):
    """
    Make landmarks independent of hand position and hand size.
    Input: array of shape (21, 3).
    Output: flat array of 63 numbers.
    """
    points = points - points[0]  # move the wrist (point 0) to the origin
    scale = np.max(np.linalg.norm(points[:, :2], axis=1))  # biggest distance from the wrist
    if scale < 1e-6:
        scale = 1.0
    points = points / scale
    return points.flatten()