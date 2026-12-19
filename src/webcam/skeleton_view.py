"""
Neon skeleton view for SignBridge: a simple glowing stick-man on a dark background.

  1. BodyTracker      - MediaPipe Pose only (light). The app uses this one.
  2. hands_from_result - the app's own Hands result -> arrays (so hands stay live and fast)
  3. render_neon      - draws head, neck, shoulders, arms, spine + every hand point
  4. HolisticTracker / feature_vector - only for later experiments (word GRU), not used by the app

Pass the frame the same way the app does (NOT mirrored); mirror the finished picture afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------- look (BGR colours)
BODY_COLOR = (215, 160, 130)    # head + body: calm blue-lavender (#82a0d7), so the hands stand out
HAND_COLOR = (191, 212, 45)     # hand lines: the app's teal (#2dd4bf)
HAND_DOT_COLOR = (156, 122, 255)  # the 21 hand points: the app's pink (#ff7a9c)
BACKGROUND = (26, 8, 5)         # same dark blue as the camera card (#05081a)

BODY_THICKNESS = 2
HAND_THICKNESS = 2
HAND_DOT = 3                    # size of the 21 hand points (fingertips get +1)
HEAD_WIDTH = 0.60               # head oval size, relative to the distance between the ears
HEAD_HEIGHT = 0.78              # bigger = taller head (0.6 = round, 0.9 = long oval)
GLOW_STRENGTH = 0.55            # 0 = no glow, 1 = strong glow

# ---------------------------------------------------------------- shapes
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGERTIPS = {4, 8, 12, 16, 20}

# face-mesh indices (only used by feature_vector and as a head fallback)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
             379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
             234, 127, 162, 21, 54, 103, 67, 109]
CHIN, FOREHEAD = 152, 10

# pose indices
P_NOSE, P_EAR_L, P_EAR_R = 0, 7, 8
P_SH_L, P_SH_R, P_EL_L, P_EL_R, P_WR_L, P_WR_R, P_HIP_L, P_HIP_R = 11, 12, 13, 14, 15, 16, 23, 24
ARM_LINES = [(P_SH_L, P_EL_L), (P_EL_L, P_WR_L), (P_SH_R, P_EL_R), (P_EL_R, P_WR_R)]
POSE_VIS_MIN = 0.5


# ---------------------------------------------------------------- tracking
@dataclass
class Tracked:
    """One frame of tracking. Any part can be None when it is not visible."""
    left: np.ndarray | None = None     # (21, 3) x, y, z  (x, y are 0..1)
    right: np.ndarray | None = None    # (21, 3)
    pose: np.ndarray | None = None     # (33, 4) x, y, z, visibility
    face: np.ndarray | None = None     # (468, 3)
    raw: object = None                 # the original MediaPipe result

    def first_hand_raw(self):
        if self.raw is None:
            return None
        return self.raw.right_hand_landmarks or self.raw.left_hand_landmarks


def _arr(landmarks, with_visibility=False):
    if landmarks is None:
        return None
    if with_visibility:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in landmarks.landmark], dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)


def hands_from_result(result) -> list:
    """MediaPipe *Hands* result (what the app already has) -> list of (21, 3) arrays, 0 to 2 hands."""
    if result is None or not result.multi_hand_landmarks:
        return []
    return [_arr(h) for h in result.multi_hand_landmarks]


class BodyTracker:
    """Pose only (head, shoulders, arms). Light, so it can run next to the hand tracker."""

    def __init__(self):
        import mediapipe as mp

        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray) -> Tracked:
        res = self._pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return Tracked(pose=_arr(res.pose_landmarks, with_visibility=True))

    def close(self):
        self._pose.close()


class HolisticTracker:
    """Hands + body + face in one go (heavy). Not used by the app."""

    def __init__(self, complexity: int = 1):
        import mediapipe as mp

        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=complexity,
            smooth_landmarks=True,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame_bgr: np.ndarray) -> Tracked:
        res = self._holistic.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return Tracked(
            left=_arr(res.left_hand_landmarks),
            right=_arr(res.right_hand_landmarks),
            pose=_arr(res.pose_landmarks, with_visibility=True),
            face=_arr(res.face_landmarks),
            raw=res,
        )

    def close(self):
        self._holistic.close()


# ---------------------------------------------------------------- drawing
def _lighten(color, amount=0.18):
    return tuple(int(c * (1 - amount) + 255 * amount) for c in color)


class _Canvas:
    """Two layers: a soft 'glow' layer that gets blurred, and a thin bright 'core' layer."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.glow = np.zeros((h, w, 3), np.uint8)
        self.core = np.zeros((h, w, 3), np.uint8)

    def line(self, a, b, color, th=2):
        a, b = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
        cv2.line(self.glow, a, b, color, th * 2 + 1, cv2.LINE_AA)
        cv2.line(self.core, a, b, _lighten(color), th, cv2.LINE_AA)

    def dot(self, p, color, r=2):
        p = (int(p[0]), int(p[1]))
        cv2.circle(self.glow, p, r + 2, color, -1, cv2.LINE_AA)
        cv2.circle(self.core, p, r, _lighten(color), -1, cv2.LINE_AA)

    def ellipse(self, centre, axes, angle, color, th=2):
        c = (int(centre[0]), int(centre[1]))
        ax = (max(1, int(axes[0])), max(1, int(axes[1])))
        cv2.ellipse(self.glow, c, ax, angle, 0, 360, color, th * 2 + 1, cv2.LINE_AA)
        cv2.ellipse(self.core, c, ax, angle, 0, 360, _lighten(color), th, cv2.LINE_AA)

    def finish(self):
        w, h = self.w, self.h
        small = cv2.resize(self.glow, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        halo = cv2.GaussianBlur(small, (0, 0), 3)
        halo = cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)
        out = np.full((h, w, 3), BACKGROUND, np.uint8)
        out = cv2.add(out, cv2.convertScaleAbs(halo, alpha=GLOW_STRENGTH))
        out = cv2.add(out, cv2.convertScaleAbs(self.glow, alpha=GLOW_STRENGTH * 0.3))
        return cv2.add(out, self.core)


def _pose_ok(p):
    return p[3] >= POSE_VIS_MIN and -0.1 < p[0] < 1.1 and -0.1 < p[1] < 1.1


def _head(cv, t, w, h, shoulder_px):
    """Draw the head as one smooth oval. Returns the point under the chin (for the neck) or None."""
    pose = t.pose
    if pose is not None and _pose_ok(pose[P_EAR_L]) and _pose_ok(pose[P_EAR_R]):
        a = np.array([pose[P_EAR_L][0] * w, pose[P_EAR_L][1] * h])
        b = np.array([pose[P_EAR_R][0] * w, pose[P_EAR_R][1] * h])
        d = float(np.linalg.norm(a - b))
        if d > 6:
            theta = np.arctan2(b[1] - a[1], b[0] - a[0])
            down = np.array([-np.sin(theta), np.cos(theta)])
            if down[1] < 0:
                down = -down
            centre = (a + b) / 2 + down * 0.12 * d
            rx, ry = HEAD_WIDTH * d, HEAD_HEIGHT * d
            cv.ellipse(centre, (rx, ry), float(np.degrees(theta)), BODY_COLOR, BODY_THICKNESS)
            return centre + down * ry
    if t.face is not None:
        pts = np.array([[t.face[i][0] * w, t.face[i][1] * h] for i in FACE_OVAL], np.float32)
        (cx, cy), (ma, mi), ang = cv2.fitEllipse(pts)
        cv.ellipse((cx, cy), (ma / 2, mi / 2), ang, BODY_COLOR, BODY_THICKNESS)
        return np.array([cx, cy + max(ma, mi) / 2])
    if pose is not None and _pose_ok(pose[P_NOSE]) and shoulder_px:
        centre = np.array([pose[P_NOSE][0] * w, pose[P_NOSE][1] * h + 0.05 * shoulder_px])
        rx, ry = 0.2 * shoulder_px, 0.3 * shoulder_px
        cv.ellipse(centre, (rx, ry), 0.0, BODY_COLOR, BODY_THICKNESS)
        return centre + np.array([0.0, ry])
    return None


def render_neon(t: Tracked, w: int, h: int) -> np.ndarray:
    """Return a BGR image (h, w, 3): dark background + glowing stick-man."""
    cv = _Canvas(w, h)

    def px(a):
        return np.array([a[0] * w, a[1] * h])

    shoulder_mid, shoulder_px = None, 0.0
    pose = t.pose
    if pose is not None and _pose_ok(pose[P_SH_L]) and _pose_ok(pose[P_SH_R]):
        a, b = px(pose[P_SH_L]), px(pose[P_SH_R])
        shoulder_mid, shoulder_px = (a + b) / 2, float(np.linalg.norm(a - b))
        cv.line(a, b, BODY_COLOR, BODY_THICKNESS)                    # shoulder bar
        if _pose_ok(pose[P_HIP_L]) and _pose_ok(pose[P_HIP_R]):      # spine down to the hips ...
            end = (px(pose[P_HIP_L]) + px(pose[P_HIP_R])) / 2
        else:                                                        # ... or a short spine off the picture
            end = np.array([shoulder_mid[0], min(h - 1.0, shoulder_mid[1] + 1.6 * shoulder_px)])
        cv.line(shoulder_mid, end, BODY_COLOR, BODY_THICKNESS)
        for i, j in ARM_LINES:
            if _pose_ok(pose[i]) and _pose_ok(pose[j]):
                cv.line(px(pose[i]), px(pose[j]), BODY_COLOR, BODY_THICKNESS)

    chin = _head(cv, t, w, h, shoulder_px)
    if chin is not None and shoulder_mid is not None:
        cv.line(chin, shoulder_mid, BODY_COLOR, BODY_THICKNESS)      # neck

    # hands last, so they sit on top: every one of the 21 points is a visible dot
    for hand in (t.left, t.right):
        if hand is None:
            continue
        for a, b in HAND_CONNECTIONS:
            cv.line(px(hand[a]), px(hand[b]), HAND_COLOR, HAND_THICKNESS)
        for i in range(21):
            cv.dot(px(hand[i]), HAND_DOT_COLOR, HAND_DOT + (1 if i in FINGERTIPS else 0))

    return cv.finish()


# ---------------------------------------------------------------- GRU features (for later, not used by the app)
FEATURE_DIM = 21 * 3 * 2 + 7 * 2 + 6 * 2 + 4   # = 156
_BODY_POSE = [P_NOSE, P_SH_L, P_SH_R, P_EL_L, P_EL_R, P_WR_L, P_WR_R]
_FACE_KEY = [FOREHEAD, CHIN, 13, 234, 454, 1]   # forehead, chin, mouth, cheeks, nose tip


def feature_vector(t: Tracked) -> np.ndarray:
    """
    156 numbers per frame, position kept (NOT wrist-normalised): 126 two hands, 14 body points,
    12 face points, 4 'is it there' flags. Measured from the shoulder centre, divided by shoulder
    width. A missing part = zeros. (The current GRU uses 130 numbers, so this is NOT compatible.)
    """
    centre, scale = np.array([0.5, 0.5]), 0.5
    if t.pose is not None and _pose_ok(t.pose[P_SH_L]) and _pose_ok(t.pose[P_SH_R]):
        a, b = t.pose[P_SH_L][:2], t.pose[P_SH_R][:2]
        width = float(np.linalg.norm(a - b))
        if width > 1e-3:
            centre, scale = (a + b) / 2, width

    def norm_xyz(arr):
        out = arr[:, :3].astype(np.float32).copy()
        out[:, :2] = (out[:, :2] - centre) / scale
        out[:, 2] = out[:, 2] / scale
        return out

    parts = []
    for hand in (t.left, t.right):
        parts.append(norm_xyz(hand).ravel() if hand is not None else np.zeros(63, np.float32))
    parts.append(norm_xyz(t.pose[_BODY_POSE])[:, :2].ravel() if t.pose is not None else np.zeros(14, np.float32))
    parts.append(norm_xyz(t.face[_FACE_KEY])[:, :2].ravel() if t.face is not None else np.zeros(12, np.float32))
    parts.append(np.array([t.left is not None, t.right is not None,
                           t.face is not None, t.pose is not None], np.float32))
    return np.concatenate(parts).astype(np.float32)
