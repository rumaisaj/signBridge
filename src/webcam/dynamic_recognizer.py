"""
Moving-sign recognition (GRU) for the live app, with an automatic MOTION GATE.

How it works (auto=True, the default):
  idle     : the hand is still -> the normal still-letter model works as usual.
  recording: the hand starts to MOVE -> still letters are paused (busy() is True),
             frames are buffered (starting a little BEFORE the movement began, so the
             first hand shape of J / Z is inside the clip), 1.5 s in total
             (the same length as the training clips).
  decide   : the GRU says J / Z / ... / Idle. Idle or low confidence -> nothing typed.
  rearm    : after a decision the hand must be still again (and a short cooldown must
             pass) before a new movement can start a clip.

Speed:
  * process(frame, result=...) can reuse a MediaPipe result that the app already computed,
    so MediaPipe runs only ONCE per frame (without result= it runs its own, like before).
  * early_finish=True (optional): when the hand stops moving, the clip is closed early and
    the rest is filled with the last pose (a training clip also ends with a still hand).

The press-to-record path (button / key M) still works as a fallback.

Where to put it: src/webcam/dynamic_recognizer.py  (replaces the old file)

    dyn = DynamicRecognizer("models/gru_dynamic.pt")
    name = dyn.process(raw_frame, result=mediapipe_result)   # every frame; raw_frame is NOT mirrored
    dyn.busy()                      # True while a moving sign is happening
    dyn.capture_text()              # text for the status line
    dyn.reset()                     # forget old movement (e.g. when the camera comes back after Text -> Sign)
    dyn.close()

Taught signs (src/webcam/custom_signs.py), two optional hooks:
    dyn.custom_matcher = custom.match   # function(clip) -> (name, confidence) or None, tried before the GRU answer
    dyn.clip_sink = function            # teach mode: gets (clip or None, seen_fraction, start_time) instead of recognising
"""
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch import nn

from src.preprocessing.landmark_utils import landmarks_to_array, normalize_landmarks

DEBUG = True
torch.set_num_threads(1)

TIP_IDS = [0, 4, 8, 12, 16, 20]  # wrist + 5 fingertips, used to measure movement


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


def hand_track(result):
    """Wrist + fingertip positions (image coordinates) and the hand size, for the motion gate."""
    if not result.multi_hand_landmarks:
        return None, 1.0
    points = landmarks_to_array(result.multi_hand_landmarks[0])[:, :2]
    scale = float(np.max(np.linalg.norm(points - points[0], axis=1)))
    return points[TIP_IDS], max(scale, 1e-6)


class DynamicRecognizer:
    def __init__(
        self,
        model_path="models/gru_dynamic.pt",
        auto=True,                 # True: motion gate starts a clip by itself
        countdown_seconds=1.5,     # manual mode only: time to form the first hand shape
        record_seconds=1.5,        # same length as a training clip
        min_confidence=0.75,       # raise it if wrong signs are accepted, lower it if J/Z are missed
        min_hand_fraction=0.6,     # the hand must be seen in this part of the clip
        cooldown_seconds=0.5,      # after a recognized sign, nothing new for this long
        move_threshold=0.06,       # movement (hand sizes per motion_window) that starts a clip
        still_threshold=0.03,      # below this the hand counts as still again
        motion_window=0.15,        # seconds over which movement is measured
        preroll_seconds=0.3,       # the clip starts this long before the movement was noticed
        rearm_still_seconds=0.3,   # hand must stay still this long after a decision
        early_finish=False,        # True: close the clip as soon as the sign is over (faster J / Z)
        min_clip_seconds=0.7,      # early finish is never earlier than this
        calm_seconds=0.25,         # the hand must be still this long to close the clip early
    ):
        self.auto = auto
        self.countdown_seconds = countdown_seconds
        self.record_seconds = record_seconds
        self.min_confidence = min_confidence
        self.min_hand_fraction = min_hand_fraction
        self.cooldown_seconds = cooldown_seconds
        self.move_threshold = move_threshold
        self.still_threshold = still_threshold
        self.motion_window = motion_window
        self.preroll_seconds = preroll_seconds
        self.rearm_still_seconds = rearm_still_seconds
        self.early_finish = early_finish
        self.min_clip_seconds = min_clip_seconds
        self.calm_seconds = calm_seconds

        self.available = False
        self._state = "idle"          # idle | countdown | recording | rearm
        self._until = 0.0
        self._clip = []
        self._clip_start = 0.0
        self._auto_triggered = False
        self._still_since = None
        self._calm_since = None
        self._hist = deque(maxlen=90)
        self._notice = ""
        self._notice_until = 0.0
        self._cooldown_until = 0.0
        self._hands = None            # own MediaPipe, created only if no shared result is given
        self.last_clip_start = 0.0    # time.monotonic() when the last clip began (used by the app to replace I/D)
        self.last_confidence = 0.0
        self.last_clip_seq = 0
        self.last_clip_non_idle = False
        self.custom_matcher = None    # taught signs: function(clip) -> (name, confidence) or None
        self.clip_sink = None         # teach mode: takes every clip (as a new sample) instead of recognising it
        path = Path(model_path)
        if not path.exists():
            print(f"Moving-sign model not found: {path}. Moving signs are OFF.")
            return
        checkpoint = torch.load(path, map_location="cpu")
        self.classes = checkpoint["classes"]
        self.seq_len = checkpoint["seq_len"]
        self.idle_index = self.classes.index("Idle") if "Idle" in self.classes else None
        self.model = GRUClassifier(
            checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], len(self.classes)
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.available = True
        print(
            "Moving-sign model loaded. Gestures:", self.classes,
            "| auto motion gate:", self.auto, "| early finish:", self.early_finish,
        )

    # ---------------------------------------------------------------- state
    def begin_capture(self, now=None):
        """Manual fallback (button / key M): countdown, then recording."""
        if not self.available or self._state != "idle":
            return
        now = time.monotonic() if now is None else now
        self._state = "countdown"
        self._until = now + self.countdown_seconds
        self._notice = ""
        self._notice_until = 0.0

    def reset(self):
        """Forget the movement history and any half-finished clip, so the gate starts fresh."""
        self._state = "idle"
        self._clip = []
        self._hist.clear()
        self._still_since = None
        self._calm_since = None
        self._cooldown_until = time.monotonic() + 0.5

    def busy(self, now=None):
        """True while a moving sign is happening (or just happened): still letters must be ignored."""
        if not self.available:
            return False
        now = time.monotonic() if now is None else now
        return self._state != "idle" or now < self._cooldown_until

    def capture_text(self, now=None):
        now = time.monotonic() if now is None else now
        if self._state == "countdown":
            return f"Moving sign: get ready ... {max(self._until - now, 0):.1f}"
        if self._state == "recording":
            return "Movement detected - analysing ..." if self._auto_triggered else "RECORDING - do the sign now"
        if now < self._notice_until:
            return self._notice
        return ""

    def debug_text(self):
        if not self.available:
            return "Moving-sign model not found (models/gru_dynamic.pt)"
        if self.auto:
            return "Hold a letter still to type it | move your hand to sign J / Z (or press M)"
        return "Moving sign (J, Z, ...): press the button or key M"

    # ----------------------------------------------------------- motion gate
    def _motion(self, now):
        """Average movement of wrist + fingertips over the last motion_window seconds, in hand sizes."""
        if not self._hist:
            return 0.0
        cur = self._hist[-1]
        if not cur["seen"]:
            return 0.0
        target = now - self.motion_window
        old = None
        for entry in self._hist:  # oldest -> newest; keep the newest one that is older than the window
            if entry["t"] >= target:
                break
            old = entry
        if old is None or not old["seen"]:
            return 0.0
        return float(np.linalg.norm(cur["tips"] - old["tips"], axis=1).mean() / cur["scale"])

    def _start_auto_clip(self, now, motion):
        self._state = "recording"
        self._auto_triggered = True
        self._calm_since = None
        self._clip = [e for e in self._hist if e["t"] >= now - self.preroll_seconds]
        self._clip_start = self._clip[0]["t"] if self._clip else now
        if DEBUG:
            print(f"Motion gate: movement {motion:.3f} >= {self.move_threshold} -> recording a clip")

    def _own_result(self, raw_frame_bgr):
        if self._hands is None:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
        return self._hands.process(cv2.cvtColor(raw_frame_bgr, cv2.COLOR_BGR2RGB))

    # -------------------------------------------------------------- process
    def process(self, raw_frame_bgr, now=None, result=None):
        """
        Call every frame. Returns the name of a recognized moving sign, or None.
        result = MediaPipe Hands result of the NOT mirrored frame (max_num_hands=2). If it is
        given, no second MediaPipe run is needed.
        """
        if not self.available:
            return None
        if self._state == "idle" and not self.auto:
            return None
        now = time.monotonic() if now is None else now

        if self._state == "countdown":
            if now < self._until:
                return None
            self._state = "recording"
            self._clip, self._clip_start, self._auto_triggered = [], now, False
            self._calm_since = None

        if result is None:
            result = self._own_result(raw_frame_bgr)
        tips, scale = hand_track(result)
        entry = {"t": now, "feat": frame_features(result), "tips": tips, "scale": scale, "seen": tips is not None}
        self._hist.append(entry)

        if self._state == "idle":  # auto mode: watch for movement
            if now >= self._cooldown_until:
                motion = self._motion(now)
                if motion >= self.move_threshold:
                    self._start_auto_clip(now, motion)
            return None

        if self._state == "recording":
            self._clip.append(entry)
            elapsed = now - self._clip_start
            if elapsed >= self.record_seconds:
                return self._finish(now)
            if self.early_finish and self._auto_triggered and elapsed >= self.min_clip_seconds:
                if self._motion(now) < self.still_threshold:
                    if self._calm_since is None:
                        self._calm_since = now
                    if now - self._calm_since >= self.calm_seconds:
                        return self._finish(now)
                else:
                    self._calm_since = None
            return None

        if self._state == "rearm":  # wait until the hand is still again
            if self._motion(now) < self.still_threshold:
                if self._still_since is None:
                    self._still_since = now
                if now - self._still_since >= self.rearm_still_seconds and now >= self._cooldown_until:
                    self._state = "idle"
            else:
                self._still_since = None
        return None

    def _finish(self, now):
        entries = self._clip
        auto = self._auto_triggered
        self._clip = []
        self._still_since = None
        self._calm_since = None
        self._state = "rearm" if self.auto else "idle"
        self._cooldown_until = now + 0.3  # short pause even when nothing was recognized

        self.last_clip_start = entries[0]["t"] if entries else now
        count = len(entries)
        hand_count = sum(1 for e in entries if e["seen"])

        if self.clip_sink is not None and (count < 10 or hand_count < self.min_hand_fraction * count):
            self.clip_sink(None, hand_count / max(count, 1), self.last_clip_start)  # teach mode: a bad clip
            return None
        if count < 10:
            return self._fail(now, "" if auto else "Camera too slow, try again")
        if hand_count < self.min_hand_fraction * count:
            return self._fail(now, "" if auto else "Hand not seen well, try again")

        # sample seq_len frames evenly over record_seconds; after an early finish the last pose is repeated
        times = np.array([e["t"] for e in entries])
        targets = times[0] + np.linspace(0.0, self.record_seconds, self.seq_len)
        positions = np.clip(np.searchsorted(times, targets, side="right") - 1, 0, count - 1)
        clip = np.stack([entries[i]["feat"] for i in positions]).astype(np.float32)
        if self.clip_sink is not None:  # teach mode: this clip is a sample of a new sign, nothing to recognise
            self.clip_sink(clip, hand_count / count, self.last_clip_start)
            return None
        with torch.no_grad():
            probs = torch.softmax(self.model(torch.from_numpy(clip[None])), dim=1)[0].numpy()
        order = np.argsort(probs)[::-1]
        best, confidence = self.classes[order[0]], float(probs[order[0]])
        self.last_confidence = confidence
        if DEBUG:
            top = ", ".join(f"{self.classes[i]} {probs[i] * 100:.0f}%" for i in order[:3])
            length = times[-1] - times[0]
            print(f"GRU result: {top} | {count} frames in {length:.2f} s, hand seen in {hand_count}")

        if self.custom_matcher is not None:  # a sign the teacher taught: it wins when the movement fits it
            found = self.custom_matcher(clip)
            if found:
                self.last_confidence = found[1]
                self.last_clip_non_idle = True
                self.last_clip_seq += 1
                self._cooldown_until = now + self.cooldown_seconds
                return found[0]
        if best == "Idle":
            self.last_clip_non_idle = False
            self.last_clip_seq += 1
            return self._fail(now, "" if auto else f"Not recognized (best: Idle {confidence * 100:.0f}%), try again")
        self.last_clip_non_idle = True
        self.last_clip_seq += 1
        if confidence < self.min_confidence:
            return self._fail(now, f"Not sure ({best} {confidence * 100:.0f}%), try again")
        self._cooldown_until = now + self.cooldown_seconds
        return best

    def _fail(self, now, text):
        self._notice = text
        self._notice_until = now + 2.0
        return None

    def close(self):
        if self._hands is not None:
            self._hands.close()