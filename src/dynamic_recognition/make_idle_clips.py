"""
Make synthetic "Idle" clips from the static letter data we already have, so the
static letters (A-Y) do not have to be recorded again.

Run from the SignBridge folder:
    python -m src.dynamic_recognition.make_idle_clips
    python -m src.dynamic_recognition.make_idle_clips --count 100

Clips are saved in datasets/custom_dynamic/Idle/ as synthetic_0000.npy, ...
Running it again deletes the old synthetic clips first (your real Idle clips stay).
Each clip has the same format as a recorded clip: shape (30, 130).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_CSV = Path("datasets/processed/static_landmarks.csv")
WEBCAM_DIR = Path("datasets/custom_static/webcam")
IDLE_DIR = Path("datasets/custom_dynamic/Idle")
SEQ_LEN = 30
FEATURES = [f"f{i}" for i in range(63)]

parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=80, help="how many clips to make")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
IDLE_DIR.mkdir(parents=True, exist_ok=True)
for old in IDLE_DIR.glob("synthetic_*.npy"):
    old.unlink()

# 1. All hand shapes we already have (63 numbers each)
tables = [pd.read_csv(BASE_CSV)[FEATURES]]
for csv_file in sorted(WEBCAM_DIR.glob("session_*.csv")):
    part = pd.read_csv(csv_file)
    if len(part):
        tables.append(part[FEATURES])
shapes = np.concatenate([t.to_numpy(dtype=np.float32) for t in tables])
print("Hand shapes available:", len(shapes))


def mirror(shape):
    """Left hand <-> right hand (flip x of all 21 landmarks)."""
    s = shape.reshape(21, 3).copy()
    s[:, 0] *= -1
    return s.reshape(63)


KINDS = ["hold", "slow_move", "hand_enters", "hand_leaves", "no_hand"]
PROBABILITIES = [0.60, 0.15, 0.07, 0.08, 0.10]


def make_clip(kind):
    clip = np.zeros((SEQ_LEN, 130), dtype=np.float32)
    if kind == "no_hand":
        return clip
    shape = shapes[rng.integers(len(shapes))]
    if rng.random() < 0.5:
        shape = mirror(shape)
    target_shape = shape + rng.normal(0, 0.03, 63)       # the hand tilts a little
    slot = int(rng.integers(2))                          # which hand slot (Left or Right)
    position = rng.uniform(0.2, 0.8, size=2)             # where the wrist is on the screen
    drift = rng.uniform(-0.06, 0.06, size=2) if kind == "slow_move" else np.zeros(2)
    for t in range(SEQ_LEN):
        progress = t / (SEQ_LEN - 1)
        frame_shape = shape + (target_shape - shape) * progress + rng.normal(0, 0.01, 63)
        frame_position = position + drift * progress + rng.normal(0, 0.003, 2)
        clip[t, slot * 65: slot * 65 + 63] = frame_shape
        clip[t, slot * 65 + 63: slot * 65 + 65] = frame_position
    if kind == "hand_enters":
        clip[: int(rng.integers(5, 20))] = 0
    elif kind == "hand_leaves":
        clip[int(rng.integers(10, 25)):] = 0
    return clip


counts = {k: 0 for k in KINDS}
for i in range(args.count):
    kind = str(rng.choice(KINDS, p=PROBABILITIES))
    counts[kind] += 1
    np.save(IDLE_DIR / f"synthetic_{i:04d}.npy", make_clip(kind))

print(f"Created {args.count} synthetic Idle clips in {IDLE_DIR}")
for kind, n in counts.items():
    print(f"  {kind}: {n}")
real = [p for p in IDLE_DIR.glob("*.npy") if not p.name.startswith("synthetic_")]
print("Real recorded Idle clips (untouched):", len(real))