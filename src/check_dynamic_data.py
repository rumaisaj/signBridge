"""
Check the recorded dynamic clips.

Run from the SignBridge folder:
    python -m src.dynamic_recognition.check_dynamic_data          (summary of all gestures)
    python -m src.dynamic_recognition.check_dynamic_data J        (summary + picture for gesture J)

The picture is saved in outputs/dynamic_<gesture>.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("datasets/custom_dynamic")
OUTPUTS_DIR = Path("outputs")
EXPECTED_SHAPE = (30, 130)
OUTPUTS_DIR.mkdir(exist_ok=True)


def hand_flags(clip):
    """For every frame: is a hand present in slot 0 (Left) / slot 1 (Right)?"""
    left = np.abs(clip[:, 0:65]).sum(axis=1) > 0
    right = np.abs(clip[:, 65:130]).sum(axis=1) > 0
    return left, right


def main_slot(clip):
    """Slot (0 or 1) that has a hand in more frames."""
    left, right = hand_flags(clip)
    return 0 if left.sum() >= right.sum() else 1


def wrist_path(clip):
    """Wrist position over time, drawn like the mirrored screen (x flipped)."""
    slot = main_slot(clip)
    present = hand_flags(clip)[slot]
    base = slot * 65
    xs = 1 - clip[present, base + 63]
    ys = clip[present, base + 64]
    return xs, ys


def movement_curve(clip):
    """How much the hand shape changes from one frame to the next."""
    slot = main_slot(clip)
    base = slot * 65
    shape = clip[:, base:base + 63]
    return np.abs(np.diff(shape, axis=0)).sum(axis=1)


def load_clips(gesture):
    clips = []
    for path in sorted((DATA_DIR / gesture).glob("*.npy")):
        clips.append((path, np.load(path)))
    return clips


if not DATA_DIR.exists():
    print("Folder not found:", DATA_DIR)
    raise SystemExit

gestures = sorted(f.name for f in DATA_DIR.iterdir() if f.is_dir())
print(f"{'Gesture':<14}{'Clips':>6}{'Bad shape':>11}{'Hand seen':>11}")
for gesture in gestures:
    clips = load_clips(gesture)
    if not clips:
        print(f"{gesture:<14}{0:>6}")
        continue
    bad_shape = sum(1 for _, c in clips if c.shape != EXPECTED_SHAPE)
    seen = []
    for _, c in clips:
        left, right = hand_flags(c)
        seen.append((left | right).mean())
    print(f"{gesture:<14}{len(clips):>6}{bad_shape:>11}{np.mean(seen) * 100:>10.0f}%")

if len(sys.argv) > 1:
    gesture = sys.argv[1]
    clips = [(p, c) for p, c in load_clips(gesture) if c.shape == EXPECTED_SHAPE]
    if not clips:
        print(f"\nNo valid clips found for {gesture}")
        raise SystemExit

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for _, clip in clips:
        xs, ys = wrist_path(clip)
        if len(xs) > 1:
            axes[0].plot(xs, ys, alpha=0.5)
            axes[0].scatter(xs[0], ys[0], s=20, color="green")  # start of the clip
        axes[1].plot(movement_curve(clip), alpha=0.5)
    axes[0].set_title(f"{gesture}: wrist path (green dot = start)")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(1, 0)
    axes[0].set_xlabel("left to right on screen")
    axes[0].set_ylabel("top to bottom on screen")
    axes[1].set_title(f"{gesture}: hand shape change over time")
    axes[1].set_xlabel("frame number")
    axes[1].set_ylabel("change from the previous frame")
    plt.tight_layout()
    save_path = OUTPUTS_DIR / f"dynamic_{gesture}.png"
    plt.savefig(save_path, dpi=110)
    plt.close()
    print(f"\nSaved picture: {save_path}  ({len(clips)} clips)")