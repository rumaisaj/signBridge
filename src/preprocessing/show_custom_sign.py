"""
Draw the hand shape of your recorded clips (from the saved landmark numbers).

Run from the SignBridge folder:
    python -m src.preprocessing.show_custom_sign --letter V

It draws the AVERAGE hand pose of each clip of that letter, side by side, and saves
outputs/custom_<LETTER>.png. The view is the same mirrored view you saw in the
collector window.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

WEBCAM_DIR = Path("datasets/custom_static/webcam")
OUTPUTS_DIR = Path("outputs")
FEATURES = [f"f{i}" for i in range(63)]
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGER_COLORS = {4: "tab:red", 8: "tab:orange", 12: "tab:green", 16: "tab:blue", 20: "tab:purple"}

parser = argparse.ArgumentParser()
parser.add_argument("--letter", required=True)
args = parser.parse_args()
letter = args.letter.strip().upper()

files = sorted(WEBCAM_DIR.glob("session_*.csv"))
data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
data = data[data["label"] == letter] if len(data) else data
if data.empty:
    print(f"No recorded clips for letter {letter}.")
    raise SystemExit

clips = sorted(data["source"].unique())
fig, axes = plt.subplots(1, len(clips), figsize=(3.2 * len(clips), 3.6), squeeze=False)
for ax, clip in zip(axes[0], clips):
    pose = data[data["source"] == clip][FEATURES].mean().to_numpy().reshape(21, 3)
    xs, ys = pose[:, 0], -pose[:, 1]  # image y points down, so flip it for drawing
    for a, b in CONNECTIONS:
        ax.plot([xs[a], xs[b]], [ys[a], ys[b]], color="gray", linewidth=2)
    ax.scatter(xs, ys, s=18, color="black", zorder=3)
    for tip, color in FINGER_COLORS.items():
        ax.scatter(xs[tip], ys[tip], s=70, color=color, zorder=4)
    ax.set_title(f"{letter}  clip {clip.split('_')[-1]}", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.4, 1.4)
    ax.axis("off")

fig.suptitle("thumb=red  index=orange  middle=green  ring=blue  pinky=purple", fontsize=9)
plt.tight_layout()
OUTPUTS_DIR.mkdir(exist_ok=True)
out = OUTPUTS_DIR / f"custom_{letter}.png"
plt.savefig(out, dpi=120)
print("Saved:", out, f"({len(clips)} clips)")
