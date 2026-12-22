"""
Teach SignBridge a NEW moving sign on the spot - no retraining.

Where to put it: src/webcam/custom_signs.py

How it works
  * A taught sign is just 5 recordings (30 x 130 numbers, exactly like the GRU clips), saved in
    datasets/taught_signs/<Name>/taught_<time>.npy   (NOT inside custom_dynamic, so train_gru
    never sees them).
  * Recognition = "which taught recording is the live movement closest to?"  The distance is DTW
    (dynamic time warping): the same sign may start a little earlier or later, or be a bit
    faster or slower, and it still counts as close.
  * Every taught sign gets a RADIUS from its own 5 samples (how much you vary when you repeat
    it). A live movement is accepted only inside that radius.
  * Before saving, the new sign is compared with all built-in signs and all other taught signs.
    If it is too close to one of them it is refused (they could be mixed up).

Settings are at the top of the file.
"""
import re
import shutil
import time
from pathlib import Path

import numpy as np

TAUGHT_DIR = Path("datasets/taught_signs")
BUILTIN_DIR = Path("datasets/custom_dynamic")
SAMPLES_NEEDED = 5          # recordings needed to teach one sign
DEBUG = True                # print the distances in the terminal (useful for tuning)

BAND = 6                    # DTW: a sign may be shifted by this many frames (of 30) in time
POS_WEIGHT = 3.0            # the 4 wrist-position numbers count this much more than a shape number
RADIUS_FACTOR = 1.4         # bigger = accepts more variation (but may confuse signs); smaller = stricter
MIN_RADIUS = 0.04           # a radius is never smaller than this
CONFLICT_SHARE = 0.25       # refuse a new sign if this share of another sign's clips would count as it
RESERVED = {"idle", "space", "clear", "done", "delete", "backspace"}

_WEIGHTS = np.ones(130, dtype=np.float32)
_WEIGHTS[[63, 64, 128, 129]] = POS_WEIGHT


def clean_name(text):
    """'good morning' -> 'Good_Morning' (same rule as the recorder, so it is a safe folder name)."""
    words = [w for w in re.split(r"[^A-Za-z0-9]+", text.strip()) if w]
    return "_".join(w.capitalize() for w in words)


def _prep(clip):
    return np.asarray(clip, dtype=np.float32) * _WEIGHTS


def distance(a, b, band=BAND):
    """DTW distance between two prepared clips (30 x 130). Smaller = more alike."""
    n, m = len(a), len(b)
    diff = a[:, None, :] - b[None, :, :]
    cost = np.sqrt((diff * diff).sum(axis=2)).tolist()
    inf = float("inf")
    prev = [inf] * (m + 1)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = [inf] * (m + 1)
        row = cost[i - 1]
        for j in range(max(1, i - band), min(m, i + band) + 1):
            best = prev[j]
            if cur[j - 1] < best:
                best = cur[j - 1]
            if prev[j - 1] < best:
                best = prev[j - 1]
            cur[j] = row[j - 1] + best
        prev = cur
    return prev[m] / (n + m)


def _spread(preps):
    """How much the samples of one sign differ from each other -> (radius, nearest distances, consistency)."""
    nn = [min(distance(a, b) for j, b in enumerate(preps) if j != i) for i, a in enumerate(preps)]
    median, worst = float(np.median(nn)), max(nn)
    radius = max(RADIUS_FACTOR * min(worst, 2.0 * median), MIN_RADIUS)  # one odd sample cannot blow it up
    return radius, nn, worst / max(median, 1e-6)


class CustomSigns:
    def __init__(self, folder=TAUGHT_DIR, builtin=BUILTIN_DIR):
        self.folder = Path(folder)
        self.builtin = Path(builtin)
        self.signs = {}      # name -> {"clips": [prepared clips], "radius": float}
        self.load()

    # ------------------------------------------------------------ storage
    def load(self):
        self.signs = {}
        if not self.folder.exists():
            return
        for sub in sorted(p for p in self.folder.iterdir() if p.is_dir()):
            clips = [np.load(f) for f in sorted(sub.glob("*.npy"))]
            clips = [c for c in clips if c.shape == (30, 130)]
            if len(clips) >= 2:
                preps = [_prep(c) for c in clips]
                self.signs[sub.name] = {"clips": preps, "radius": _spread(preps)[0]}

    def names(self):
        return sorted(self.signs)

    def count(self, name):
        return len(self.signs[name]["clips"]) if name in self.signs else 0

    def builtin_names(self):
        if not self.builtin.exists():
            return []
        return sorted(p.name for p in self.builtin.iterdir() if p.is_dir())

    def delete(self, name):
        if name in self.signs:
            del self.signs[name]
        shutil.rmtree(self.folder / name, ignore_errors=True)

    # ------------------------------------------------------------ teaching
    def check_name(self, text, taken=()):
        """Typed text -> (clean name, None) or (None, reason why it cannot be used)."""
        name = clean_name(text)
        if len(re.sub(r"[^A-Za-z]", "", name)) < 2:
            return None, "Type a name with at least 2 English letters."
        key = name.lower()
        if key in RESERVED:
            return None, f"'{name}' is a command sign and cannot be used."
        if any(key == clean_name(t).lower() for t in list(taken) + self.builtin_names()):
            return None, f"'{name}' is already a built-in sign. Choose another name."
        if any(key == n.lower() for n in self.signs):
            return None, f"'{name}' is already taught. Delete it first to teach it again."
        return name, None

    def _builtin_clips(self, per_class=8):
        out = {}
        if not self.builtin.exists():
            return out
        for sub in sorted(p for p in self.builtin.iterdir() if p.is_dir()):
            files = sorted(sub.glob("*.npy"))
            if sub.name.lower() == "idle" or not files:
                continue
            pick = sorted(set(np.linspace(0, len(files) - 1, min(per_class, len(files))).round().astype(int)))
            clips = [np.load(files[i]) for i in pick]
            out[sub.name] = [_prep(c) for c in clips if c.shape == (30, 130)]
        return out

    def conflicts(self, preps, radius):
        """Signs that the new sign could be mixed up with -> list of (name, share of their clips)."""
        others = {name: s["clips"] for name, s in self.signs.items()}
        for name, clips in self._builtin_clips().items():
            others.setdefault(name, clips)
        found = []
        for name, clips in others.items():
            if not clips:
                continue
            close = sum(1 for c in clips if min(distance(c, p) for p in preps) <= radius)
            if close / len(clips) >= CONFLICT_SHARE:
                found.append((name, close / len(clips)))
        return sorted(found, key=lambda item: -item[1])

    def teach(self, name, raw_clips):
        """Save a new sign from its recordings. Returns a dict: ok, and why not / how good it is."""
        preps = [_prep(c) for c in raw_clips]
        radius, nn, consistency = _spread(preps)
        clashes = self.conflicts(preps, radius)
        if DEBUG:
            print(f"Teach '{name}': radius {radius:.3f}, sample distances {[round(x, 3) for x in nn]}, "
                  f"consistency {consistency:.1f}, clashes {clashes}")
        if clashes:
            return {"ok": False, "clashes": clashes, "radius": radius, "consistency": consistency}
        folder = self.folder / name
        folder.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time() * 1000)
        for k, clip in enumerate(raw_clips):
            np.save(folder / f"taught_{stamp + k}.npy", np.asarray(clip, dtype=np.float32))
        self.signs[name] = {"clips": preps, "radius": radius}
        return {"ok": True, "clashes": [], "radius": radius, "consistency": consistency}

    # ------------------------------------------------------------ recognizing
    def scores(self, clip):
        """Every taught sign with how close the clip is: sorted list of (distance / radius, distance, name)."""
        c = _prep(clip)
        scored = []
        for name, s in self.signs.items():
            d = min(distance(c, p) for p in s["clips"])
            scored.append((d / s["radius"], d, name))
        return sorted(scored)

    def match(self, clip):
        """A live clip -> (name, confidence) of a taught sign, or None. Used by DynamicRecognizer."""
        if not self.signs:
            return None
        scored = self.scores(clip)
        ratio, d, name = scored[0]
        if DEBUG:
            top = ", ".join(f"{n} {r:.2f}" for r, _, n in scored[:3])
            print(f"Taught signs (distance / radius, accepted below 1.00): {top}")
        if ratio > 1.0:
            return None
        if len(scored) > 1 and scored[1][0] <= 1.0 and scored[1][0] < ratio * 1.25:
            return None  # two taught signs fit about equally well: do not guess
        return name, float(np.clip(1.0 - 0.35 * ratio, 0.6, 0.99))
