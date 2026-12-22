"""
Text -> Sign player for SignBridge. Offline, no camera needed.

Where to put it: src/webcam/sign_player.py
Run from the project folder:
    python -m src.webcam.sign_player
    python -m src.webcam.sign_player hello my name is maryam

Type in the window, ENTER plays and speaks it, TAB mirrors the picture, BACKSPACE deletes, ESC quits.
A word that was recorded plays as one moving sign; any other word is spelled letter by letter.
"""
import csv
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.speech.speaker import Speaker
from src.webcam.skeleton_view import Tracked, render_neon

DYNAMIC_DIR = Path("datasets/custom_dynamic")
TAUGHT_DIR = Path("datasets/taught_signs")   # signs taught in the app (Teach sign)
STATIC_DIR = Path("datasets/custom_static/webcam")
PREFERRED = "maryam"                  # whose recordings are used first
AVOID = {("maryam", "H")}             # (person, letter) recordings that are not good
NOT_WORDS = {"idle", "space", "clear", "done", "delete"}

W, H = 640, 480
HAND_SIZE = 0.28                      # size of the drawn hand (the real size is not saved)
FPS = 20                              # 30 frames = 1.5 s, the same as the recording
LETTER_FRAMES = 14                    # how long one spelled letter is shown
BLEND_FRAMES = 6                      # smooth change from one sign to the next
WINDOW = "SignBridge - Text to Sign"


def key_of(text):
    """'What's your name' and 'Whats_Your_Name' give the same key."""
    return " ".join(re.findall(r"[a-z]+", text.lower().replace("'", "").replace("_", " ")))


def clip_to_frames(clip):
    """(30, 130) recording -> list of frames, one frame = [hand or None, hand or None]."""
    frames = []
    for row in clip:
        hands = []
        for slot in (row[:65], row[65:]):
            if not np.any(slot):
                hands.append(None)
                continue
            points = slot[:63].reshape(21, 3) * HAND_SIZE
            points[:, :2] += slot[63:65]          # put the wrist back where it was
            hands.append(points)
        frames.append(hands)
    return frames


class SignLibrary:
    def __init__(self):
        self.words = self._load_words()      # "thank you" -> frames
        self.letters = self._load_letters()  # "A" -> frames

    def _load_words(self):
        words = {}
        for base in (DYNAMIC_DIR, TAUGHT_DIR):  # taught signs come last, so they win
            if not base.exists():
                continue
            for folder in sorted(p for p in base.iterdir() if p.is_dir()):
                if folder.name.lower() in NOT_WORDS:
                    continue
                files = sorted(folder.glob("*.npy"))
                files = [f for f in files if f.name.startswith(PREFERRED + "_")] or files
                clips = [np.load(f) for f in files]
                clips = [c for c in clips if c.shape == (30, 130)]
                if not clips:
                    continue
                # most typical clip: among those with the hand seen most, the one closest to the average
                seen = [int(np.any(c != 0, axis=1).sum()) for c in clips]
                best = [c for c, n in zip(clips, seen) if n >= max(seen) - 2]
                mean = np.mean(best, axis=0)
                words[key_of(folder.name)] = clip_to_frames(min(best, key=lambda c: np.linalg.norm(c - mean)))
        return words

    def _load_letters(self):
        rows = {}  # (letter, person) -> list of 63-number shapes
        for path in sorted(STATIC_DIR.glob("*.csv")):
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    shape = [float(r[f"f{i}"]) for i in range(63)]
                    rows.setdefault((r["label"], r["person"]), []).append(shape)

        def rank(item):
            letter, person = item
            return ((person, letter) in AVOID, person != PREFERRED)

        letters = {}
        for letter, person in sorted(rows, key=rank):
            if letter in letters or len(letter) != 1:
                continue
            data = np.array(rows[(letter, person)], dtype=np.float32)
            typical = data[np.argmin(np.linalg.norm(data - np.median(data, axis=0), axis=1))]
            points = typical.reshape(21, 3) * HAND_SIZE
            points[:, 0] *= -1  # letters were recorded on the MIRRORED frame, words were not
            points[:, :2] += (0.5, 0.75)
            letters[letter] = [[points, None]] * LETTER_FRAMES
        return letters

    def plan(self, text):
        """Text -> (list of (caption, frames), list of letters that have no recording)."""
        tokens = key_of(text).split()
        segments, missing, i = [], [], 0
        while i < len(tokens):
            for n in range(min(4, len(tokens) - i), 0, -1):  # longest phrase first
                phrase = " ".join(tokens[i:i + n])
                if len(phrase) > 1 and phrase in self.words:
                    segments.append((phrase.upper(), self.words[phrase]))
                    i += n
                    break
            else:
                word = tokens[i].upper()
                for pos, letter in enumerate(word):
                    frames = self.words.get(letter.lower()) if letter in "JZ" else self.letters.get(letter)
                    if frames is None:
                        missing.append(letter)
                        continue
                    caption = f"{word[:pos]}[{letter}]{word[pos + 1:]}"
                    segments.append((caption, frames))
                i += 1
        return segments, sorted(set(missing))


def blend(a, b):
    """In-between frames from pose a to pose b, so the hand does not jump."""
    for k in range(1, BLEND_FRAMES + 1):
        t = k / (BLEND_FRAMES + 1)
        yield [x * (1 - t) + y * t if x is not None and y is not None else (x if t < 0.5 else y)
               for x, y in zip(a, b)]


def timeline(segments):
    last = None
    for caption, frames in segments:
        if last is not None:
            for hands in blend(last, frames[0]):
                yield caption, hands
        for hands in frames:
            yield caption, hands
        last = frames[-1]


def draw(hands, mirror):
    hands = hands or [None, None]
    picture = render_neon(Tracked(left=hands[0], right=hands[1]), W, H)
    return cv2.flip(picture, 1) if mirror else picture


def put(img, text, y, scale=0.8, color=(255, 255, 255)):
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    library = SignLibrary()
    print("Words:", ", ".join(sorted(w for w in library.words if len(w) > 1)) or "none")
    print("Letters:", " ".join(sorted(library.letters)) or "none")
    if not library.words and not library.letters:
        print("No recordings found. Run this from the project folder.")
        return

    speaker = Speaker(rate=160)
    typed = " ".join(sys.argv[1:])
    play = iter(())
    caption, hands, note, mirror = "", None, "", False

    def start(text):
        segments, missing = library.plan(text)
        if text.strip():
            speaker.speak(text.strip().lower())
        return timeline(segments), ("No recording for: " + " ".join(missing) if missing else "")

    if typed:
        play, note = start(typed)

    while True:
        began = time.perf_counter()
        step = next(play, None)
        if step:
            caption, hands = step
        view = draw(hands, mirror)
        put(view, "> " + typed + "_", 35)
        put(view, note, 65, 0.6, (80, 160, 255))
        put(view, caption, H - 25, 1.0, (191, 212, 45))
        cv2.imshow(WINDOW, view)

        wait = max(1, int(1000 / FPS - (time.perf_counter() - began) * 1000))
        key = cv2.waitKey(wait) & 0xFF
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == 13:
            play, note = start(typed)
        elif key == 9:
            mirror = not mirror
        elif key == 8:
            typed = typed[:-1]
        elif 32 <= key < 127:
            typed += chr(key)
    speaker.close(timeout=3)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
