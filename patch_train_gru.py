"""One-time patch: stronger time-shift and speed augmentation in train_gru.py."""
import shutil
from pathlib import Path

path = Path("src/dynamic_recognition/train_gru.py")
text = path.read_text(encoding="utf-8")
if "speed = np.random.uniform" in text:
    print("Already patched.")
    raise SystemExit

lines = text.splitlines()


def find_one(prefix):
    hits = [i for i, line in enumerate(lines) if line.strip().startswith(prefix)]
    if len(hits) != 1:
        print(f"Cannot patch: expected one line starting with '{prefix}', found {len(hits)}. Nothing changed.")
        raise SystemExit
    return hits[0]


def indent_of(line):
    return line[: len(line) - len(line.lstrip())]


i = find_one("shift = np.random.randint(-3, 4)")
lines[i] = indent_of(lines[i]) + "shift = np.random.randint(-9, 10)  # move the clip in time (live windows are not perfectly aligned)"

j = find_one("noise = np.random.normal(0, 0.01, x.shape)")
pad = indent_of(lines[j])
lines[j:j] = [
    pad + "speed = np.random.uniform(0.8, 1.25)  # the sign done a bit slower or faster",
    pad + "positions = np.clip(np.round(14.5 + (np.arange(len(x)) - 14.5) * speed), 0, len(x) - 1).astype(int)",
    pad + "x = x[positions]",
]

shutil.copy(path, str(path) + ".pre_shift.bak")
path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Patched:", path)