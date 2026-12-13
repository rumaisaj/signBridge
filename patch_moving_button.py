"""
One-time patch: a "Moving sign" button and the M key in the app.

Run once from the SignBridge folder:
    python patch_moving_button.py

Backup: src/gui/app.py.pre_button2.bak. Nothing is written unless every change fits.
"""
import shutil
from pathlib import Path

APP = Path("src/gui/app.py")

METHOD = '''    def start_moving_sign(self):
        """Button or key M: record one moving sign (J, Z, Space, Done, words)."""
        if self.dynamic.available:
            self.dynamic.begin_capture()
'''


def indent_of(line):
    return line[: len(line) - len(line.lstrip())]


def find_one(lines, text):
    hits = [i for i, line in enumerate(lines) if line.strip() == text]
    if len(hits) != 1:
        raise ValueError(f'expected exactly one line "{text}", found {len(hits)}')
    return hits[0]


text = APP.read_text(encoding="utf-8")
if "start_moving_sign" in text:
    print("Already patched.")
    raise SystemExit
lines = text.splitlines()

try:
    i = find_one(lines, "self.status_label.grid(row=1, column=0, pady=(0, 10))")
    pad = indent_of(lines[i])
    lines[i + 1:i + 1] = [
        pad + "self.moving_button = ctk.CTkButton(",
        pad + '    left, text="Moving sign: J, Z, Space, Done  (press M)",',
        pad + "    command=self.start_moving_sign, height=44,",
        pad + ")",
        pad + 'self.moving_button.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="ew")',
    ]

    i = find_one(lines, 'elif char == "r":')
    pad = indent_of(lines[i])
    lines[i:i] = [pad + 'elif char == "m":', pad + "    self.start_moving_sign()"]

    i = find_one(lines, "def _on_hold(self, value):")
    lines[i:i] = METHOD.splitlines() + [""]

    i = find_one(lines, "elif time.monotonic() < self._event_until:")
    pad = indent_of(lines[i])
    lines[i:i] = [
        pad + "elif self.dynamic.capture_text():",
        pad + "    self.status_label.configure(text=self.dynamic.capture_text(), text_color=ORANGE)",
    ]
except ValueError as error:
    print("Cannot patch:", error)
    print("Nothing was changed. Send me this message.")
    raise SystemExit

shutil.copy(APP, str(APP) + ".pre_button2.bak")
APP.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Patched:", APP)