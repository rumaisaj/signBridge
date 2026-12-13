"""
One-time patch (safe to run again): connects the moving-sign model and adds the
"Moving sign" button + M key to the app.

Run from the SignBridge folder:
    python patch_app_full.py

It checks what is already in the files and adds only what is missing.
Backups: <file>.pre_button3.bak. Nothing is written unless every change fits.
"""
import shutil
from pathlib import Path

APP = Path("src/gui/app.py")
BUILDER = Path("src/text_processing/sentence_builder.py")
RECOGNIZER = Path("src/webcam/dynamic_recognizer.py")

HANDLE_DYNAMIC = '''    def _handle_dynamic(self, name):
        """A moving sign was recognized: a letter (J, Z), Space, Done or a word."""
        key = name.lower()
        if key == "idle":
            return
        shown = name.replace("_", " ")
        if key == "space":
            self.add_space()
        elif key == "done":
            self.speak_done()
        elif key == "delete":
            self.delete_last()
        elif key == "clear":
            self.clear_text()
        elif len(name) == 1:
            self.builder.add_letter(name.upper())
        else:
            self.builder.add_text(shown.upper())
        self._event_text = "Moving sign: " + shown
        self._event_until = time.monotonic() + 1.5
'''

START_METHOD = '''    def start_moving_sign(self):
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


def connect_dynamic(lines):
    i = find_one(lines, "from src.webcam.recognizer import StaticRecognizer")
    lines.insert(i + 1, "from src.webcam.dynamic_recognizer import DynamicRecognizer")

    i = find_one(lines, "self.speaker = Speaker(rate=160)")
    pad = indent_of(lines[i])
    lines[i + 1:i + 1] = [
        pad + 'self.dynamic = DynamicRecognizer("models/gru_dynamic.pt")',
        pad + 'self._event_text = ""',
        pad + "self._event_until = 0.0",
    ]

    j = find_one(lines, "frame = cv2.flip(frame, 1)")
    if lines[j - 1].strip() != "if self.flip_switch.get():":
        raise ValueError("the mirror lines in _tick are not as expected")
    pad = indent_of(lines[j - 1])
    lines.insert(j - 1, pad + "raw_frame = frame.copy()  # NOT mirrored: the moving-sign model was trained on this view")

    i = find_one(lines, "self.builder.update(letter, confidence)")
    pad = indent_of(lines[i])
    block = [
        "event = self.dynamic.process(raw_frame)",
        "if event:",
        "    self._handle_dynamic(event)",
        "if self.dynamic.busy():",
        "    self.builder.update(None, 0.0)  # a moving sign is happening: ignore the still-letter model",
        "else:",
        "    self.builder.update(letter, confidence)",
    ]
    lines[i:i + 1] = [pad + text for text in block]

    i = find_one(lines, "def _on_hold(self, value):")
    lines[i:i] = HANDLE_DYNAMIC.splitlines() + [""]

    i = find_one(lines, "elif letter is None:")
    pad = indent_of(lines[i])
    lines[i:i] = [
        pad + "elif time.monotonic() < self._event_until:",
        pad + "    self.status_label.configure(text=self._event_text, text_color=GREEN)",
    ]
    k = find_one(lines, 'self.status_label.configure(text="", text_color=GRAY)')
    lines[k] = indent_of(lines[k]) + "self.status_label.configure(text=self.dynamic.debug_text(), text_color=GRAY)"

    i = find_one(lines, "self.recognizer.close()")
    lines.insert(i + 1, indent_of(lines[i]) + "self.dynamic.close()")


def add_button(lines):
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
    lines[i:i] = START_METHOD.splitlines() + [""]

    i = find_one(lines, "elif letter is None:")
    pad = indent_of(lines[i])
    lines[i:i] = [
        pad + "elif self.dynamic.capture_text():",
        pad + "    self.status_label.configure(text=self.dynamic.capture_text(), text_color=ORANGE)",
    ]


def patch_builder(lines):
    i = find_one(lines, "# ---------- actions ----------")
    lines[i:i] = [
        "    def add_letter(self, letter):",
        '        """Add one letter from a moving sign (J or Z)."""',
        "        self.text += letter",
        "        self._candidate = self._start = self._miss_start = None",
        "",
        "    def add_text(self, text):",
        '        """Add a whole word from a moving sign (Hello, Thank You, ...)."""',
        '        if self.text and not self.text.endswith(" "):',
        '            self.text += " "',
        '        self.text += text + " "',
        "        self._candidate = self._start = self._miss_start = None",
        "",
    ]


def main():
    if not RECOGNIZER.exists() or "def begin_capture" not in RECOGNIZER.read_text(encoding="utf-8"):
        print("src/webcam/dynamic_recognizer.py is not the new button version yet.")
        print("Paste the new dynamic_recognizer.py code first (Ctrl+A, paste, Ctrl+S), then run this again.")
        return

    new_texts = {}

    app_text = APP.read_text(encoding="utf-8")
    app_lines = app_text.splitlines()
    try:
        if "DynamicRecognizer" not in app_text:
            connect_dynamic(app_lines)
            print("app.py: connecting the moving-sign model")
        else:
            print("app.py: moving-sign model already connected")
        if "start_moving_sign" not in app_text:
            add_button(app_lines)
            print("app.py: adding the Moving sign button and key M")
        else:
            print("app.py: button already there")
    except ValueError as error:
        print("Cannot patch app.py:", error)
        print("Nothing was changed. Send me this message.")
        return
    if "DynamicRecognizer" not in app_text or "start_moving_sign" not in app_text:
        new_texts[APP] = "\n".join(app_lines) + "\n"

    builder_text = BUILDER.read_text(encoding="utf-8")
    if "def add_letter" not in builder_text:
        builder_lines = builder_text.splitlines()
        try:
            patch_builder(builder_lines)
        except ValueError as error:
            print("Cannot patch sentence_builder.py:", error)
            print("Nothing was changed. Send me this message.")
            return
        new_texts[BUILDER] = "\n".join(builder_lines) + "\n"
    else:
        print("sentence_builder.py: already patched")

    if not new_texts:
        print("Nothing to do, everything is already in place.")
        return
    for path, new_text in new_texts.items():
        shutil.copy(path, str(path) + ".pre_button3.bak")
        path.write_text(new_text, encoding="utf-8")
        print("Patched:", path)
    print("Done. Now run: python main.py")


main()