"""
SignBridge desktop app (CustomTkinter).

Where to put it: src/gui/app.py
Start it with:   python main.py      (from the SignBridge folder)

Moving signs (J, Z, ...) are found automatically by a motion gate in
src/webcam/dynamic_recognizer.py. The button / key M is only a manual fallback.
If an I or D was typed just before a J or Z started, it is replaced by the J / Z.

Keys (same as the buttons):
    SPACE space | BACKSPACE delete | c clear | ENTER speak | r repeat | f flip | ESC quit
"""
import time
from pathlib import Path

import customtkinter as ctk
import cv2
from PIL import Image

from src.speech.speaker import Speaker
from src.text_processing.sentence_builder import SentenceBuilder
from src.webcam.recognizer import StaticRecognizer
from src.webcam.dynamic_recognizer import DynamicRecognizer

MODEL_CANDIDATES = [
    "models/static_best_model_mirror.joblib",  # left + right hand
    "models/static_best_model.joblib",         # fallback: the original model
]
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.70
VIDEO_W, VIDEO_H = 760, 570

# An I / D typed up to this many seconds BEFORE a J / Z movement started is replaced by the J / Z
REPLACE_WINDOW = 1.5
REPLACE_PAIRS = {"J": "I", "Z": "D"}

GREEN = "#2fbf5b"
ORANGE = "#f0a030"
RED = "#e05050"
GRAY = "gray60"


def find_model():
    for path in MODEL_CANDIDATES:
        if Path(path).exists():
            return path
    print("No model found. Looked for:", ", ".join(MODEL_CANDIDATES))
    raise SystemExit


class SignBridgeApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.title("SignBridge - Sign Language to Text and Speech")
        self.geometry("1260x780")
        self.minsize(1100, 700)

        # ---- logic ----
        self.recognizer = StaticRecognizer(find_model())
        self.builder = SentenceBuilder(hold_seconds=1.0, min_confidence=CONFIDENCE_THRESHOLD)
        self.speaker = Speaker(rate=160)
        self.dynamic = DynamicRecognizer("models/gru_dynamic.pt")
        self._event_text = ""
        self._event_until = 0.0
        self.history = []
        self.last_sentence = ""
        self._closing = False
        self._image = None          # keep a reference, otherwise Tk drops the picture
        self._last_text = None
        self._last_letter = object()
        self._last_static = None    # (letter, time) of the last letter typed by the still-letter model

        self._build_ui()
        self.bind("<Key>", self._on_key)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.video_label.configure(
                text=f"Could not open the camera.\nChange CAMERA_INDEX to 1 in src/gui/app.py",
                image=None,
            )
            return
        self.after(30, self._tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # left: camera
        left = ctk.CTkFrame(self)
        left.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)
        self.video_label = ctk.CTkLabel(left, text="Starting camera ...", width=VIDEO_W, height=VIDEO_H)
        self.video_label.grid(row=0, column=0, padx=10, pady=(10, 4), sticky="nsew")
        self.status_label = ctk.CTkLabel(left, text="", text_color=GRAY, font=ctk.CTkFont(size=15))
        self.status_label.grid(row=1, column=0, pady=(0, 10))
        self.moving_button = ctk.CTkButton(
            left, text="Manual moving sign (J, Z, Space, Done)  (press M)",
            command=self.start_moving_sign, height=44,
        )
        self.moving_button.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="ew")

        # right: controls
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        right.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(right, text="SignBridge", font=ctk.CTkFont(size=26, weight="bold")).grid(
            row=0, column=0, columnspan=2, pady=(14, 0)
        )
        ctk.CTkLabel(right, text="Alphabet mode", text_color=GRAY).grid(row=1, column=0, columnspan=2)

        self.letter_label = ctk.CTkLabel(right, text="-", font=ctk.CTkFont(size=96, weight="bold"))
        self.letter_label.grid(row=2, column=0, columnspan=2, pady=(6, 0))
        self.conf_label = ctk.CTkLabel(right, text="", text_color=GRAY)
        self.conf_label.grid(row=3, column=0, columnspan=2)
        self.progress = ctk.CTkProgressBar(right, height=14)
        self.progress.set(0)
        self.progress.grid(row=4, column=0, columnspan=2, padx=24, pady=(4, 10), sticky="ew")

        ctk.CTkLabel(right, text="Sentence", anchor="w", text_color=GRAY).grid(
            row=5, column=0, columnspan=2, padx=24, sticky="w"
        )
        box = ctk.CTkFrame(right, height=110)
        box.grid(row=6, column=0, columnspan=2, padx=24, pady=(2, 10), sticky="ew")
        box.grid_propagate(False)
        self.sentence_label = ctk.CTkLabel(
            box, text="", font=ctk.CTkFont(size=28, weight="bold"),
            wraplength=380, justify="left", anchor="nw",
        )
        self.sentence_label.pack(fill="both", expand=True, padx=10, pady=8)

        buttons = [
            ("Space", self.add_space, 0, 0),
            ("Delete", self.delete_last, 0, 1),
            ("Clear", self.clear_text, 1, 0),
            ("Repeat", self.repeat_last, 1, 1),
        ]
        for text, command, r, c in buttons:
            ctk.CTkButton(right, text=text, command=command, height=38).grid(
                row=7 + r, column=c, padx=(24 if c == 0 else 6, 6 if c == 0 else 24), pady=4, sticky="ew"
            )
        ctk.CTkButton(
            right, text="Speak (Done)", command=self.speak_done, height=48,
            font=ctk.CTkFont(size=18, weight="bold"), fg_color=GREEN, hover_color="#26a04b",
        ).grid(row=9, column=0, columnspan=2, padx=24, pady=(8, 10), sticky="ew")

        # settings
        self.hold_label = ctk.CTkLabel(right, text="Hold time: 1.0 s", anchor="w")
        self.hold_label.grid(row=10, column=0, columnspan=2, padx=24, sticky="w")
        hold = ctk.CTkSlider(right, from_=0.5, to=2.0, number_of_steps=15, command=self._on_hold)
        hold.set(1.0)
        hold.grid(row=11, column=0, columnspan=2, padx=24, sticky="ew")

        self.speed_label = ctk.CTkLabel(right, text="Speech speed: 160", anchor="w")
        self.speed_label.grid(row=12, column=0, columnspan=2, padx=24, pady=(6, 0), sticky="w")
        speed = ctk.CTkSlider(right, from_=100, to=220, number_of_steps=12, command=self._on_speed)
        speed.set(160)
        speed.grid(row=13, column=0, columnspan=2, padx=24, sticky="ew")

        self.flip_switch = ctk.CTkSwitch(right, text="Mirror camera view")
        self.flip_switch.select()
        self.flip_switch.grid(row=14, column=0, columnspan=2, padx=24, pady=(10, 4), sticky="w")

        self.history_label = ctk.CTkLabel(right, text="", text_color=GRAY, anchor="w", justify="left", wraplength=380)
        self.history_label.grid(row=15, column=0, columnspan=2, padx=24, pady=(4, 0), sticky="w")
        ctk.CTkLabel(
            right,
            text="SPACE space | BACKSPACE delete | c clear | ENTER speak | r repeat | f mirror | ESC quit",
            text_color=GRAY, font=ctk.CTkFont(size=11), wraplength=400,
        ).grid(row=16, column=0, columnspan=2, padx=16, pady=(10, 12))
        self._refresh_sentence(force=True)

    # ------------------------------------------------------------ actions
    def add_space(self):
        self.builder.add_space()

    def delete_last(self):
        self.builder.delete()

    def clear_text(self):
        self.builder.clear()

    def speak_done(self):
        sentence = self.builder.done()
        if not sentence:
            return
        self.last_sentence = sentence
        self.history = (self.history + [sentence])[-3:]
        self.history_label.configure(text="Earlier:  " + "   |   ".join(reversed(self.history)))
        self.speaker.speak(sentence.lower())  # lower case is read more naturally

    def repeat_last(self):
        if self.last_sentence:
            self.speaker.speak(self.last_sentence.lower())

    def _handle_dynamic(self, name):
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
            letter = name.upper()
            prev = self._last_static
            wrong = REPLACE_PAIRS.get(letter)
            if (
                wrong and prev and prev[0] == wrong
                and prev[1] >= self.dynamic.last_clip_start - REPLACE_WINDOW
                and self.builder.text.endswith(wrong)
            ):
                self.builder.delete()  # the I / D typed while starting J / Z was wrong
            self._last_static = None
            self.builder.add_letter(letter)
        else:
            self.builder.add_text(shown.upper())
        self._event_text = "Moving sign: " + shown
        self._event_until = time.monotonic() + 1.5

    def start_moving_sign(self):
        """Manual fallback (button or key M): record one moving sign. Normally not needed."""
        if self.dynamic.available:
            self.dynamic.begin_capture()

    def _on_hold(self, value):
        self.builder.hold_seconds = float(value)
        self.hold_label.configure(text=f"Hold time: {float(value):.1f} s")

    def _on_speed(self, value):
        self.speaker.rate = int(value)
        self.speed_label.configure(text=f"Speech speed: {int(value)}")

    def _on_key(self, event):
        key = event.keysym
        char = key.lower() if len(key) == 1 else key
        if key == "space":
            self.add_space()
        elif key == "BackSpace":
            self.delete_last()
        elif key == "Return":
            self.speak_done()
        elif key == "Escape":
            self._on_close()
        elif char == "c":
            self.clear_text()
        elif char == "m":
            self.start_moving_sign()
        elif char == "r":
            self.repeat_last()
        elif char == "f":
            if self.flip_switch.get():
                self.flip_switch.deselect()
            else:
                self.flip_switch.select()

    # ------------------------------------------------------------ main loop
    def _tick(self):
        if self._closing:
            return
        ok, frame = self.cap.read()
        if ok:
            raw_frame = frame.copy()  # NOT mirrored: the moving-sign model was trained on this view
            if self.flip_switch.get():
                frame = cv2.flip(frame, 1)
            letter, confidence = self.recognizer.process(frame)
            event = self.dynamic.process(raw_frame)
            if event:
                self._handle_dynamic(event)
            if self.dynamic.busy():
                self.builder.update(None, 0.0)  # a moving sign is happening: ignore the still-letter model
            else:
                before = self.builder.text
                self.builder.update(letter, confidence)
                after = self.builder.text
                if len(after) == len(before) + 1 and after.startswith(before):
                    self._last_static = (after[-1].upper(), time.monotonic())
            self._update_info(letter, confidence)
            self._show_frame(frame)
        else:
            self.status_label.configure(text="Could not read a frame from the camera", text_color=RED)
        self.after(10, self._tick)

    def _update_info(self, letter, confidence):
        sure = letter is not None and confidence >= CONFIDENCE_THRESHOLD
        key = (letter, sure)
        if key != self._last_letter:  # only touch the widgets when something changed
            self._last_letter = key
            self.letter_label.configure(
                text=letter if letter else "-", text_color=GREEN if sure else (ORANGE if letter else GRAY)
            )
        self.conf_label.configure(text=f"{confidence * 100:.0f}% sure" if letter else "")
        self.progress.set(self.builder.progress())
        self._refresh_sentence()

        if self.speaker.busy:
            self.status_label.configure(text="Speaking ...", text_color=GREEN)
        elif time.monotonic() < self._event_until:
            self.status_label.configure(text=self._event_text, text_color=GREEN)
        elif self.dynamic.capture_text():
            self.status_label.configure(text=self.dynamic.capture_text(), text_color=ORANGE)
        elif letter is None:
            self.status_label.configure(text="No hand detected", text_color=RED)
        else:
            self.status_label.configure(text=self.dynamic.debug_text(), text_color=GRAY)

    def _refresh_sentence(self, force=False):
        text = self.builder.text
        if text == self._last_text and not force:
            return
        self._last_text = text
        if text:
            self.sentence_label.configure(text=text + "_", text_color="white")
        else:
            self.sentence_label.configure(text="Sign a letter and hold it ...", text_color=GRAY)

    def _show_frame(self, frame):
        h, w = frame.shape[:2]
        scale = min(VIDEO_W / w, VIDEO_H / h)
        size = (int(w * scale), int(h * scale))
        rgb = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB)
        picture = Image.fromarray(rgb)
        self._image = ctk.CTkImage(light_image=picture, dark_image=picture, size=size)
        self.video_label.configure(image=self._image, text="")

    # ------------------------------------------------------------- closing
    def _on_close(self):
        if self._closing:
            return
        self._closing = True
        try:
            self.cap.release()
        except Exception:
            pass
        self.recognizer.close()
        self.dynamic.close()
        self.speaker.close(timeout=3)
        self.destroy()


def main():
    app = SignBridgeApp()
    app.mainloop()


if __name__ == "__main__":
    main()