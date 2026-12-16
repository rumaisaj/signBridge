"""
SignBridge desktop app (CustomTkinter) - FAST version.

Run from the SignBridge folder:
    python -m src.gui.app_fast

Same features as src/gui/app.py. What is different:
  * MediaPipe runs ONCE per frame; the result is shared by the still-letter model and the
    moving-sign model (the old app ran it twice).
  * The camera is opened in a faster mode (MJPG 640x480, 30 fps, no frame queue).
  * Widgets are only updated when their text really changes.
  * PROFILE = True prints the speed (FPS and milliseconds per step) every 3 seconds.

Settings are at the top of the file.
"""
import time
import traceback
from pathlib import Path

import customtkinter as ctk
import cv2
import mediapipe as mp
from PIL import Image

from src.speech.speaker import Speaker
from src.text_processing.sentence_builder import SentenceBuilder
from src.webcam.dynamic_recognizer import DynamicRecognizer
from src.webcam.recognizer import StaticRecognizer

MODEL_CANDIDATES = [
    "models/static_best_model_mirror.joblib",  # left + right hand
    "models/static_best_model.joblib",         # fallback: the original model
]
CAMERA_INDEX = 0
CAMERA_FAST_MODE = True     # MJPG 640x480 30 fps. Set False if the picture looks wrong
CONFIDENCE_THRESHOLD = 0.70
HOLD_SECONDS = 1.0
VIDEO_W, VIDEO_H = 640, 480
DISPLAY_EVERY = 1           # 2 = draw every second frame (faster, a bit less smooth)
PROFILE = True              # print FPS and timing every 3 seconds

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
        self.title("SignBridge - Sign Language to Text and Speech (fast)")
        self.geometry("1180x740")
        self.minsize(1050, 680)

        # ---- logic ----
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.recognizer = StaticRecognizer(find_model())
        self.builder = SentenceBuilder(hold_seconds=HOLD_SECONDS, min_confidence=CONFIDENCE_THRESHOLD)
        self.speaker = Speaker(rate=160)
        self.dynamic = DynamicRecognizer("models/gru_dynamic.pt")
        self._event_text = ""
        self._event_until = 0.0
        self.history = []
        self.last_sentence = ""
        self._closing = False
        self._image = None          # keep a reference, otherwise Tk drops the picture
        self._last_text = None
        self._cache = {}
        self._last_progress = -1.0
        self._last_static = None    # (letter, time) of the last letter typed by the still-letter model
        self._frame_no = 0
        self._read_s = 0.0
        self._last_error = ""
        self._prof = {"t": time.perf_counter(), "n": 0, "read": 0.0, "mediapipe": 0.0,
                      "moving": 0.0, "still": 0.0, "ui": 0.0}

        self._build_ui()
        self.bind("<Key>", self._on_key)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.cap = self._open_camera()
        if not self.cap.isOpened():
            self.video_label.configure(
                text="Could not open the camera.\nChange CAMERA_INDEX to 1 in src/gui/app_fast.py",
                image=None,
            )
            return
        self.after(30, self._tick)

    def _open_camera(self):
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if cap.isOpened() and CAMERA_FAST_MODE:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            print(
                f"Camera: {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}, "
                f"asked for {cap.get(cv2.CAP_PROP_FPS):.0f} fps (fast mode: {CAMERA_FAST_MODE})"
            )
        return cap

    def _set(self, widget, **kwargs):
        """Configure a widget only when its settings really changed (saves time)."""
        key = id(widget)
        if self._cache.get(key) != kwargs:
            self._cache[key] = kwargs
            widget.configure(**kwargs)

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
        self.hold_label = ctk.CTkLabel(right, text=f"Hold time: {HOLD_SECONDS:.1f} s", anchor="w")
        self.hold_label.grid(row=10, column=0, columnspan=2, padx=24, sticky="w")
        hold = ctk.CTkSlider(right, from_=0.5, to=2.0, number_of_steps=15, command=self._on_hold)
        hold.set(HOLD_SECONDS)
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
        started = time.perf_counter()
        ok, frame = self.cap.read()
        self._read_s = time.perf_counter() - started
        if ok:
            try:
                self._process_frame(frame)
            except Exception:
                message = traceback.format_exc()
                if message != self._last_error:  # show each different error only once
                    self._last_error = message
                    print(message)
        else:
            self._set(self.status_label, text="Could not read a frame from the camera", text_color=RED)
        self.after(1, self._tick)

    def _process_frame(self, frame):
        t0 = time.perf_counter()
        mirror = bool(self.flip_switch.get())
        # MediaPipe runs ONCE, on the NOT mirrored frame (the moving-sign model was trained on this view)
        result = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t1 = time.perf_counter()

        event = self.dynamic.process(frame, result=result)
        if event:
            self._handle_dynamic(event)
        t2 = time.perf_counter()

        # still letters: the mirror is done on the landmarks, the skeleton is drawn on the frame
        letter, confidence = self.recognizer.classify(result, mirror=mirror, draw_on=frame)
        t3 = time.perf_counter()

        if self.dynamic.busy():
            self.builder.update(None, 0.0)  # a moving sign is happening: ignore the still-letter model
        else:
            before = self.builder.text
            self.builder.update(letter, confidence)
            after = self.builder.text
            if len(after) == len(before) + 1 and after.startswith(before):
                self._last_static = (after[-1].upper(), time.monotonic())
        self._update_info(letter, confidence)

        self._frame_no += 1
        if self._frame_no % DISPLAY_EVERY == 0:
            self._show_frame(cv2.flip(frame, 1) if mirror else frame)
        t4 = time.perf_counter()

        if PROFILE:
            self._profile(t1 - t0, t2 - t1, t3 - t2, t4 - t3)

    def _profile(self, mediapipe_s, moving_s, still_s, ui_s):
        p = self._prof
        p["n"] += 1
        p["read"] += self._read_s
        p["mediapipe"] += mediapipe_s
        p["moving"] += moving_s
        p["still"] += still_s
        p["ui"] += ui_s
        now = time.perf_counter()
        if now - p["t"] >= 3.0:
            n = max(p["n"], 1)
            print(
                f"FPS {p['n'] / (now - p['t']):.1f} | ms per frame: camera {p['read'] / n * 1000:.0f}, "
                f"MediaPipe {p['mediapipe'] / n * 1000:.0f}, moving-sign {p['moving'] / n * 1000:.0f}, "
                f"still-letter {p['still'] / n * 1000:.0f}, screen {p['ui'] / n * 1000:.0f}"
            )
            for key in ("n", "read", "mediapipe", "moving", "still", "ui"):
                p[key] = 0 if key == "n" else 0.0
            p["t"] = now

    def _update_info(self, letter, confidence):
        sure = letter is not None and confidence >= CONFIDENCE_THRESHOLD
        self._set(
            self.letter_label,
            text=letter if letter else "-",
            text_color=GREEN if sure else (ORANGE if letter else GRAY),
        )
        self._set(self.conf_label, text=f"{confidence * 100:.0f}% sure" if letter else "")
        progress = self.builder.progress()
        if abs(progress - self._last_progress) >= 0.02 or (progress == 0.0 and self._last_progress != 0.0):
            self._last_progress = progress
            self.progress.set(progress)
        self._refresh_sentence()

        if self.speaker.busy:
            self._set(self.status_label, text="Speaking ...", text_color=GREEN)
        elif time.monotonic() < self._event_until:
            self._set(self.status_label, text=self._event_text, text_color=GREEN)
        elif self.dynamic.capture_text():
            self._set(self.status_label, text=self.dynamic.capture_text(), text_color=ORANGE)
        elif letter is None:
            self._set(self.status_label, text="No hand detected", text_color=RED)
        else:
            self._set(self.status_label, text=self.dynamic.debug_text(), text_color=GRAY)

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
        if size != (w, h):
            frame = cv2.resize(frame, size)
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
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
        self.hands.close()
        self.recognizer.close()
        self.dynamic.close()
        self.speaker.close(timeout=3)
        self.destroy()


def main():
    app = SignBridgeApp()
    app.mainloop()


if __name__ == "__main__":
    main()