"""
SignBridge desktop app (CustomTkinter) - ONE MODE, "Caption" layout.

Where to put it: src/gui/app_single.py
Run from the project folder:
    python -m src.gui.app_single

No Alphabet / Words toggle. The hand decides (same logic as app_fast.py):
  * hand still  -> still-letter model (hold a letter ~1 s to type it)
  * hand moving -> motion gate -> GRU (words, J, Z, Space, Done ...)
Words get a space after them, spelled letters join together (MARYAM).

The "Backspace" sign (a still sign of the letter model) works like the Backspace key:
it deletes the last letter, and again and again while the sign is kept. Its name is never typed.

The "Text -> Sign" button (top) shows the other direction in the same window: type a sentence
(or use the one you signed) and it is played as signs and spoken. Recognition is paused there.
It uses src/webcam/sign_player.py and works without a camera. ESC goes back to the camera.

The "Teach sign" button (top) teaches the app a NEW moving sign on the spot, no retraining: type a
name, press Start, do the sign 5 times. It is checked against all known signs, saved in
datasets/taught_signs and recognised from then on (and played in Text -> Sign). While teaching,
do a sign to test what was taught. Uses src/webcam/custom_signs.py. ESC goes back to the camera.

The camera has a HUD on top (letter / word tile + bar) and a chip that always says
what the app is doing right now, so the big letter no longer flickers while a word is signed.

Settings are at the top of the file.
"""
import threading
import time
import traceback
from pathlib import Path

import customtkinter as ctk
import cv2
import mediapipe as mp
from PIL import Image

from src.speech.speaker import Speaker
from src.text_processing.sentence_builder import SentenceBuilder
from src.webcam.custom_signs import CustomSigns, SAMPLES_NEEDED
from src.webcam.dynamic_recognizer import DynamicRecognizer
from src.webcam.recognizer import StaticRecognizer
from src.webcam.sign_player import FPS as SIGN_FPS, SignLibrary, draw as draw_sign, timeline
from src.webcam.skeleton_view import BodyTracker, Tracked, hands_from_result, render_neon

MODEL_CANDIDATES = [
    "models/static_best_model_mirror.joblib",  # left + right hand
    "models/static_best_model.joblib",         # fallback: the original model
]
CAMERA_INDEX = 0
CAMERA_FAST_MODE = True     # MJPG 640x480 30 fps. Set False if the picture looks wrong
CONFIDENCE_THRESHOLD = 0.70  # still letters
WORD_MIN_CONFIDENCE = 0.90   # moving signs (words, J, Z): below this nothing is typed
HOLD_SECONDS = 1.0
AUTO_SPACE_SECONDS = 0       # spelled letters, then this long nothing -> space (e.g. 4.0). 0 = off
VIDEO_W, VIDEO_H = 480, 360  # same size as app_fast.py (bigger = slower). 560, 420 looks bigger
MAX_VIDEO_FPS = 25
PROFILE = False              # True: print FPS and timing every 3 seconds in the terminal
BODY_FPS = 8                 # neon view: how often body + face are updated (hands are always live).
                             # If the hand FPS drops when the neon view is on, lower this (e.g. 5)

# An I / D typed up to this many seconds BEFORE a J / Z movement started is replaced by the J / Z
REPLACE_WINDOW = 1.5
REPLACE_PAIRS = {"J": "I", "Z": "D"}
ACTIONS = {"space", "done", "delete", "clear"}
BACKSPACE_LABEL = "Backspace"   # static sign (label of the static model): deletes the last letter
BACKSPACE_REPEAT = 0.6          # keep showing it: one more letter is deleted every 0.6 s
LETTER_UNLOCK_SECONDS = 0.4     # after a non-Idle moving clip, hand must leave frame this long before letters type

# ---- look (colours + fonts of the "Caption" design) ----
BG = "#0a0f24"
CARD = "#111836"
CAM_BG = "#05081a"
HUD_BG = "#0a0f24"
BORDER = "#1d2748"
BTN_BORDER = "#2b3865"
TEXT = "#e6ebff"
MUTED = "#b8c2e8"
TEAL = "#2dd4bf"
AMBER = "#f5a524"
PINK = "#ff7a9c"
GREEN = "#3ecf8e"
RED = "#e05050"
DARK = "#05081a"
FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"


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
        self.geometry("1100x720")
        self.minsize(1040, 700)
        self.configure(fg_color=BG)

        # ---- logic ----
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.recognizer = StaticRecognizer(find_model())
        self.builder = SentenceBuilder(hold_seconds=HOLD_SECONDS, min_confidence=CONFIDENCE_THRESHOLD)
        self.speaker = Speaker(rate=160)
        self.dynamic = DynamicRecognizer("models/gru_dynamic.pt", min_confidence=WORD_MIN_CONFIDENCE)
        self.custom = CustomSigns()  # signs taught on the spot (Teach sign)
        if hasattr(DynamicRecognizer, "reset"):
            self.dynamic.custom_matcher = self.custom.match
        else:
            print("WARNING: src/webcam/dynamic_recognizer.py is the OLD version. Taught signs will not be recognised.")
        self._event_text = ""
        self._event_until = 0.0
        self._event_kind = "word"   # word | letter | action
        self._event_name = ""
        self._event_conf = 0.0
        self._flash_until = 0.0     # "letter confirmed" flash
        self._text_changed_at = time.monotonic()
        self.history = []
        self.last_sentence = ""
        self._closing = False
        self._image = None          # keep a reference, otherwise Tk drops the picture
        self._last_text = None
        self._cache = {}
        self._last_bar = -1.0
        self._last_chip = None
        self._last_apply = 0.0      # the side widgets are redrawn at most ~12 times per second
        self._last_static = None    # (letter, time) of the last letter typed by the still-letter model
        self._bs_next = None        # Backspace sign: when the next letter is deleted (None = sign not shown)
        self._bs_seen = 0.0
        self._bs_span = 1.0
        self._last_error = ""
        self._last_clip_seq = 0
        self._letter_locked = False
        self._no_hand_since = None
        self._fps_t = time.perf_counter()
        self._fps_n = 0
        self._prof = {"t": time.perf_counter(), "n": 0, "shown": 0,
                      "mediapipe": 0.0, "logic": 0.0, "ui": 0.0}
        # threads: capture -> MediaPipe -> this (main) thread
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._threads = []
        self._latest = None         # newest camera frame: (frame, time, number)
        self._latest_no = 0
        self._shown_no = 0
        self._last_show = 0.0
        self._out = None            # newest MediaPipe result: (frame, result, time, seconds, number)
        self._out_no = 0
        self._done_no = 0
        self._last_result = None
        self._cam_fail = False
        self._skeleton_on = False   # False = camera view, True = neon skeleton view
        self._body = None           # newest body + face result (neon view only)
        self._text_mode = False     # True = Text -> Sign, False = Sign -> Text
        self._library = None        # sign recordings, loaded the first time Text -> Sign is opened
        self._play = iter(())
        self._sign_hands = None
        self._next_sign_frame = 0.0
        self._ignore_until = 0.0    # after coming back: nothing is typed for a moment
        self._sign_mirror_shown = None  # Text -> Sign: mirror state of the picture on the screen
        self._teach_mode = False    # True = Teach sign
        self._teach_name = None     # name being taught (None = not collecting samples)
        self._teach_clips = []
        self._teach_armed_at = 0.0  # a clip that started before this time is ignored (the hand is still coming back)
        self._draw = mp.solutions.drawing_utils
        self._connections = mp.solutions.hands.HAND_CONNECTIONS

        self._build_ui()
        self.bind("<Key>", self._on_key)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.cap = self._open_camera()
        if self.cap.isOpened():
            for target in (self._capture_loop, self._mediapipe_loop, self._body_loop):
                thread = threading.Thread(target=target, daemon=True)
                thread.start()
                self._threads.append(thread)
        else:
            self._show_no_camera()
        self.after(30, self._tick)  # runs without a camera too, for Text -> Sign

    def _open_camera(self):
        cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)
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
    def _font(self, family, size, bold=False):
        return ctk.CTkFont(family=family, size=size, weight="bold" if bold else "normal")

    def _card(self, master, **kwargs):
        return ctk.CTkFrame(master, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER, **kwargs)

    def _caption(self, master, text):
        return ctk.CTkLabel(master, text=text, text_color="#8e9acb", font=self._font(FONT_MONO, 12, True), anchor="w")

    def _build_ui(self):
        self.font_tile_letter = self._font(FONT_MONO, 52, True)
        self.font_tile_word = self._font(FONT_UI, 28, True)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0, minsize=380)
        self.grid_rowconfigure(0, weight=1)

        # ================= left: camera + sentence =================
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(2, weight=1)

        # view toggle: Camera  [slide]  Neon skeleton
        header = ctk.CTkFrame(left, fg_color="transparent")
        header.grid(row=0, column=0, pady=(0, 8), sticky="w")
        self.view_cam_label = ctk.CTkLabel(header, text="Camera", text_color=TEXT, font=self._font(FONT_UI, 14, True))
        self.view_cam_label.grid(row=0, column=0, padx=(2, 8))
        self.view_switch = ctk.CTkSwitch(
            header, text="", width=48, switch_width=44, switch_height=22,
            command=self._on_view_switch, progress_color=TEAL,
        )
        self.view_switch.grid(row=0, column=1)
        self.view_neon_label = ctk.CTkLabel(header, text="Neon skeleton", text_color=MUTED, font=self._font(FONT_UI, 14, True))
        self.view_neon_label.grid(row=0, column=2, padx=(2, 0))
        self.mode_button = ctk.CTkButton(
            header, text="Text \u2192 Sign", command=self.toggle_text_mode, width=150, height=32,
            corner_radius=10, fg_color=TEAL, hover_color="#22b3a1", text_color=DARK,
            font=self._font(FONT_UI, 14, True),
        )
        self.mode_button.grid(row=0, column=3, padx=(24, 0))
        self.teach_button = ctk.CTkButton(
            header, text="Teach sign", command=self.toggle_teach_mode, width=130, height=32,
            corner_radius=10, fg_color="transparent", hover_color=BORDER, border_width=1, border_color=TEAL,
            text_color=TEAL, font=self._font(FONT_UI, 14, True),
        )
        self.teach_button.grid(row=0, column=4, padx=(10, 0))

        self.cam = ctk.CTkFrame(left, fg_color=CAM_BG, corner_radius=16, border_width=3, border_color=BORDER)
        self.cam.grid(row=1, column=0, sticky="ew")
        self.video_label = ctk.CTkLabel(
            self.cam, text="Starting camera ...", width=VIDEO_W, height=VIDEO_H,
            fg_color=CAM_BG, text_color=MUTED,
        )
        self.video_label.pack(padx=6, pady=6)

        # chip (top right), FPS (top left), HUD (bottom left): placed on top of the camera
        self.chip = ctk.CTkLabel(
            self.cam, text="  STARTING  ", height=30, corner_radius=15,
            fg_color=BORDER, text_color=MUTED, font=self._font(FONT_UI, 13, True),
        )
        self.chip.place(relx=1.0, x=-22, y=20, anchor="ne")
        self.fps_label = ctk.CTkLabel(
            self.cam, text="Hand FPS -", height=26, corner_radius=8,
            fg_color=HUD_BG, text_color=MUTED, font=self._font(FONT_MONO, 12),
        )
        self.fps_label.place(x=22, y=20, anchor="nw")

        self.hud = ctk.CTkFrame(self.cam, fg_color=HUD_BG, corner_radius=14)
        self.hud.place(x=22, rely=1.0, y=-22, anchor="sw")
        self.tile = ctk.CTkLabel(
            self.hud, text="-", width=84, height=84, corner_radius=12,
            fg_color=BORDER, text_color=MUTED, font=self.font_tile_letter,
        )
        self.tile.grid(row=0, column=0, rowspan=2, padx=10, pady=10)
        self.hud_sub = ctk.CTkLabel(
            self.hud, text="", width=210, anchor="w", text_color=MUTED, font=self._font(FONT_UI, 13),
        )
        self.hud_sub.grid(row=0, column=1, padx=(0, 16), pady=(24, 2), sticky="sw")
        self.hud_bar = ctk.CTkProgressBar(self.hud, width=210, height=10, fg_color=BORDER, progress_color=TEAL)
        self.hud_bar.set(0)
        self.hud_bar.grid(row=1, column=1, padx=(0, 16), pady=(2, 24), sticky="nw")

        sentence_card = self._card(left)
        self.sentence_card = sentence_card
        sentence_card.grid(row=2, column=0, pady=(14, 0), sticky="nsew")
        sentence_card.grid_columnconfigure(0, weight=1)
        sentence_card.grid_rowconfigure(1, weight=1)
        self._caption(sentence_card, "SENTENCE").grid(row=0, column=0, padx=20, pady=(14, 0), sticky="w")
        self.sentence_box = ctk.CTkTextbox(
            sentence_card, height=80, wrap="word", font=self._font(FONT_MONO, 30, True),
            fg_color=CARD, text_color="white", border_width=0, activate_scrollbars=True,
            scrollbar_button_color=BORDER, scrollbar_button_hover_color=BTN_BORDER,
        )
        self.sentence_box.grid(row=1, column=0, padx=(20, 12), pady=(4, 6), sticky="nsew")
        self.sentence_box.configure(state="disabled")
        self.sentence_box.bind("<FocusIn>", lambda event: self.focus_set())  # keys keep going to the app

        buttons = ctk.CTkFrame(sentence_card, fg_color="transparent")
        buttons.grid(row=2, column=0, padx=16, pady=(0, 16), sticky="ew")
        buttons.grid_columnconfigure(4, weight=1)
        buttons.grid_columnconfigure(6, weight=1)
        for col, (text, command, width) in enumerate(
            [
                ("Space", self.add_space, 70), ("Delete", self.delete_last, 70),
                ("Clear", self.clear_text, 62), ("Repeat", self.repeat_last, 74),
                ("\u25c0", self.cursor_left, 40), ("\u25b6", self.cursor_right, 40),
            ]
        ):
            ctk.CTkButton(
                buttons, text=text, command=command, width=width, height=44, corner_radius=10,
                fg_color="transparent", hover_color=BORDER, border_width=1, border_color=BTN_BORDER,
                text_color=TEXT, font=self._font(FONT_UI, 14),
            ).grid(row=0, column=col, padx=(0, 8))
        ctk.CTkButton(
            buttons, text="Speak", command=self.speak_done, width=110, height=44, corner_radius=10,
            fg_color=PINK, hover_color="#e8688a", text_color=DARK, font=self._font(FONT_UI, 15, True),
        ).grid(row=0, column=7, sticky="e")

        # Text -> Sign card: takes the place of the sentence card
        self.text_card = self._card(left)
        self.text_card.grid(row=2, column=0, pady=(14, 0), sticky="nsew")
        self.text_card.grid_columnconfigure(0, weight=1)
        self._caption(self.text_card, "TEXT TO SIGN").grid(row=0, column=0, padx=20, pady=(14, 0), sticky="w")
        self.text_entry = ctk.CTkEntry(
            self.text_card, height=44, corner_radius=10, font=self._font(FONT_MONO, 18),
            fg_color=CAM_BG, border_color=BTN_BORDER, text_color="white",
            placeholder_text="Type here, then press Enter ...",
        )
        self.text_entry.grid(row=1, column=0, padx=16, pady=(6, 4), sticky="ew")
        self.text_entry.bind("<Return>", self._on_entry_return)
        self.sign_caption = ctk.CTkLabel(
            self.text_card, text="", text_color=TEAL, font=self._font(FONT_MONO, 24, True),
        )
        self.sign_caption.grid(row=2, column=0, padx=20, sticky="w")
        self.sign_note = ctk.CTkLabel(
            self.text_card, text="", text_color=AMBER, font=self._font(FONT_UI, 12),
            wraplength=560, justify="left",
        )
        self.sign_note.grid(row=3, column=0, padx=20, sticky="w")

        row = ctk.CTkFrame(self.text_card, fg_color="transparent")
        row.grid(row=4, column=0, padx=16, pady=(4, 16), sticky="ew")
        row.grid_columnconfigure(2, weight=1)
        ctk.CTkButton(
            row, text="Play", command=self.play_text, width=110, height=44, corner_radius=10,
            fg_color=PINK, hover_color="#e8688a", text_color=DARK, font=self._font(FONT_UI, 15, True),
        ).grid(row=0, column=0, padx=(0, 8))
        ctk.CTkButton(
            row, text="Use signed sentence", command=self.play_signed, width=170, height=44, corner_radius=10,
            fg_color="transparent", hover_color=BORDER, border_width=1, border_color=BTN_BORDER,
            text_color=TEXT, font=self._font(FONT_UI, 14),
        ).grid(row=0, column=1)
        self.sign_mirror = ctk.CTkSwitch(row, text="Mirror sign", text_color=MUTED,
                                         progress_color=TEAL, font=self._font(FONT_UI, 13))
        self.sign_mirror.grid(row=0, column=3, sticky="e")
        self.text_card.grid_remove()

        # Teach sign card: takes the place of the sentence card
        self.teach_card = self._card(left)
        self.teach_card.grid(row=2, column=0, pady=(14, 0), sticky="nsew")
        self.teach_card.grid_columnconfigure(0, weight=1)
        self._caption(self.teach_card, "TEACH A NEW SIGN").grid(row=0, column=0, padx=20, pady=(14, 0), sticky="w")
        name_row = ctk.CTkFrame(self.teach_card, fg_color="transparent")
        name_row.grid(row=1, column=0, padx=16, pady=(6, 4), sticky="ew")
        name_row.grid_columnconfigure(0, weight=1)
        self.teach_entry = ctk.CTkEntry(
            name_row, height=44, corner_radius=10, font=self._font(FONT_MONO, 18),
            fg_color=CAM_BG, border_color=BTN_BORDER, text_color="white",
            placeholder_text="Name of the new sign, e.g. Pizza",
        )
        self.teach_entry.grid(row=0, column=0, padx=(0, 8), sticky="ew")
        self.teach_entry.bind("<Return>", self._on_teach_return)
        ctk.CTkButton(
            name_row, text="Start", command=self.teach_start, width=110, height=44, corner_radius=10,
            fg_color=PINK, hover_color="#e8688a", text_color=DARK, font=self._font(FONT_UI, 15, True),
        ).grid(row=0, column=1)
        self.teach_status = ctk.CTkLabel(
            self.teach_card, text="", text_color=TEAL, font=self._font(FONT_UI, 18, True),
            wraplength=560, justify="left", anchor="w",
        )
        self.teach_status.grid(row=2, column=0, padx=20, sticky="w")
        self.teach_note = ctk.CTkLabel(
            self.teach_card, text="", text_color=MUTED, font=self._font(FONT_UI, 12),
            wraplength=560, justify="left", anchor="w",
        )
        self.teach_note.grid(row=3, column=0, padx=20, sticky="w")
        teach_row = ctk.CTkFrame(self.teach_card, fg_color="transparent")
        teach_row.grid(row=4, column=0, padx=16, pady=(4, 16), sticky="ew")
        teach_row.grid_columnconfigure(2, weight=1)
        for col, (text, command, width) in enumerate([("Undo last", self.teach_undo, 100), ("Cancel", self.teach_cancel, 90)]):
            ctk.CTkButton(
                teach_row, text=text, command=command, width=width, height=40, corner_radius=10,
                fg_color="transparent", hover_color=BORDER, border_width=1, border_color=BTN_BORDER,
                text_color=TEXT, font=self._font(FONT_UI, 14),
            ).grid(row=0, column=col, padx=(0, 8))
        self.taught_menu = ctk.CTkOptionMenu(
            teach_row, values=["(none yet)"], width=150, height=40, fg_color=CAM_BG,
            button_color=BORDER, button_hover_color=BTN_BORDER, text_color=TEXT,
        )
        self.taught_menu.grid(row=0, column=3, padx=(0, 8))
        ctk.CTkButton(
            teach_row, text="Delete sign", command=self.teach_delete, width=110, height=40, corner_radius=10,
            fg_color="transparent", hover_color=BORDER, border_width=1, border_color=RED,
            text_color=RED, font=self._font(FONT_UI, 14),
        ).grid(row=0, column=4)
        self.teach_card.grid_remove()

        # ================= right: what is happening, models, settings =================
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)

        state = self._card(right)
        state.grid(row=0, column=0, sticky="ew")
        self._caption(state, "WHAT IS HAPPENING").grid(row=0, column=0, padx=18, pady=(14, 0), sticky="w")
        self.title_label = ctk.CTkLabel(
            state, text="", font=self._font(FONT_UI, 21, True), text_color="white", anchor="w",
        )
        self.title_label.grid(row=1, column=0, padx=18, pady=(6, 0), sticky="w")
        self.body_label = ctk.CTkLabel(
            state, text="", font=self._font(FONT_UI, 13), text_color=MUTED,
            wraplength=330, justify="left", anchor="w", height=56,
        )
        self.body_label.grid(row=2, column=0, padx=18, pady=(4, 14), sticky="w")

        models = self._card(right)
        models.grid(row=1, column=0, pady=(14, 0), sticky="ew")
        models.grid_columnconfigure(0, weight=1)
        self._caption(models, "TWO MODELS, ONE MODE").grid(row=0, column=0, padx=18, pady=(14, 6), sticky="w")
        self.row_still = ctk.CTkFrame(models, fg_color="transparent", corner_radius=12, border_width=2, border_color=BORDER)
        self.row_still.grid(row=1, column=0, padx=14, pady=(0, 8), sticky="ew")
        ctk.CTkLabel(self.row_still, text="Hand still", font=self._font(FONT_UI, 14, True), text_color="white", anchor="w").pack(
            padx=12, pady=(8, 0), anchor="w")
        ctk.CTkLabel(self.row_still, text="Letter model A-Y, hold about 1 s", font=self._font(FONT_UI, 12),
                     text_color=MUTED, anchor="w").pack(padx=12, pady=(0, 8), anchor="w")
        self.row_move = ctk.CTkFrame(models, fg_color="transparent", corner_radius=12, border_width=2, border_color=BORDER)
        self.row_move.grid(row=2, column=0, padx=14, pady=(0, 14), sticky="ew")
        ctk.CTkLabel(self.row_move, text="Hand moving", font=self._font(FONT_UI, 14, True), text_color="white", anchor="w").pack(
            padx=12, pady=(8, 0), anchor="w")
        ctk.CTkLabel(self.row_move, text="Word model (GRU): words, J, Z", font=self._font(FONT_UI, 12),
                     text_color=MUTED, anchor="w").pack(padx=12, pady=(0, 8), anchor="w")

        settings = self._card(right)
        settings.grid(row=2, column=0, pady=(14, 0), sticky="ew")
        settings.grid_columnconfigure(0, weight=1)
        self._caption(settings, "SETTINGS").grid(row=0, column=0, padx=18, pady=(14, 4), sticky="w")

        self.hold_label = ctk.CTkLabel(settings, text=f"Letter hold time: {HOLD_SECONDS:.1f} s", anchor="w",
                                       text_color=MUTED, font=self._font(FONT_UI, 13))
        self.hold_label.grid(row=1, column=0, padx=18, sticky="w")
        hold = ctk.CTkSlider(settings, from_=0.5, to=2.0, number_of_steps=15, command=self._on_hold,
                             progress_color=TEAL, button_color=TEAL, button_hover_color=TEAL)
        hold.set(HOLD_SECONDS)
        hold.grid(row=2, column=0, padx=18, pady=(2, 6), sticky="ew")

        self.move_label = ctk.CTkLabel(settings, text=f"Motion sensitivity: {self.dynamic.move_threshold:.2f}",
                                       anchor="w", text_color=MUTED, font=self._font(FONT_UI, 13))
        self.move_label.grid(row=3, column=0, padx=18, sticky="w")
        move = ctk.CTkSlider(settings, from_=0.03, to=0.15, number_of_steps=12, command=self._on_move,
                             progress_color=TEAL, button_color=TEAL, button_hover_color=TEAL)
        move.set(self.dynamic.move_threshold)
        move.grid(row=4, column=0, padx=18, pady=(2, 6), sticky="ew")

        self.speed_label = ctk.CTkLabel(settings, text="Speech speed: 160", anchor="w",
                                        text_color=MUTED, font=self._font(FONT_UI, 13))
        self.speed_label.grid(row=5, column=0, padx=18, sticky="w")
        speed = ctk.CTkSlider(settings, from_=100, to=220, number_of_steps=12, command=self._on_speed,
                              progress_color=TEAL, button_color=TEAL, button_hover_color=TEAL)
        speed.set(160)
        speed.grid(row=6, column=0, padx=18, pady=(2, 6), sticky="ew")

        self.flip_switch = ctk.CTkSwitch(settings, text="Mirror camera view", text_color=MUTED,
                                         progress_color=TEAL, font=self._font(FONT_UI, 13))
        self.flip_switch.select()
        self.flip_switch.grid(row=7, column=0, padx=18, pady=(4, 14), sticky="w")

        self.status_label = ctk.CTkLabel(
            right, text="", text_color=MUTED, font=self._font(FONT_UI, 12), wraplength=360, justify="left", anchor="w",
        )
        self.status_label.grid(row=3, column=0, pady=(12, 0), sticky="w")
        self.history_label = ctk.CTkLabel(
            right, text="", text_color="#8e9acb", font=self._font(FONT_UI, 12), wraplength=360, justify="left", anchor="w",
        )
        self.history_label.grid(row=4, column=0, pady=(6, 0), sticky="w")
        ctk.CTkLabel(
            right,
            text="SPACE space | BACKSPACE delete | LEFT/RIGHT move cursor | HOME/END | c clear | ENTER speak | r repeat | f mirror | v neon view | m manual sign | ESC quit (in Text to Sign / Teach sign: back to camera)",
            text_color="#8e9acb", font=self._font(FONT_UI, 11), wraplength=360, justify="left", anchor="w",
        ).grid(row=5, column=0, pady=(8, 0), sticky="w")
        self._refresh_sentence(force=True)

    # ------------------------------------------------------------ actions
    def add_space(self):
        self.builder.add_space()

    def delete_last(self):
        self.builder.delete()

    def clear_text(self):
        self.builder.clear()

    def cursor_left(self):
        self.builder.move_left()

    def cursor_right(self):
        self.builder.move_right()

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

    # ------------------------------------------------------------ Text -> Sign
    def toggle_text_mode(self):
        self._text_mode = not self._text_mode
        self._play, self._sign_hands = iter(()), None
        self.builder.update(None, 0.0)
        self._bs_next = None
        self._event_until = self._flash_until = 0.0
        self._last_chip, self._last_bar = None, -1.0  # redraw the camera widgets next time
        self._set(self.status_label, text="", text_color=MUTED)
        if self._text_mode:
            self._enter_text_mode()
        else:
            self._leave_text_mode()

    def _enter_text_mode(self):
        self.mode_button.configure(text="Back to camera")
        self.teach_button.configure(state="disabled")
        self.view_switch.configure(state="disabled")
        for widget in (self.chip, self.fps_label, self.hud):
            widget.place_forget()
        self.sentence_card.grid_remove()
        self.text_card.grid()
        self._set(self.cam, border_color=TEAL)
        self._set(self.title_label, text="Text to Sign")
        self._set(self.body_label, text="Type a sentence and press Enter. Recorded words play as one sign, other words are spelled.")
        for frame in (self.row_still, self.row_move):
            self._set(frame, border_color=BORDER, fg_color="transparent")

        if self._library is None:
            self._library = SignLibrary()
        if not self._library.words and not self._library.letters:
            self.sign_note.configure(text="No recordings found. Start the app from the project folder.")
        self._show_sign()
        self.text_entry.focus_set()

    def _leave_text_mode(self):
        self.mode_button.configure(text="Text \u2192 Sign")
        self.teach_button.configure(state="normal")
        self.view_switch.configure(state="normal")
        self.text_card.grid_remove()
        self.sentence_card.grid()
        self.chip.place(relx=1.0, x=-22, y=20, anchor="ne")
        self.fps_label.place(x=22, y=20, anchor="nw")
        self.hud.place(x=22, rely=1.0, y=-22, anchor="sw")
        self._set(self.cam, border_color=BORDER)
        self._set(self.title_label, text="")
        self._set(self.body_label, text="")
        self._last_result = None
        self._ignore_until = time.monotonic() + 2.0
        self._letter_locked = False
        self._no_hand_since = None
        self._last_clip_seq = self.dynamic.last_clip_seq
        self.dynamic.reset()  # old hand positions would look like a big movement
        self.focus_set()
        if not self.cap.isOpened():
            self._show_no_camera()

    def _show_no_camera(self):
        self._image = ctk.CTkImage(Image.new("RGB", (VIDEO_W, VIDEO_H), CAM_BG), size=(VIDEO_W, VIDEO_H))
        self.video_label.configure(
            image=self._image, compound="center",
            text="Could not open the camera.\nChange CAMERA_INDEX to 1 in src/gui/app_single.py",
        )

    def _on_entry_return(self, event):
        self.play_text()
        return "break"

    def play_text(self):
        text = self.text_entry.get().strip()
        if not text or self._library is None:
            return
        segments, missing = self._library.plan(text)
        self._play = timeline(segments)
        self._next_sign_frame = 0.0
        self.sign_caption.configure(text="")
        self._cache.pop(id(self.sign_caption), None)
        if not segments:
            note = "Nothing to show: no recording for this text."
        else:
            note = "No recording for: " + " ".join(missing) if missing else ""
        self.sign_note.configure(text=note)
        self.speaker.speak(text.lower())

    def play_signed(self):
        """Show the sentence that was signed (or the last spoken one) back as signs."""
        sentence = self.builder.text.strip() or self.last_sentence
        if not sentence:
            self.sign_note.configure(text="No signed sentence yet. Sign something first.")
            return
        self.text_entry.delete(0, "end")
        self.text_entry.insert(0, sentence.lower())
        self.play_text()

    def _sign_step(self):
        now = time.perf_counter()
        if now < self._next_sign_frame:
            return
        self._next_sign_frame = now + 1.0 / SIGN_FPS
        step = next(self._play, None)
        if step:
            caption, self._sign_hands = step
            self._set(self.sign_caption, text=caption)
        elif bool(self.sign_mirror.get()) == self._sign_mirror_shown:
            return  # the animation is over and nothing changed: no need to draw the same picture again
        self._show_sign()

    def _show_sign(self):
        self._sign_mirror_shown = bool(self.sign_mirror.get())
        self.video_label.configure(compound="center")
        self._show_frame(draw_sign(self._sign_hands, self._sign_mirror_shown))

    # ------------------------------------------------------------ Teach sign
    def toggle_teach_mode(self):
        if self._text_mode:
            return
        self._teach_mode = not self._teach_mode
        self.builder.update(None, 0.0)
        self._bs_next = None
        self._event_until = self._flash_until = 0.0
        self._last_chip, self._last_bar = None, -1.0
        if self._teach_mode:
            self._enter_teach_mode()
        else:
            self._leave_teach_mode()

    def _enter_teach_mode(self):
        self.teach_button.configure(text="Back to camera")
        self.mode_button.configure(state="disabled")
        self.sentence_card.grid_remove()
        self.teach_card.grid()
        self._teach_name, self._teach_clips = None, []
        self.dynamic.clip_sink = self._on_taught_clip
        self._refresh_taught_menu()
        if not self.cap.isOpened() or not self.dynamic.available:
            self._teach_say("Teach sign needs the camera and models/gru_dynamic.pt.", "warn")
        else:
            self._teach_say("Type a name and press Start.", "info",
                            "To test the signs you taught, just do one now (nothing is added to the sentence).")
        self.dynamic.reset()
        self.teach_entry.focus_set()

    def _leave_teach_mode(self):
        self.dynamic.clip_sink = None
        self._teach_name, self._teach_clips = None, []
        self.teach_button.configure(text="Teach sign")
        self.mode_button.configure(state="normal")
        self.teach_card.grid_remove()
        self.sentence_card.grid()
        self._library = None  # Text -> Sign loads again next time, so a new sign can be played there too
        self._letter_locked = False
        self._no_hand_since = None
        self._last_clip_seq = self.dynamic.last_clip_seq
        self.dynamic.reset()
        self._ignore_until = time.monotonic() + 1.0
        self.focus_set()

    def _teach_say(self, text, kind="info", note=""):
        color = {"info": TEAL, "good": GREEN, "warn": AMBER}[kind]
        self.teach_status.configure(text=text, text_color=color)
        self.teach_note.configure(text=note)

    def _refresh_taught_menu(self, select=None):
        names = self.custom.names()
        self.taught_menu.configure(values=names or ["(none yet)"])
        self.taught_menu.set(select if select in names else (names[0] if names else "(none yet)"))

    def _on_teach_return(self, event):
        self.teach_start()
        return "break"

    def teach_start(self):
        name, error = self.custom.check_name(self.teach_entry.get(), getattr(self.dynamic, "classes", []))
        if error:
            self._teach_say(error, "warn")
            return
        self._teach_name, self._teach_clips = name, []
        self._teach_armed_at = time.monotonic() + 1.5
        self.dynamic.reset()
        self.focus_set()  # the typing is done: keys go to the app again
        self._teach_say(
            f"Teaching '{name.replace('_', ' ')}': get ready ...", "info",
            f"Do the same moving sign {SAMPLES_NEEDED} times, each time when the bar says DO THE SIGN. "
            "It must be a movement (not only a still hand shape) and different from the built-in signs.",
        )

    def teach_undo(self):
        if self._teach_name and self._teach_clips:
            self._teach_clips.pop()
            self._teach_armed_at = time.monotonic() + 1.5
            self._teach_say(f"Last sample removed ({len(self._teach_clips)} of {SAMPLES_NEEDED} saved).", "info",
                            "Do the sign again.")

    def teach_cancel(self):
        if self._teach_name:
            self._teach_name, self._teach_clips = None, []
            self._teach_say("Cancelled. Type a name and press Start.", "info")

    def teach_delete(self):
        name = self.taught_menu.get()
        if name not in self.custom.signs:
            return
        self.custom.delete(name)
        self._refresh_taught_menu()
        self._teach_say(f"'{name.replace('_', ' ')}' was deleted.", "info")

    def _on_taught_clip(self, clip, seen_fraction, started_at):
        """Teach mode: the motion gate cut a clip (clip is None when the hand was not seen well)."""
        if self._teach_name is None:  # not collecting: only test what was taught
            if clip is not None and self.custom.names():
                found = self.custom.match(clip)
                if found:
                    self._teach_say(f"I see: {found[0].replace('_', ' ')}  ({found[1] * 100:.0f}% sure)", "good")
                else:
                    self._teach_say("No taught sign matches that movement.", "info",
                                    "The terminal shows how close it was (a value below 1.00 matches).")
            return
        if started_at < self._teach_armed_at:  # the hand was still going back after the last sample
            return
        if clip is None:
            self._teach_armed_at = time.monotonic() + 1.0
            self._teach_say("Hand not seen well. Try again.", "warn",
                            f"{len(self._teach_clips)} of {SAMPLES_NEEDED} samples saved so far.")
            return
        self._teach_clips.append(clip)
        self._teach_armed_at = time.monotonic() + 2.0
        got = len(self._teach_clips)
        if got < SAMPLES_NEEDED:
            self._teach_say(f"Sample {got} of {SAMPLES_NEEDED} saved. Rest your hand ...", "info",
                            "When the chip says DO THE SIGN, do the same sign again.")
        else:
            self._finish_teaching()

    def _finish_teaching(self):
        name, clips = self._teach_name, self._teach_clips
        self._teach_name, self._teach_clips = None, []
        result = self.custom.teach(name, clips)
        shown = name.replace("_", " ")
        if not result["ok"]:
            clash = ", ".join(f"{n.replace('_', ' ')} ({share * 100:.0f}%)" for n, share in result["clashes"][:3])
            self._teach_say(f"'{shown}' is too close to: {clash}", "warn",
                            "The app could mix them up. Press Start and teach a clearly different movement "
                            "(another direction, another hand shape, or the other hand).")
            return
        note = "Do it again to test it. It also plays in Text to Sign."
        if result["consistency"] > 2.5:
            note = ("Your samples differ quite a bit, so it may be missed. Delete it and teach it again, "
                    "slowly and the same way every time.")
        self._teach_say(f"'{shown}' is taught!", "good", note)
        self._refresh_taught_menu(select=name)

    def _teach_view(self, now):
        """What the HUD, chip and right-hand card show in Teach mode."""
        dyn = self.dynamic
        if getattr(dyn, "_state", "idle") == "recording":
            start = getattr(dyn, "_clip_start", now)
            progress = max(0.0, min(1.0, (now - start) / max(dyn.record_seconds, 0.1)))
            return dict(
                border=AMBER, chip="READING MOVEMENT", chip_bg=AMBER, chip_fg=DARK,
                tile="...", tile_bg=BORDER, tile_fg=MUTED, sub="Reading your movement ...",
                bar=progress, bar_color=AMBER, title="Hand is moving",
                body="The movement is cut out of the video automatically.", pipe="move",
            )
        if self._teach_name:
            got, ready = len(self._teach_clips), now >= self._teach_armed_at
            shown = self._teach_name.replace("_", " ")
            return dict(
                border=TEAL if ready else BORDER,
                chip="DO THE SIGN" if ready else "REST YOUR HAND",
                chip_bg=TEAL if ready else BORDER, chip_fg=DARK if ready else MUTED,
                tile=f"{got}/{SAMPLES_NEEDED}", tile_bg=TEAL if ready else BORDER, tile_fg=DARK if ready else MUTED,
                sub=f"Sample {min(got + 1, SAMPLES_NEEDED)} of {SAMPLES_NEEDED}" if ready else "Wait a moment ...",
                bar=got / SAMPLES_NEEDED, bar_color=TEAL,
                title=f"Teaching: {shown}", body="Do the same moving sign each time. Samples saved: "
                f"{got} of {SAMPLES_NEEDED}.", pipe="move",
            )
        return dict(
            border=BORDER, chip="TEACH MODE", chip_bg=BORDER, chip_fg=MUTED,
            tile="-", tile_bg=BORDER, tile_fg=MUTED, sub="Type a name, press Start",
            bar=0.0, bar_color=TEAL, title="Teach a new sign",
            body="Taught signs can be tested here: do one and the result shows below the camera.", pipe=None,
        )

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
            self.delete_last()
        elif len(name) == 1:
            letter = name.upper()
            prev = self._last_static
            wrong = REPLACE_PAIRS.get(letter)
            if (
                wrong and prev and prev[0] == wrong
                and prev[1] >= self.dynamic.last_clip_start - REPLACE_WINDOW
                and self.builder.text[: self.builder.cursor].endswith(wrong)
            ):
                self.builder.delete()  # the I / D typed while starting J / Z was wrong
            self._last_static = None
            self.builder.add_letter(letter)
        else:
            self.builder.add_text(shown.upper())
        self._event_name = shown
        self._event_kind = "action" if key in ACTIONS else ("letter" if len(name) == 1 else "word")
        self._event_conf = float(getattr(self.dynamic, "last_confidence", 0.0))
        self._event_text = "Moving sign: " + shown
        self._event_until = time.monotonic() + 1.5

    def _on_view_switch(self):
        """The slide button (or key V): camera view <-> neon skeleton view. Recognition is not affected."""
        self._skeleton_on = bool(self.view_switch.get())
        self._body = None  # start fresh, so an old body does not show up
        self.view_cam_label.configure(text_color=MUTED if self._skeleton_on else TEXT)
        self.view_neon_label.configure(text_color=TEAL if self._skeleton_on else MUTED)

    def start_moving_sign(self):
        """Manual fallback (key M): record one moving sign. Normally not needed."""
        if self.dynamic.available:
            self.dynamic.begin_capture()

    def _on_hold(self, value):
        self.builder.hold_seconds = float(value)
        self.hold_label.configure(text=f"Letter hold time: {float(value):.1f} s")

    def _on_move(self, value):
        self.dynamic.move_threshold = float(value)
        self.dynamic.still_threshold = float(value) / 2
        self.move_label.configure(text=f"Motion sensitivity: {float(value):.2f}")

    def _on_speed(self, value):
        self.speaker.rate = int(value)
        self.speed_label.configure(text=f"Speech speed: {int(value)}")

    def _on_key(self, event):
        key = event.keysym
        if self._text_mode or self._teach_mode:  # typing belongs to the text box, not to the app shortcuts
            if key == "Escape":
                self.toggle_text_mode() if self._text_mode else self.toggle_teach_mode()
            return
        char = key.lower() if len(key) == 1 else key
        if key == "space":
            self.add_space()
        elif key == "BackSpace":
            self.delete_last()
        elif key == "Left":
            self.builder.move_left()
        elif key == "Right":
            self.builder.move_right()
        elif key == "Home":
            self.builder.move_home()
        elif key == "End":
            self.builder.move_end()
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
        elif char == "v":
            if self.view_switch.get():
                self.view_switch.deselect()
            else:
                self.view_switch.select()
            self._on_view_switch()

    # ------------------------------------------------------------ threads
    def _capture_loop(self):
        """Thread 1: only reads the camera, so the picture on the screen stays smooth."""
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self._cam_fail = True
                time.sleep(0.05)
                continue
            self._cam_fail = False
            stamp = time.monotonic()
            with self._lock:
                self._latest_no += 1
                self._latest = (frame, stamp, self._latest_no)

    def _mediapipe_loop(self):
        """Thread 2: MediaPipe on the newest camera frame (the slowest step)."""
        last_no = 0
        while not self._stop.is_set():
            if self._text_mode:
                time.sleep(0.05)
                continue
            with self._lock:
                item = self._latest
            if item is None or item[2] == last_no:
                time.sleep(0.002)
                continue
            frame, stamp, last_no = item
            started = time.perf_counter()
            try:
                result = self.hands.process(cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB))
            except Exception:
                if not self._stop.is_set():
                    traceback.print_exc()
                time.sleep(0.05)
                continue
            took = time.perf_counter() - started
            with self._lock:
                self._out_no += 1
                self._out = (frame, result, stamp, took, self._out_no)

    def _body_loop(self):
        """Thread 3: body + face for the neon view only. Sleeps while the camera view is on."""
        tracker = None
        last_no = 0
        failed = False
        try:
            while not self._stop.is_set():
                if not self._skeleton_on or self._text_mode or failed:
                    time.sleep(0.1)
                    continue
                with self._lock:
                    item = self._latest
                if item is None or item[2] == last_no:
                    time.sleep(0.005)
                    continue
                started = time.perf_counter()
                frame, _, last_no = item
                try:
                    if tracker is None:
                        tracker = BodyTracker()
                    self._body = tracker.process(cv2.resize(frame, (320, 240)))
                except Exception:
                    print("Neon view: body/face tracking failed, only the hands will be drawn.")
                    traceback.print_exc()
                    failed = True
                    continue
                rest = 1.0 / BODY_FPS - (time.perf_counter() - started)
                if rest > 0:
                    time.sleep(rest)
        finally:
            if tracker is not None:
                tracker.close()

    # ------------------------------------------------------------ main loop
    def _tick(self):
        if self._closing:
            return
        try:
            self._step()
        except Exception:
            message = traceback.format_exc()
            if message != self._last_error:  # show each different error only once
                self._last_error = message
                print(message)
        self.after(5, self._tick)

    def _step(self):
        if self._text_mode:
            self._sign_step()
            return
        if self._cam_fail:
            self._set(self.status_label, text="Could not read a frame from the camera", text_color=RED)
        with self._lock:
            out, latest = self._out, self._latest

        # a new MediaPipe result: run the sign logic
        if out is not None and out[4] != self._done_no:
            self._done_no = out[4]
            self._process_result(out)

        # a new camera frame: redraw the picture (at most MAX_VIDEO_FPS times per second)
        now = time.perf_counter()
        if latest is not None and latest[2] != self._shown_no and now - self._last_show >= 1.0 / MAX_VIDEO_FPS:
            self._shown_no = latest[2]
            self._last_show = now
            self._show_live(latest[0])
            self._prof["ui"] += time.perf_counter() - now
            self._prof["shown"] += 1

        if PROFILE:
            self._profile_print()

    def _process_result(self, out):
        frame, result, stamp, mediapipe_s, _ = out
        t0 = time.perf_counter()
        mirror = bool(self.flip_switch.get())
        self._last_result = result

        # moving signs (words, J, Z, ...): uses the time the frame was captured
        event = self.dynamic.process(frame, now=stamp, result=result)
        settling = time.monotonic() < self._ignore_until  # just came back from Text -> Sign
        if event and not settling:
            self._handle_dynamic(event)

        # still letters: the mirror is done on the landmarks
        letter, confidence = self.recognizer.classify(result, mirror=mirror)

        now_s = time.monotonic()
        if self.dynamic.last_clip_seq != self._last_clip_seq:
            self._last_clip_seq = self.dynamic.last_clip_seq
            if self.dynamic.last_clip_non_idle:
                self._letter_locked = True
                self._no_hand_since = None
        if self._letter_locked:
            if letter is None:
                if self._no_hand_since is None:
                    self._no_hand_since = now_s
                elif now_s - self._no_hand_since >= LETTER_UNLOCK_SECONDS:
                    self._letter_locked = False
                    self._no_hand_since = None
            else:
                self._no_hand_since = None

        busy = self.dynamic.busy()
        if settling or self._teach_mode or busy or self._letter_locked:
            self.builder.update(None, 0.0)  # a moving sign is happening: ignore the still-letter model
            self._backspace_idle(now_s)
        elif letter == BACKSPACE_LABEL:
            self._backspace_step(confidence, now_s)  # delete one letter after the hold time, then repeat
            self.builder.update(None, 0.0)           # the word "Backspace" must never be typed
        else:
            self._backspace_idle(now_s)
            before = self.builder.text
            self.builder.update(letter, confidence)
            after = self.builder.text
            if len(after) == len(before) + 1 and after.startswith(before) and not after.endswith(" "):
                self._last_static = (after[-1].upper(), time.monotonic())
                self._flash_until = time.monotonic() + 0.7
        self._update_info(letter, confidence)

        self._fps_n += 1
        span = time.perf_counter() - self._fps_t
        if span >= 1.0:
            self._set(self.fps_label, text=f"Hand FPS {self._fps_n / span:.0f}")
            self._fps_n, self._fps_t = 0, time.perf_counter()

        self._prof["n"] += 1
        self._prof["mediapipe"] += mediapipe_s
        self._prof["logic"] += time.perf_counter() - t0

    # ---- Backspace sign (a still sign that deletes the last letter) ----
    def _backspace_step(self, confidence, now):
        """The Backspace sign is shown: delete one letter after the hold time, then again and again."""
        if confidence < CONFIDENCE_THRESHOLD:
            return
        self._bs_seen = now
        if self._bs_next is None:
            self._bs_span = max(self.builder.hold_seconds, 0.3)
            self._bs_next = now + self._bs_span
        elif now >= self._bs_next:
            self.builder.delete()
            self._bs_span = BACKSPACE_REPEAT
            self._bs_next = now + self._bs_span

    def _backspace_idle(self, now):
        """Another sign / no hand: forget the Backspace timer after a short grace time."""
        if self._bs_next is not None and now - self._bs_seen > 0.3:
            self._bs_next = None

    def _backspace_progress(self, now):
        if self._bs_next is None:
            return 0.0
        return max(0.0, min(1.0, 1.0 - (self._bs_next - now) / self._bs_span))

    def _show_live(self, frame):
        """Newest camera frame + the skeleton of the newest MediaPipe result (or the neon view)."""
        result = self._last_result
        if self._skeleton_on:
            h, w = frame.shape[:2]
            scale = min(VIDEO_W / w, VIDEO_H / h)
            body = self._body
            hands = hands_from_result(result)  # the same live hands the letter / word models use
            tracked = Tracked(
                left=hands[0] if hands else None,   # both hands get the same colour, so the slot does not matter
                right=hands[1] if len(hands) > 1 else None,
                pose=body.pose if body else None,
                face=body.face if body else None,
            )
            view = render_neon(tracked, int(w * scale), int(h * scale))
        else:
            view = frame.copy()  # the other threads still read 'frame'
            if result is not None and result.multi_hand_landmarks:
                for hand in result.multi_hand_landmarks:
                    self._draw.draw_landmarks(view, hand, self._connections)
        if self.flip_switch.get():
            view = cv2.flip(view, 1)
        self._show_frame(view)

    def _profile_print(self):
        p = self._prof
        now = time.perf_counter()
        span = now - p["t"]
        if span < 3.0:
            return
        n = max(p["n"], 1)
        shown = max(p["shown"], 1)
        print(
            f"hand FPS {p['n'] / span:.1f} | video FPS {p['shown'] / span:.1f} | ms: "
            f"MediaPipe {p['mediapipe'] / n * 1000:.0f}, sign logic {p['logic'] / n * 1000:.0f}, "
            f"screen {p['ui'] / shown * 1000:.0f}"
        )
        for key in ("n", "shown"):
            p[key] = 0
        for key in ("mediapipe", "logic", "ui"):
            p[key] = 0.0
        p["t"] = now

    # ------------------------------------------------------------ what to show
    def _view(self, letter, confidence, now):
        """Decide the one thing the HUD, chip and right-hand card show right now."""
        if self._teach_mode:
            return self._teach_view(now)
        dyn = self.dynamic
        dyn_state = getattr(dyn, "_state", "idle")
        notice = dyn.capture_text()
        sure = letter is not None and confidence >= CONFIDENCE_THRESHOLD

        if now < self._event_until:  # a moving sign was just recognized
            conf_text = f"{self._event_conf * 100:.0f}% sure" if self._event_conf else "Added to the sentence"
            if self._event_kind == "word":
                chip, title, body = "WORD FOUND", "Word found", "Added to the sentence with a space. Letters come back in a moment."
            elif self._event_kind == "letter":
                chip, title, body = f"{self._event_name} FOUND", "Moving letter found", "J and Z are moving letters, so they come from the word model."
            else:
                chip, title, body = "COMMAND", "Command sign", "A command sign (Space, Done, ...) was recognized."
            return dict(
                border=TEAL, chip=chip, chip_bg=TEAL, chip_fg=DARK,
                tile=self._event_name, tile_bg=TEAL, tile_fg=DARK,
                sub=conf_text, bar=self._event_conf or 1.0, bar_color=TEAL,
                title=title, body=body, pipe="move",
            )
        if dyn_state in ("recording", "countdown"):  # the hand is moving
            progress = 0.0
            if dyn_state == "recording":
                start = getattr(dyn, "_clip_start", now)
                progress = max(0.0, min(1.0, (now - start) / max(dyn.record_seconds, 0.1)))
            return dict(
                border=AMBER, chip="MOVING - READING SIGN", chip_bg=AMBER, chip_fg=DARK,
                tile="...", tile_bg=BORDER, tile_fg=MUTED,
                sub="Reading your sign ...", bar=progress, bar_color=AMBER,
                title="Hand is moving", body="The letter model is paused (no flicker). The movement goes to the word model.",
                pipe="move",
            )
        if notice.startswith("Not sure"):
            return dict(
                border=AMBER, chip="NOT SURE", chip_bg=AMBER, chip_fg=DARK,
                tile="?", tile_bg=AMBER, tile_fg=DARK,
                sub=notice.replace(", try again", ""), bar=0.0, bar_color=AMBER,
                title="Not sure", body=f"Nothing was added (a sign needs {WORD_MIN_CONFIDENCE * 100:.0f}% confidence). Try the sign again.",
                pipe="move",
            )
        if now < self._flash_until and self._last_static:  # a still letter was just typed
            return dict(
                border=GREEN, chip="LETTER CONFIRMED", chip_bg=GREEN, chip_fg=DARK,
                tile=self._last_static[0], tile_bg=GREEN, tile_fg=DARK,
                sub="Added to the sentence", bar=1.0, bar_color=GREEN,
                title="Letter confirmed", body="Spelled letters join together. A word (or Space) starts the next word.",
                pipe="still",
            )
        if self._letter_locked and letter is not None:
            return dict(
                border=BORDER, chip="LETTER LOCKED", chip_bg=BORDER, chip_fg=MUTED,
                tile="-", tile_bg=BORDER, tile_fg=MUTED,
                sub="Lower your hand to type letters", bar=0.0, bar_color=TEAL,
                title="Lower your hand to type letters",
                body="Lower your hand out of view for a moment before typing letters.",
                pipe=None,
            )
        if letter == BACKSPACE_LABEL:  # the Backspace sign is shown
            return dict(
                border=PINK, chip="BACKSPACE", chip_bg=PINK, chip_fg=DARK,
                tile="DEL", tile_bg=PINK, tile_fg=DARK,
                sub="Keep the sign to delete a letter", bar=self._backspace_progress(now), bar_color=PINK,
                title="Backspace sign", body="One letter is deleted when the bar is full. Keep showing the sign to delete more.",
                pipe="still",
            )
        if letter is None:
            return dict(
                border=BORDER, chip="NO HAND", chip_bg=BORDER, chip_fg=MUTED,
                tile="-", tile_bg=BORDER, tile_fg=MUTED,
                sub="No hand detected", bar=0.0, bar_color=TEAL,
                title="Waiting for a hand", body="Show a letter and hold it still, or move your hand to sign a word.",
                pipe=None,
            )
        progress = self.builder.progress()
        return dict(
            border=BORDER, chip="STILL - LETTER", chip_bg=TEAL, chip_fg=DARK,
            tile=letter, tile_bg=TEAL if sure else AMBER, tile_fg=DARK,
            sub=f"Hold steady {int(progress * 10) * 10}%" if sure else f"{int(confidence * 10) * 10}% sure - not enough yet",
            bar=progress if sure else 0.0, bar_color=TEAL,
            title="Hand is still", body="The letter model is working. Hold the letter until the bar is full.",
            pipe="still",
        )

    def _apply_view(self, v):
        s = self._set
        s(self.cam, border_color=v["border"])
        s(self.chip, text=f"  {v['chip']}  ", fg_color=v["chip_bg"], text_color=v["chip_fg"])
        wide = len(v["tile"]) > 2
        s(
            self.tile, text=v["tile"], fg_color=v["tile_bg"], text_color=v["tile_fg"],
            width=max(84, 20 * len(v["tile"]) + 44) if wide else 84,
            font=self.font_tile_word if wide else self.font_tile_letter,
        )
        s(self.hud_sub, text=v["sub"])
        s(self.hud_bar, progress_color=v["bar_color"])
        if abs(v["bar"] - self._last_bar) >= 0.05 or (v["bar"] == 0.0 and self._last_bar != 0.0):
            self._last_bar = v["bar"]
            self.hud_bar.set(v["bar"])
        s(self.title_label, text=v["title"])
        s(self.body_label, text=v["body"])
        s(self.row_still,
          border_color=TEAL if v["pipe"] == "still" else BORDER,
          fg_color="#0f2a33" if v["pipe"] == "still" else "transparent")
        s(self.row_move,
          border_color=AMBER if v["pipe"] == "move" else BORDER,
          fg_color="#33280f" if v["pipe"] == "move" else "transparent")

    def _update_info(self, letter, confidence):
        now = time.monotonic()
        view = self._view(letter, confidence, now)
        # widgets are slow: redraw them at once when the state changes, otherwise ~12 times per second
        if view["chip"] != self._last_chip or now - self._last_apply >= 0.08:
            self._last_chip = view["chip"]
            self._last_apply = now
            self._apply_view(view)
        self._refresh_sentence()

        # spelled letters, then a pause: start a new word by itself (off by default)
        text = self.builder.text
        if (
            AUTO_SPACE_SECONDS
            and text and not text.endswith(" ")
            and self.builder.cursor == len(text)
            and self.builder.candidate is None
            and not self.dynamic.busy()
            and now - self._text_changed_at >= AUTO_SPACE_SECONDS
        ):
            self.builder.add_space()

        if self.speaker.busy:
            self._set(self.status_label, text="Speaking ...", text_color=GREEN)
        elif self._letter_locked:
            self._set(self.status_label, text="Lower your hand to type letters", text_color=AMBER)
        else:
            self._set(self.status_label, text=self.dynamic.debug_text(), text_color=MUTED)

    def _refresh_sentence(self, force=False):
        text = self.builder.text
        cursor = self.builder.cursor
        if (text, cursor) == self._last_text and not force:
            return
        self._last_text = (text, cursor)
        self._text_changed_at = time.monotonic()
        if text:
            # "_" at the end, "|" when the cursor is somewhere inside the sentence
            shown = text + "_" if cursor >= len(text) else text[:cursor] + "|" + text[cursor:]
            color = "white"
            scroll_to = "end-1c" if cursor >= len(text) else f"1.0+{cursor}c"  # follow the typing / the cursor
        else:
            shown, color, scroll_to = "Sign a word, or hold a letter ...", "#8e9acb", "1.0"
        box = self.sentence_box
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", shown)
        box.configure(state="disabled", text_color=color)
        box.see(scroll_to)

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
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=3)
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