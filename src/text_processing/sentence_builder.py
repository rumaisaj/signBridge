"""
Sentence builder for SignBridge.

Pure logic: no camera, no model, no GUI. Feed it one prediction per frame with
update(letter, confidence) and it decides when a letter is "accepted".

Rules
- A letter is accepted after it stays stable for `hold_seconds` (default 1.0 s).
- Short flickers (a wrong/missing frame for less than `grace_seconds`) do not reset the timer.
- After a letter is accepted it is locked: to type the SAME letter again (LL, EE, ...)
  the hand must disappear (or go low-confidence) for `release_seconds`.
  Showing a DIFFERENT letter unlocks immediately.
- Actions: add_space(), delete(), clear(), done()
- CURSOR: everything is typed at the cursor, not only at the end. Move it with
  move_left(), move_right(), move_home(), move_end(). delete() removes the character
  BEFORE the cursor (like BACKSPACE). When the cursor is at the end it behaves exactly
  like the old version.

Where to put it: src/text_processing/sentence_builder.py
"""
import time


class SentenceBuilder:
    def __init__(
        self,
        hold_seconds=1.0,
        min_confidence=0.70,
        grace_seconds=0.30,
        release_seconds=0.40,
    ):
        self.hold_seconds = hold_seconds
        self.min_confidence = min_confidence
        self.grace_seconds = grace_seconds
        self.release_seconds = release_seconds

        self.text = ""
        self.cursor = 0    # 0 .. len(text): where the next letter is inserted
        self.history = []  # finished sentences (after done())

        self._candidate = None   # letter currently being held
        self._start = None       # when the candidate started
        self._miss_start = None  # when frames stopped matching the candidate
        self._locked = None      # last accepted letter, waits for release
        self._release_start = None

    # ---------- inserting at the cursor ----------
    def _insert(self, s):
        self.cursor = max(0, min(self.cursor, len(self.text)))
        self.text = self.text[: self.cursor] + s + self.text[self.cursor:]
        self.cursor += len(s)

    # ---------- per-frame update ----------
    def update(self, letter, confidence, now=None):
        """Call once per frame. Returns the accepted letter, or None."""
        now = time.monotonic() if now is None else now
        if letter is None or confidence < self.min_confidence:
            letter = None

        # locked: the same letter must be released before it can be typed again
        if self._locked is not None:
            if letter == self._locked:
                self._release_start = None
                return None
            if letter is None:
                if self._release_start is None:
                    self._release_start = now
                if now - self._release_start >= self.release_seconds:
                    self._locked = None
                    self._release_start = None
                return None
            self._locked = None  # a different letter unlocks immediately
            self._release_start = None

        # candidate tracking
        if self._candidate is None:
            if letter is not None:
                self._candidate, self._start, self._miss_start = letter, now, None
        elif letter == self._candidate:
            self._miss_start = None
        else:
            if self._miss_start is None:
                self._miss_start = now
            if now - self._miss_start > self.grace_seconds:
                self._candidate = letter
                self._start = now if letter is not None else None
                self._miss_start = None

        # accept?
        if self._candidate is not None and now - self._start >= self.hold_seconds:
            accepted = self._candidate
            if accepted == "Space":
                self.add_space()
            elif len(accepted) > 1:
                self.add_text(accepted.replace("_", " ").upper())
            else:
                self._insert(accepted)
            self._locked = accepted
            self._candidate = self._start = self._miss_start = None
            return accepted
        return None

    # ---------- for drawing ----------
    @property
    def candidate(self):
        return self._candidate

    def progress(self, now=None):
        """0.0 to 1.0: how close the current candidate is to being accepted."""
        if self._candidate is None or self._start is None:
            return 0.0
        now = time.monotonic() if now is None else now
        return max(0.0, min(1.0, (now - self._start) / self.hold_seconds))

    def add_letter(self, letter):
        """Add one letter from a moving sign (J or Z)."""
        self._insert(letter)
        self._candidate = self._start = self._miss_start = None

    def add_text(self, text):
        """Add a whole word from a moving sign (Hello, Thank You, ...)."""
        before = self.text[: self.cursor]
        after = self.text[self.cursor:]
        if before and not before.endswith(" "):
            self._insert(" ")
        self._insert(text)
        if not after.startswith(" "):
            self._insert(" ")
        self._candidate = self._start = self._miss_start = None

    # ---------- actions ----------
    def add_space(self):
        if self.cursor > 0 and self.text[self.cursor - 1] != " ":
            self._insert(" ")

    def delete(self):
        """Remove the character before the cursor (BACKSPACE)."""
        if self.cursor > 0:
            self.text = self.text[: self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1

    def clear(self):
        self.text = ""
        self.cursor = 0

    def done(self):
        """Finish the sentence. Returns it (empty string if nothing was typed)."""
        sentence = " ".join(self.text.split())
        if sentence:
            self.history.append(sentence)
        self.text = ""
        self.cursor = 0
        return sentence

    # ---------- cursor ----------
    def _after_cursor_move(self):
        # a moved cursor starts a fresh letter: the same letter may be typed again at once
        self._locked = None
        self._release_start = None
        self._candidate = self._start = self._miss_start = None

    def move_left(self):
        if self.cursor > 0:
            self.cursor -= 1
        self._after_cursor_move()

    def move_right(self):
        if self.cursor < len(self.text):
            self.cursor += 1
        self._after_cursor_move()

    def move_home(self):
        self.cursor = 0
        self._after_cursor_move()

    def move_end(self):
        self.cursor = len(self.text)
        self._after_cursor_move()
