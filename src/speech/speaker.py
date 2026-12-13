"""
Offline text-to-speech for SignBridge (pyttsx3).

Speech runs in its own thread, so the camera window never freezes while talking.
Every sentence is spoken by a small separate Python process. This gives a brand
new speech engine each time, which avoids the Windows problem where pyttsx3
speaks the first sentence and then stays silent.

Where to put it: src/speech/speaker.py

Use:
    from src.speech.speaker import Speaker
    speaker = Speaker()            # once, at the start
    speaker.speak("HELLO WORLD")   # any time, returns immediately
    speaker.close()                # at the end (waits until the last sentence is spoken)

Test it alone:
    python -m src.speech.speaker
"""
import queue
import subprocess
import sys
import threading

# The app asks for a speed (for example 160). The real speed is that value times
# RATE_SCALE. Lower this number (for example 0.7) if the voice is still too fast.
RATE_SCALE = 0.8

# This small program is started as a new process for every sentence.
_SPEAK_SCRIPT = r"""
import sys
import pyttsx3

text = sys.argv[1]
rate = int(sys.argv[2])
volume = float(sys.argv[3])
voice_hint = sys.argv[4]

engine = pyttsx3.init()
engine.setProperty("rate", rate)
engine.setProperty("volume", volume)
if voice_hint:
    for voice in engine.getProperty("voices"):
        if voice_hint.lower() in (voice.name or "").lower():
            engine.setProperty("voice", voice.id)
            break
engine.say(text)
engine.runAndWait()
"""


class Speaker:
    def __init__(self, rate=160, volume=1.0, voice_hint=None):
        """
        rate       words per minute (default 160, a bit slower than normal = clearer)
        voice_hint part of a voice name, e.g. "Zira" (female) or "David" (male) on Windows
        """
        self.rate = rate
        self.volume = volume
        self.voice_hint = voice_hint
        self._queue = queue.Queue()
        self._busy = threading.Event()
        self._thread = None

        try:
            import pyttsx3  # noqa: F401  (only checks that pyttsx3 is installed)
        except ImportError:
            print("pyttsx3 is not installed (pip install pyttsx3). Speech is OFF.")
            return

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def available(self):
        return self._thread is not None

    @property
    def busy(self):
        """True while a sentence is being spoken or waiting to be spoken."""
        return self._busy.is_set() or not self._queue.empty()

    def speak(self, text):
        """Speak `text`. Returns immediately. A newer sentence replaces one still waiting."""
        text = (text or "").strip()
        if not text or not self.available:
            return
        try:  # drop sentences that are still waiting (not the one being spoken)
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(text)

    def close(self, timeout=15):
        """Finish the current sentence, then stop the thread."""
        if not self.available:
            return
        self._queue.put(None)
        self._thread.join(timeout)

    def _worker(self):
        while True:
            text = self._queue.get()
            if text is None:
                break
            self._busy.set()
            try:
                real_rate = int(self.rate * RATE_SCALE)
                print(f"Speaking (speed {real_rate}): {text}")
                self._speak_in_new_process(text, real_rate)
            except Exception as error:  # speech must never crash the camera app
                print("Speech error:", error)
            finally:
                self._busy.clear()

    def _speak_in_new_process(self, text, rate):
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                _SPEAK_SCRIPT,
                text,
                str(int(rate)),
                str(self.volume),
                self.voice_hint or "",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=no_window,
        )
        if result.returncode != 0:
            print("Speech error:", result.stderr.strip()[-300:])


def list_voices():
    import pyttsx3

    for i, voice in enumerate(pyttsx3.init().getProperty("voices")):
        print(f"  {i}: {voice.name}")


if __name__ == "__main__":
    import time

    print("Installed voices:")
    list_voices()
    speaker = Speaker()
    for sentence in [
        "Hello. My name is Rumaisa.",
        "How are you today?",
        "Thank you. Speech is working.",
    ]:
        speaker.speak(sentence)
        while speaker.busy:
            time.sleep(0.1)
    speaker.close()
    print("Done.")