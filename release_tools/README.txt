SignBridge - Sign Language to Text and Speech
=============================================

Requirements
------------
- Windows 10 or Windows 11
- Python 3.11 installed (from python.org, with "Add Python to PATH" ticked)
- A working webcam (optional if you only use Text -> Sign)
- Internet connection (only needed on the very first run to download packages)

How to Run (Steps 1-4)
----------------------
1. Extract the entire zip file to a folder on your PC (for example, Desktop\SignBridge).
   Do NOT double-click run.bat directly inside the zip preview.
2. Open the extracted SignBridge folder and double-click run.bat.
3. Wait for the first-time install to finish. It will create a local ".venv_app"
   folder and install all required libraries automatically.
4. If Windows asks for camera permission, click Allow.

How to Use SignBridge
---------------------
Sign to Text & Speech (one automatic mode, no mode switch needed):
- Hand still (letters A-Y): Hold a sign steady for about 1 second until the
  bar on the camera fills up to type a letter. Spelled letters join together.
  Showing the "Backspace" sign deletes the last letter.
- Hand moving (words, J, Z, Space, Done): Move your hand to sign a word or
  moving letter; words automatically add a space after them. You can also
  press M to record a moving sign manually.
- Top switch: Switch between "Camera" and "Neon skeleton" view (or press V).
- Sentence buttons: Space, Delete, Clear, Repeat, cursor arrows (< / >), and Speak.
- Settings sliders: Adjust Letter hold time, Motion sensitivity, Speech speed,
  and "Mirror camera view".

Text -> Sign (works without a camera):
- Click "Text -> Sign" at the top to switch to Text to Sign mode.
- Type any sentence and press Enter (or click Play) to see it played as sign
  animations and spoken aloud. Recorded words play as one moving sign; other
  words are spelled letter by letter.
- Click "Use signed sentence" to replay the sentence you just signed, or toggle
  "Mirror sign" to flip the hand view.
- Press ESC or click "Back to camera" to return to camera mode.

Keyboard shortcuts:
- SPACE (space), BACKSPACE (delete), LEFT/RIGHT (move cursor), HOME/END,
  C (clear), ENTER (speak), R (repeat), F (mirror), V (neon view),
  M (manual moving sign), ESC (quit, or back to camera in Text -> Sign).

Common Problems
---------------
- Camera not opening: Close other apps using your webcam (Zoom, Teams, browser
  tabs) and check Windows Settings -> Privacy & security -> Camera.
  If the camera does not open, tell the person who sent you this zip.
- "Python 3.11 was not found": Download Python 3.11 from python.org, run the
  installer, and tick "Add Python to PATH" before clicking Install.
- Slow first start: The first run downloads PyTorch, MediaPipe, and OpenCV,
  which can take a few minutes. Every run after that will start in seconds.
