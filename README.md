Project GLIDE

Gesture-Led Interface for Desktop Engagement

Control a Windows computer with your head and voice, using a standard webcam and microphone.

Undergraduate project (CENG 291, KNUST): Design and Development of a Low-Cost Hands-Free Computer Control System Using Head Tracking and Facial Gesture Recognition for Persons with Upper-Limb Motor Impairments in Ghana.

Status: research prototype. It has been tested only by the developer, not by intended users. No claims are made about its effectiveness as an assistive technology.

Features

Head control (runs on your laptop)

Two cursor modes: Absolute (your head points like a laser pointer) and Joystick (tilt to move, face forward to stop).
Calibration: look at the screen centre for about 1.5 seconds.
Dwell clicking: hold the cursor still for 0.7 seconds to click.
Pointer assistance: the cursor is pulled towards buttons and links, and slows briefly after a click.
Head gestures: nod twice to start or stop head scrolling; shake your head to pause or resume.
On-screen tools: toolbar, scroll buttons and keyboard.
Dictation: speech to text, typed into the active app.

Jarvis, the voice assistant

Say "hey Jarvis" (or dwell on the Jarvis button), speak a task and nod twice to start. Jarvis looks at the screen and proposes one step at a time. Nod twice to allow each step, or shake your head to stop.

Privacy and cost
Part	Internet	Cost	What leaves the laptop
Head control, dictation, wake word	Only to download models the first time	Free	Nothing
Jarvis with Claude (default)	Required	Paid per task	Your task, action history and screenshots
Jarvis with Gemini	Required	Free tier available	The same; free-tier data may be used by Google
Jarvis with Ollama	Not after setup	Free	Nothing, but it is much slower

Use cloud Jarvis only on screens you are happy to share.

Requirements
Windows 10 (version 2004 or later) or Windows 11
Python 3.12 or newer (developed on 3.14)
Webcam and microphone
About 8 GB RAM
For Jarvis with Claude: an Anthropic API key with credit
Setup
powershell
git clone https://github.com/okyereasante08-afk/visioglide.git
cd visioglide
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env

Then do one of these, or the app will not start:

Use Jarvis: put your ANTHROPIC_API_KEY in .env.
Run without Jarvis: set JARVIS_ENABLED = False in src/handsfree/config.py.

To use another model, change JARVIS_BACKEND to "gemini" (needs GEMINI_API_KEY) or "ollama" (needs Ollama and ollama pull qwen3-vl:2b-instruct).

The face model is included. Speech and wake-word models download on first use. If dictation hears nothing, run experiments\mic_check.py and set MIC_DEVICE in config.py.

Running
powershell
.\.venv\Scripts\python.exe -m handsfree.app
Look at the centre of the screen and hold still.
Press F9 (or Ctrl+Alt+P) to give your head control of the mouse.
Press F7 (or Ctrl+Alt+D) to turn on dwell clicking.

The code and window title still use the earlier name, handsfree.

Action	Keys
Switch cursor mode	F6 or Ctrl+Alt+M
Dwell clicking on/off	F7 or Ctrl+Alt+D
Recalibrate	F8 or Ctrl+Alt+C
Pause/resume	F9, Ctrl+Alt+P or head shake
Quit	F10 or Ctrl+Alt+Q
Safety
Mouse control starts paused and dwell clicking starts off.
Moving the physical mouse pauses head control or stops Jarvis.
PyAutoGUI's screen-corner fail-safe is also on, but moving the mouse usually pauses control first. To quit, use F10.
The cursor freezes if your face is lost. Head shakes cannot be seen then, so use the keys or mouse.
Keep JARVIS_CONFIRM_STEPS = True so every Jarvis action needs your approval.
How it works

Head control: webcam → MediaPipe face landmarks → OpenCV solvePnP head angles → calibration and One Euro smoothing → cursor mapping and assistance → mouse actions.

Jarvis: spoken task → Whisper → screenshot → AI model → safety checks → your nod → action.

Part	Source
Face landmarks	Pretrained: MediaPipe Face Landmarker
Speech recognition	Pretrained: Whisper base.en via faster-whisper
Wake word	Pretrained: openWakeWord hey_jarvis
Jarvis vision model	Pretrained: Claude, Gemini or Qwen3-VL
Head pose, smoothing, button lookup	OpenCV solvePnP, One Euro filter (Casiez et al., 2012), Windows UI Automation
Interaction logic	Developed for this project, with AI coding assistance
Project structure
src/handsfree/          application (app.py is the entry point)
src/handsfree/jarvis/   voice assistant
experiments/            hardware checks and an eye-tracking trial
tests/                  unit tests
models/                 face landmark model
docs/DECISIONS.md       design decisions and informal measurements
Tests
powershell
.\.venv\Scripts\python.exe -m pytest
Limitations
Starting the app, turning on dwell clicking and recalibrating still need a key press.
Settings were tuned on one person and are not saved per user.
It assumes the user can turn and nod their head.
There is no blink, mouth or eyebrow gesture recognition.
Button assistance depends on what each app reports to Windows.
Dictation is English only and untested with a range of Ghanaian accents or impaired speech.
License

MIT. The bundled MediaPipe model is distributed by Google under the Apache License 2.0.
