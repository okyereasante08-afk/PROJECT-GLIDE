# Project GLIDE

**Gesture-Led Interface for Desktop Engagement**

Control a Windows computer with your head and voice, using a standard webcam and microphone.

Undergraduate project (CENG 291, KNUST): *Design and Development of a Low-Cost Hands-Free
Computer Control System Using Head Tracking and Facial Gesture Recognition for Persons with
Upper-Limb Motor Impairments in Ghana.*

> **Status: research prototype.** It has been tested only by the developer, not yet with
> intended users. No claims are made about its effectiveness as an assistive technology.

## Features

### Head control (runs on your laptop)

- **Two cursor modes:** *Absolute* (your head points like a laser pointer) and *Joystick*
  (tilt to move, face forward to stop).
- **Calibration:** look at the screen centre for about 1.5 seconds.
- **Dwell clicking:** hold the cursor still for 0.7 seconds (adjustable) to click, with a
  countdown ring.
- **Pointer assistance:** the cursor is pulled towards buttons, tabs, icons and links, and
  slows briefly after a click.
- **Head gestures:** shake your head to start or pause head control; the first double nod
  turns dwell clicking on. After that, nod twice to start or stop head scrolling (tilt up or
  down to scroll).
- **On-screen tools:** dwell toolbar at the screen edge, scroll pop-up and a large-key
  keyboard.
- **Dictation:** offline speech to text, typed into the active app.

### Jarvis, the voice assistant (optional)

Say "hey Jarvis" (or dwell on the Jarvis button), speak a task ("open Spotify and play
Black Sherif") and nod twice to start. Jarvis looks at the screen and carries out the task
one step at a time. Risky steps (send, post, delete, buy, install) pause for two separate
double nods; a password field stops it. Shake your head or move the mouse to stop it at
any time.

### Evaluation

- **Pointing test:** ISO 9241-9 tapping task measuring throughput, errors and jitter (see
  below).
- **Experimental eye tracker:** separate script, on hold.

## Privacy and cost

| Part | Internet | Cost | What leaves the laptop |
| --- | --- | --- | --- |
| Head control, dictation, wake word | Only to download models the first time | Free | Nothing |
| Jarvis with Claude (default) | Required | Paid per task | Your task, action history and screenshots |
| Jarvis with Gemini | Required | Free tier available | The same; free-tier data may be used by Google |
| Jarvis with Ollama | Not after setup | Free | Nothing, but it is much slower |

Use cloud Jarvis only on screens you are happy to share. The app's own windows (camera
preview, toolbar, overlays) are hidden from Jarvis's screenshots.

## Requirements

- Windows 10 (version 2004 or later) or Windows 11
- Python 3.12 or newer (developed on 3.14)
- Webcam and microphone
- About 8 GB RAM
- For Jarvis with Claude: an Anthropic API key with credit

## Setup

```powershell
git clone https://github.com/okyereasante08-afk/PROJECT-GLIDE.git
cd PROJECT-GLIDE
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env
```

Then do one of these, or the app will not start:

- **Use Jarvis:** put your `ANTHROPIC_API_KEY` in `.env` (never in the code; `.env` is
  git-ignored).
- **Run without Jarvis:** set `JARVIS_ENABLED = False` in
  [`src/handsfree/config.py`](src/handsfree/config.py).

To use another model, change `JARVIS_BACKEND` to `"gemini"` (needs `GEMINI_API_KEY`) or
`"ollama"` (needs [Ollama](https://ollama.com) and `ollama pull qwen3-vl:2b-instruct`).

The face model is included in `models/`. The speech (~145 MB) and wake-word models download
on first use. If dictation hears nothing, run `experiments\mic_check.py` and set
`MIC_DEVICE` in `config.py`.

## Running

```powershell
.\.venv\Scripts\python.exe -m handsfree.app
```

1. Look at the centre of the screen and hold still until calibration finishes.
2. Shake your head (or press F9 / Ctrl+Alt+P) to give your head control of the mouse.
3. Double nod (or press F7 / Ctrl+Alt+D) to turn on dwell clicking.

The code package and window title still use the earlier name, `handsfree` (the repository
was earlier called VisioGlide).

| Action | Keys |
| --- | --- |
| Switch cursor mode | F6 or Ctrl+Alt+M |
| Dwell clicking on / off | F7 or Ctrl+Alt+D |
| Recalibrate | F8 or Ctrl+Alt+C |
| Pause / resume | F9, Ctrl+Alt+P or head shake |
| Quit | F10 or Ctrl+Alt+Q |

### Safety

- Mouse control starts paused and dwell clicking starts off.
- Moving the physical mouse pauses head control or stops Jarvis.
- PyAutoGUI's screen-corner fail-safe is also on, but moving the mouse usually pauses
  control first. To quit, use F10.
- The cursor freezes if your face is lost. Head shakes cannot be seen then, so use the keys
  or mouse.
- Jarvis's risky-step check (`JARVIS_RISK_CHECK`) should stay on. To approve every Jarvis
  step, not only risky ones, set `JARVIS_CONFIRM_STEPS = True`.

All speeds, ranges and dwell times are adjustable in
[`src/handsfree/config.py`](src/handsfree/config.py).

### Pointing test (evaluation)

With the app running (head control and dwell on), in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m handsfree.evaluation.pointing_test --practice
.\.venv\Scripts\python.exe -m handsfree.evaluation.pointing_test --participant P01 --condition absolute-dwell0.7
```

A full-screen ring of targets (ISO 9241-9 multi-directional tapping task): select each
highlighted target as quickly and accurately as you can. A 5 s hold-still check runs
before and after. Results (throughput in bits/s, error rate, movement time, jitter) are
shown at the end and saved in `data/pointing/` (not committed). `--help` lists the options
(target sizes, distances, time-out). Esc ends the session early.

### Eye-tracker experiment (on hold)

```powershell
.\.venv\Scripts\python.exe experiments\eye_tracker.py
```

A 9-point calibration, then a dot follows your gaze. Its accuracy is printed after a
4-point validation. Keep your head still. Development is paused; it is not part of the
main app.

## How it works

**Head control:** webcam → MediaPipe face landmarks → OpenCV solvePnP head angles →
calibration and One Euro smoothing → cursor mapping and assistance → mouse actions
(PyAutoGUI).

**Jarvis:** spoken task → Whisper → screenshot → AI model → safety checks → action (risky
steps wait for your nods).

| Part | Source |
| --- | --- |
| Face landmarks | Pretrained: [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Google, Apache 2.0) |
| Speech recognition | Pretrained: [Whisper](https://github.com/openai/whisper) `base.en` via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| Wake word | Pretrained: [openWakeWord](https://github.com/dscripka/openWakeWord) `hey_jarvis` |
| Jarvis vision model | Pretrained: Claude Haiku 5.5 (cloud), Gemini (cloud) or Qwen3-VL 2B via Ollama (local) |
| Head pose, smoothing, button lookup, pointing-test measures | Standard algorithms: OpenCV solvePnP, One Euro filter (Casiez, Roussel & Vogel, CHI 2012), Windows UI Automation, ISO 9241-9 throughput (Soukoreff & MacKenzie, 2004) |
| Calibration, cursor mapping, dwell clicking, pointer assistance, gestures, scrolling, toolbar, keyboard, safety controls, Jarvis agent loop and risk check | Developed for this project, with AI coding assistance |

Design decisions, informal measurements and open issues are logged in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Project structure

```
src/handsfree/      application (app.py is the entry point)
  jarvis/           voice assistant (agent loop, actions, risk check, model backends)
  evaluation/       pointing test and Fitts'-law measures
experiments/        hardware checks and side experiments (eye tracker, voice, wake word)
tests/              unit tests
models/             face landmark model
docs/DECISIONS.md   design decisions and informal measurements
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Limitations

- Someone still has to start the app (see *Planned* below); recalibrating and quitting
  need a key press.
- Settings are changed by editing `config.py`. They were tuned on one person and are not
  saved per user.
- It assumes the user can turn and nod their head. There is no blink, mouth or eyebrow
  gesture recognition.
- Button assistance depends on what each app reports to Windows.
- Dictation is English only. A vocabulary hint (app names, Ghanaian names) helped the
  developer's accent in small informal checks; it is untested with a range of Ghanaian
  accents, noisy rooms or impaired speech.
- Jarvis's risk check is a word list: it can miss a risky button with an unusual name or
  no name.

## Planned

- **Start automatically at Windows sign-in.** Not done yet, but for the intended users it
  is probably the single most important convenience: a person who cannot use a mouse or
  keyboard should not need someone else to open a terminal and start the app every time
  the computer turns on. With auto-start, sign-in (e.g. Windows Hello face recognition)
  leads straight into head control. Planned via Task Scheduler or the Startup folder,
  with an easy way to turn it off.
- **Settings window** (dwell time, speeds, gestures, Jarvis options) so settings can be
  changed without editing code.
- **Eye tracker:** on hold; accuracy not yet measured.

## License

[MIT](LICENSE). The bundled MediaPipe model in `models/` is distributed by Google under
the Apache License 2.0.
