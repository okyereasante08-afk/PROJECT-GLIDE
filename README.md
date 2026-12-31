# VisioGlide

Hands-free computer control for Windows using a standard laptop webcam: move the cursor
with your head, click by resting the cursor on a target, scroll with a head nod, and type
with an on-screen keyboard or your voice.

Undergraduate project (CENG 291): *Design and Development of a Low-Cost Hands-Free Computer
Control System Using Head Tracking and Facial Gesture Recognition for Persons with
Upper-Limb Motor Impairments in Ghana.*

> **Status: research prototype.** It has been tested only by the developer, not yet with
> intended users. No claims are made about its effectiveness as an assistive technology.

## Features

- **Head-controlled cursor** in two modes: *Absolute* (the head points like a laser
  pointer) and *Joystick* (tilting the head moves the cursor; facing forward stops it).
- **Automatic calibration:** look at the screen centre for about 1.5 s.
- **Dwell clicking:** hold the cursor still to click (0.7 s by default), with a countdown ring.
- **Pointer assistance:** the cursor is pulled toward buttons, tabs, icons and links, and
  slows briefly after each click.
- **Dwell toolbar** at the screen edge: Scroll, Keyboard, Dictate and Mode.
- **Head gestures:** shake the head to start or pause head control; the first double nod
  turns dwell clicking on.
- **Head scrolling:** after that, nod twice, then tilt the head up or down to scroll; nod
  twice to stop. A scroll pop-up (Up / Stop / Down) is also available.
- **On-screen keyboard** with large keys operated by dwell.
- **Dictation:** offline speech-to-text that types into the active app.
- **Jarvis (optional AI mode):** say "hey Jarvis" and a task ("open Spotify and play Black
  Sherif"); after a double nod, a vision-language model operates the computer step by step.
  Risky steps (send, delete, pay...) wait for two double nods; password fields stop it.
- **Safety controls:** starts paused; global pause and emergency-stop hotkeys; head control
  pauses when the physical mouse is used; the cursor freezes when the face is lost.
- **Pointing test** for evaluation (Fitts'-law throughput, errors, jitter; see below).
- **Experimental eye tracker** (separate script; on hold, see below).

Head control, dwell clicking, dictation and the wake word run locally on the CPU: no GPU,
internet connection (after first setup) or paid service is needed. Only Jarvis uses a
cloud model (Claude or Gemini, which needs an API key and sends screenshots), unless the
local Ollama model is chosen.

## Requirements

- Windows 10 or 11 (uses Windows-specific APIs)
- Python 3.12 or newer (developed on 3.14)
- A webcam; a microphone for dictation
- About 8 GB RAM is enough

## Setup

```powershell
git clone https://github.com/okyereasante08-afk/visioglide.git
cd visioglide
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The face model is included in `models/`. The speech model (~145 MB) downloads
automatically the first time the app starts.

## Running

```powershell
.\.venv\Scripts\python.exe -m handsfree.app
```

1. Look at the centre of the screen and hold still until calibration finishes.
2. Shake your head (or press **Ctrl+Alt+P** / F9) to give the head control of the mouse.
3. Double nod (or press **Ctrl+Alt+D** / F7) to turn on dwell clicking.

| Action | Hotkey |
| --- | --- |
| Switch Absolute / Joystick mode | Ctrl+Alt+M or F6 |
| Dwell clicking on / off | Ctrl+Alt+D or F7 |
| Recalibrate | Ctrl+Alt+C or F8 |
| Pause / resume mouse control | Ctrl+Alt+P or F9 |
| Emergency stop (quit) | Ctrl+Alt+Q or F10 |

Moving the physical mouse pauses head control; moving it into a screen corner stops the
app. All speeds, ranges and dwell times are adjustable in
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

Webcam → face landmarks (MediaPipe) → head pose (OpenCV solvePnP) → calibration and
smoothing (One Euro filter) → cursor mapping → pointer assistance → dwell clicking and
on-screen controls → mouse and keyboard events (PyAutoGUI).

| Part | Source |
| --- | --- |
| Face landmark detection | Pretrained: [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Google, Apache 2.0) |
| Speech recognition | Pretrained: [Whisper](https://github.com/openai/whisper) `base.en` via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| Wake word ("hey Jarvis") | Pretrained: [openWakeWord](https://github.com/dscripka/openWakeWord) `hey_jarvis` |
| Jarvis screen understanding | Pretrained vision-language models: Claude Haiku 5.5 (cloud), Gemini (cloud) or Qwen3-VL 2B via Ollama (local) |
| Jarvis agent loop, action checks, risk check, stop logic | Developed in this project |
| Head-pose solver, smoothing, UI element lookup, pointing-test measures | Standard algorithms: OpenCV solvePnP, One Euro filter (Casiez, Roussel & Vogel, CHI 2012), Windows UI Automation, ISO 9241-9 throughput (Soukoreff & MacKenzie, 2004) |
| Calibration, cursor mapping, dwell clicking, pointer assistance, nod detection, head scrolling, toolbar, keyboard, safety controls | Developed in this project |

Design decisions, informal measurements and open issues are logged in
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Project structure

```
src/handsfree/      application package (app.py is the entry point)
  jarvis/           AI mode (agent loop, actions, risk check, model backends)
  evaluation/       pointing test and Fitts'-law measures
experiments/        side experiments and checks (eye tracker, voice, wake word, models)
tests/              unit tests
models/             MediaPipe face landmark model
docs/               design decisions and open issues
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Limitations

- Someone still has to start the app (see *Planned* below), and quitting needs a hotkey.
- Settings are changed by editing `config.py`; a settings window is planned.
- Default settings were tuned on one person; users will likely need different values.
- Dwell clicking and head movement do not suit every user; some users cannot nod or shake.
- Target attraction only works in apps that expose Windows UI Automation information.
- Dictation is English-only. A vocabulary hint (app names, Ghanaian names) helped the
  developer's accent in small informal checks; accuracy with other speakers, noisy rooms
  or impaired speech has not been tested.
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
