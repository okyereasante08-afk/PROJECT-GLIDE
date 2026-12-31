"""Central settings. Change values here rather than inside modules."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

CAMERA_INDEX = 0
FRAME_WIDTH = 640    # low resolution keeps CPU load manageable on an 8 GB laptop
FRAME_HEIGHT = 480
MIRROR = True        # flip horizontally so the preview behaves like a mirror

# Face Landmarker confidence thresholds (0-1). Lower = detects more easily, more false positives.
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# --- Calibration (neutral pose) ---
CALIB_SAMPLES = 45        # frames of steady head needed (~1.5 s at 30 FPS)
CALIB_MAX_STD_DEG = 1.0   # head counts as "steady" if yaw/pitch std stays below this

# --- Absolute cursor mapping ---
# Head rotation (degrees from neutral) needed to reach the screen edge.
# Smaller = more sensitive. Adjustable at runtime; defaults are a starting guess, not
# measured comfortable ranges (see docs/DECISIONS.md).
YAW_RANGE_DEG = 25.0      # was 20, then 25: developer still found it too fast (2026-12-19)
PITCH_RANGE_DEG = 21.0    # was 15, then 19
MIN_RANGE_DEG = 5.0
MAX_RANGE_DEG = 45.0

# --- Smoothing (One Euro filter, applied to yaw/pitch in degrees) ---
SMOOTH_MIN_CUTOFF = 0.8   # Hz. Lower = steadier at rest, but more lag
SMOOTH_BETA = 0.20        # Higher = less lag during fast head movement
SMOOTH_D_CUTOFF = 1.0     # Hz. Cutoff for the internal speed estimate (rarely changed)

# --- Safety ---
# If the physical mouse ends up this many pixels away from where HandsFree last put the
# cursor, someone is using the real mouse: head control pauses automatically.
TAKEOVER_PX = 30

# --- Dwell clicking ---
# Starting values, not validated with users. Suitable dwell times vary a lot per person.
DWELL_TIME_S = 0.7        # how long the cursor must rest before clicking (developer: 1.0 s too
                          # slow, 0.5 s too fast, 2026-12-19)
DWELL_TIME_MIN_S = 0.3
DWELL_TIME_MAX_S = 3.0
DWELL_RADIUS_PX = 35      # cursor may wander this far and still count as "resting"
DWELL_CLICK_SOUND = True
# Head turned beyond this multiple of the mapping range = "looking away": no dwell clicks.
LOOK_AWAY_FACTOR = 1.3

# --- Cursor mode ---
CURSOR_MODE = "absolute"      # "absolute" (pointer) or "joystick" (relative)
# Joystick: tilt inside the dead zone = no movement; full speed reached at the range angle.
JOY_DEADZONE_DEG = 3.0        # was 4: joystick felt slow/clunky (2026-12-19)
JOY_YAW_RANGE_DEG = 15.0
JOY_PITCH_RANGE_DEG = 12.0
JOY_MAX_SPEED_PX_S = 1400.0   # was 1000
JOY_EXPONENT = 1.5            # >1 makes small tilts slow and precise (was 1.7)
JOY_LOOK_AWAY_FACTOR = 2.0    # beyond this x range the cursor freezes (looking away)

# --- Pointer assistance ---
POST_CLICK_SLOW_S = 1.2       # after a click, limit cursor speed for this long
SLOW_MAX_SPEED_PX_S = 250.0
ATTRACT_STRENGTH = 0.5        # absolute mode: pull this fraction of the way to a target's centre
ATTRACT_RATE_PER_S = 4.0      # joystick mode: how fast the cursor drifts to a target's centre
ATTRACT_MARGIN_PX = 20        # start attracting slightly before the cursor reaches the target
TARGET_MAX_W_PX = 700         # ignore "targets" bigger than this (whole panes, documents)
TARGET_MAX_H_PX = 200
TARGET_PROBE_HZ = 12          # UI Automation lookups per second (each takes ~10-60 ms)

# --- Scrolling ---
SCROLL_INTERVAL_S = 0.12      # one wheel notch every this many seconds while scrolling
SCROLL_DELTA = 120            # one standard mouse-wheel notch
SCROLL_POPUP_TIMEOUT_S = 15   # close the scroll pop-up after this long without use

# --- Head-scroll mode (double nod) ---
NOD_SCROLL_ENABLED = True
NOD_AMPLITUDE_DEG = 7.0       # a nod must move the head at least this far (pitch)
NOD_MAX_DURATION_S = 0.8      # ...and come back within this time
NOD_WINDOW_S = 2.0            # two nods within this time = double nod
NOD_BASELINE_TAU_S = 1.0      # how quickly the "resting pitch" follows slow head movement
HEAD_SCROLL_DEADZONE_DEG = 4.0   # tilt smaller than this = no scrolling
HEAD_SCROLL_RANGE_DEG = 15.0     # tilt for full scroll speed
HEAD_SCROLL_MAX_NOTCHES_S = 10.0 # wheel notches per second at full tilt
HEAD_SCROLL_EXPONENT = 1.5       # >1: small tilts scroll slowly

# --- Head shake (quick left-right-left) ---
# Toggles pause/resume of head control; while Jarvis runs, it stops Jarvis instead.
SHAKE_ENABLED = True
SHAKE_AMPLITUDE_DEG = 8.0     # each swing must turn the head at least this far (yaw)
SHAKE_MAX_DURATION_S = 0.6    # ...and come back within this time
SHAKE_COUNT = 3               # alternating swings needed (left-right-left or right-left-right)
SHAKE_WINDOW_S = 1.5          # ...all within this time
SHAKE_BASELINE_TAU_S = 1.0
# Axis check: a gesture only counts if its own axis moved at least this many times as much
# as the other (pitch vs yaw) while it was made. A strong nod also wobbles the measured yaw,
# which was taken for a shake (developer, 2026-12-30), so the shake rule is strict; the nod
# rule only asks for more up-down than side-to-side. Starting values, not tuned with users.
SHAKE_AXIS_DOMINANCE = 1.5
NOD_AXIS_DOMINANCE = 1.0

# --- Jarvis safety ---
JARVIS_ENABLED = True         # show the Jarvis toolbar button
JARVIS_BACKEND = "claude"     # "fake" (scripted, no model) | "gemini" | "ollama" | "claude"
JARVIS_MAX_STEPS = 15         # Jarvis stops after this many model calls
JARVIS_VOICE_TASK = True      # Jarvis button: speak the task (False: use the demo task)
JARVIS_DEMO_TASK = "open Chrome and search for KNUST"   # used when voice is off/unavailable
# Spoken tasks: example sentence given to Whisper (initial_prompt) so app names in it are
# recognised more readily. "Notepad" was heard as "mood spot"/"nude pad" (2026-12-30);
# "Chrome" alone as "from", "MS Word" as "MS-WET", "MS Paint" as "MS-Pins" (2026-12-31).
# Add the apps you use. Only for Jarvis tasks, not for normal dictation.
# Ghanaian names, apps and spoken shortcuts added 2026-12-31 from a Gemini candidate list
# (experiments/suggest_hint_words.py; unmeasured guesses, picked by hand). Whisper keeps
# only the last ~223 tokens: check with experiments/hint_tokens.py (180 on 2026-12-31).
JARVIS_VOICE_PROMPT = ("Open Notepad. Open Chrome and search for Gemini AI. Open Google "
                       "Chrome and search YouTube for Ghana music. Open MS Word, MS Paint, "
                       "MS Excel. Open File Explorer, Settings, Microsoft Word, Excel, "
                       "PowerPoint, WhatsApp, Spotify, Calculator, Paint, Outlook, Gmail. "
                       "Type hello, then close it with Alt plus F4. Open Spotify and play "
                       "Kweku the Traveller by Black Sherif, and Dua Lipa. Press Control C, "
                       "Control V, Control Z, Control A, Control S, Alt plus Tab. Play "
                       "Sarkodie, Stonebwoy, Shatta Wale, King Promise, Kuami Eugene, Gyakie, "
                       "KiDi, Camidoh. Search for Accra, Kumasi, KNUST, Legon. Open MoMo, "
                       "Jumia, Hubtel, Bolt, Yango, GhanaWeb, MyJoyOnline.")
JARVIS_TASK_CONFIRM_S = 20.0  # spoken task shown this long for a nod (start) or shake (cancel)
JARVIS_SETTLE_S = 1.0         # pause after each action so the screen can react
# ...longer after clicks and Enter, which often open apps or pages. Live run 2026-12-31:
# after 1 s Chrome had not appeared yet, so the model clicked the taskbar as well.
JARVIS_SETTLE_LONG_S = 2.5
# Without step confirmation: show the marker this long before a click, so the user can
# see where Jarvis is about to act (and shake / F9 / grab the mouse to stop it).
JARVIS_PREVIEW_S = 0.7
JARVIS_MODEL_TIMEOUT_S = 30   # per model: then try the next fallback model
# Gemini: model id from https://aistudio.google.com/docs/pricing (free tier, checked
# 2026-12-24). Run experiments/model_check.py gemini --list to see which models your key can use.
JARVIS_GEMINI_MODEL = "gemini-helium"
# Tried in order when the model above is overloaded (503) or rate-limited (429).
JARVIS_GEMINI_FALLBACKS = ["gemini-3.6-flash", "gemini-3.8-flash"]
JARVIS_GEMINI_THINKING = "low"   # minimal | low | medium | high: more = slower, more tokens
# Ollama (local, CPU): app installed in D:\Ollama, models in OLLAMA_MODELS (D:).
# Model tag from https://ollama.com/library/qwen3-vl (2B, ~1.9 GB, fits 8 GB RAM).
JARVIS_OLLAMA_MODEL = "qwen3-vl:2b-instruct"
JARVIS_OLLAMA_URL = "http://localhost:11434"
JARVIS_OLLAMA_TIMEOUT_S = 600    # CPU inference is slow; first call also loads the model
JARVIS_OLLAMA_KEEP_ALIVE = "10m" # keep the model in RAM between steps
JARVIS_OLLAMA_NUM_CTX = 4096     # context window: screenshot + prompt fit; larger = more RAM
JARVIS_OLLAMA_SHOT_MAX = (960, 540)  # smaller screenshots for the local model: fewer image
                                     # tokens on a slow CPU (1280x720 took ~100 s/step live)
# Claude (paid API, key ANTHROPIC_API_KEY in .env). Model and computer-use toolset from
# platform.claude.com docs (checked 2026-12-28): Haiku 5.5 = current Haiku, GA toolset.
JARVIS_CLAUDE_MODEL = "claude-haiku-5-5"
JARVIS_CLAUDE_EFFORT = "low"     # low | medium | high: thinking depth (more = slower, dearer)
JARVIS_CLAUDE_MAX_TOKENS = 4096  # per reply, incl. thinking
JARVIS_CLAUDE_TIMEOUT_S = 60
JARVIS_FREE_BACKENDS = {"fake", "ollama", "gemini"}   # cost 0 (Gemini: while on free tier)
JARVIS_DRY_RUN = False        # True: only SHOW where Jarvis would act, never click/type
# Confirm each step: Jarvis shows the marker and waits; double nod = do it, head shake = stop.
# Replaced dry run for live testing (developer's choice, 2026-12-28). Turned OFF on
# 2026-12-31 (developer: "do the action without me babysitting it"): Jarvis now acts on
# its own after the spoken task is confirmed. Still stops on shake, F9, the physical
# mouse, the step limit, a repeated action, or (model rule) before risky actions.
# Jarvis captions: a banner at the top of the screen (the Start menu covers the middle and
# bottom, above every always-on-top window). Larger font = easier to read from further away.
JARVIS_BANNER_FONT = 15
JARVIS_BANNER_MAX_W = 900     # px; never more than half the screen
JARVIS_BANNER_MAX_CHARS = 400
JARVIS_CONFIRM_STEPS = False
JARVIS_CONFIRM_TIMEOUT_S = 60.0  # no nod within this time = stop
# Stage 9 (jarvis/risk.py): even without step confirmation, actions that look risky
# (click "Send"/"Delete"/"Pay"..., Enter in a chat app, Delete key, card numbers) wait
# for a double nod; typing into a password field always stops the task.
JARVIS_RISK_CHECK = True
JARVIS_RISK_CONFIRM_S = 30.0     # no nod within this time = stop
JARVIS_RISK_NODS = 2             # double nods needed for a risky action (developer's choice)
JARVIS_RISK_NOD_GAP_S = 1.0      # nods ignored this long between them (one long nod != two)
JARVIS_MAX_REPEATS = 3        # same action this many times in a row = stuck, stop
JARVIS_CAMERA_FPS = 10        # camera loop rate while Jarvis runs (frees CPU for the model;
                              # enough for shake and nod detection)
JARVIS_MAX_TYPE_CHARS = 300   # longest text one "type" action may enter
JARVIS_TYPE_CHUNK = 10        # characters typed between stop checks
JARVIS_MAX_SCROLL = 15        # most wheel notches one "scroll" action may send
JARVIS_MAX_WAIT_S = 5.0       # longest "wait" action
JARVIS_SHOT_MAX = (1280, 800) # screenshots are downscaled to fit this (fewer tokens, faster)
JARVIS_LOG_DIR = PROJECT_ROOT / "data" / "jarvis_logs"   # git-ignored
JARVIS_SAVE_SHOTS = False     # also save each step's screenshot there (may hold private info)
# Model prices in USD per million tokens: (input, output). Only add values copied from the
# provider's official pricing page, with the date checked. Unknown model = cost left blank.
# (input, output) USD per million tokens, only from official pricing pages.
# Claude Haiku 5.5: https://platform.claude.com/docs/en/about-claude/pricing, checked
# 2026-12-28, prompts up to 100,000 tokens (Jarvis prompts are ~6-7k).
JARVIS_PRICES_USD_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50)}

# --- On-screen keyboard ---
KEY_DWELL_TIME_S = 0.85       # seconds per key (None = same as the click dwell time)
KEY_HEIGHT_PX = 72
KEYBOARD_MAX_W_PX = 1500

# --- Dictation (speech to text, faster-whisper) ---
WHISPER_MODEL = "base.en"     # English-only. "tiny.en" = faster/less accurate, "small.en" = slower/better
DICTATION_MAX_S = 30.0        # recording stops by itself after this long
# Microphone: None = PortAudio's default; or a device number/name from
# experiments/mic_check.py. "Microsoft Sound Mapper" follows the mic chosen in Windows
# sound settings; the default here (AMD mic array) recorded near-silence (2026-12-30).
MIC_DEVICE = "Microsoft Sound Mapper - Input"
# Spoken Jarvis tasks: recording ends by itself when the user stops talking.
# Starting values, not tuned with users (slow or soft speakers may need longer/lower).
VOICE_SILENCE_S = 1.8         # quiet this long after speaking = finished. Was 1.2: cut
                              # the developer off mid-sentence (2026-12-30)
VOICE_NO_SPEECH_S = 6.0       # nothing said within this time = give up
VOICE_MAX_S = 15.0            # longest spoken task
VOICE_NOISE_FACTOR = 3.0      # speech = this many times louder than the room noise...
VOICE_MIN_RMS = 0.005         # ...and at least this loud (0..1 full scale). Was 0.01:
                              # developer's speech peaked at only ~0.025, room ~0.000
                              # (mic_check, 2026-12-30)
# Wake word (openWakeWord, pretrained "hey_jarvis"): say it to start a spoken Jarvis task.
# Starting values, not tuned with users; check with experiments/wake_check.py.
WAKE_ENABLED = True
WAKE_MODEL = "hey_jarvis"
WAKE_THRESHOLD = 0.5          # score 0..1 (openWakeWord's suggested default)
WAKE_FRAMES = 1               # frames in a row at/above the threshold (80 ms each)
WAKE_COOLDOWN_S = 3.0         # ignore further detections for this long
