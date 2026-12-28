"""Jarvis backend check: model access, speed and pointing accuracy (any backend).

Sends a SYNTHETIC test image (a fake page with labelled buttons at known positions),
never your real screen. For each target it asks the backend to click it and reports
whether the click landed inside the button, the model time and tokens.

Run:  .venv\\Scripts\\python.exe experiments\\model_check.py gemini           (config model)
      .venv\\Scripts\\python.exe experiments\\model_check.py gemini gemini-3.6-flash
      .venv\\Scripts\\python.exe experiments\\model_check.py gemini --list    (models your key can use)
      .venv\\Scripts\\python.exe experiments\\model_check.py ollama [model] [--n 6]
      .venv\\Scripts\\python.exe experiments\\model_check.py claude [model] [--n 6]
Gemini needs GEMINI_API_KEY in .env (free tier: requests count against your limits).
Ollama needs the Ollama app running and the model pulled.
Claude needs ANTHROPIC_API_KEY in .env and Console credits (paid per token).
"""
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from handsfree import config
from handsfree.jarvis.actions import ActionError, parse_action
from handsfree.jarvis.screen import Screenshot

W, H = 1280, 720
FONT = "C:/Windows/Fonts/segoeui.ttf"
# (label, rect) - a fake browser page: tabs, address bar, search box, buttons, links
TARGETS = [
    ("New tab +", (330, 8, 380, 40)),
    ("Address bar", (120, 52, 900, 84)),
    ("Search button", (760, 300, 880, 344)),
    ("Images link", (420, 380, 490, 404)),
    ("Sign in button", (1150, 100, 1250, 136)),
    ("Close window X", (1235, 8, 1272, 40)),
]


def draw_page():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 16)
    big = ImageFont.truetype(FONT, 44)
    d.rectangle((0, 0, W, 46), fill="#dee1e6")
    d.rectangle((10, 8, 320, 46), fill="white")
    d.text((22, 16), "KNUST - Search", fill="black", font=f)
    d.text((345, 10), "+", fill="black", font=ImageFont.truetype(FONT, 24))
    d.text((1245, 10), "X", fill="black", font=ImageFont.truetype(FONT, 20))
    d.rectangle((0, 46, W, 90), fill="#f1f3f4")
    d.rounded_rectangle((120, 52, 900, 84), 16, fill="white", outline="#c0c0c0")
    d.text((140, 58), "Search or type a web address", fill="#777777", font=f)
    d.text((500, 180), "Seekly", fill="#1a73e8", font=big)
    d.rounded_rectangle((330, 250, 950, 290), 20, fill="white", outline="#999999")
    d.rounded_rectangle((760, 300, 880, 344), 8, fill="#1a73e8")
    d.text((775, 310), "Search", fill="white", font=f)
    d.rounded_rectangle((400, 300, 560, 344), 8, fill="#f1f3f4")
    d.text((415, 310), "I'm feeling lucky", fill="black", font=f)
    for x, word in ((340, "All"), (420, "Images"), (510, "News"), (590, "Maps")):
        d.text((x, 380), word, fill="#1a0dab", font=f)
    d.rounded_rectangle((1150, 100, 1250, 136), 8, fill="#1a73e8")
    d.text((1172, 107), "Sign in", fill="white", font=f)
    return img


def main():
    args = sys.argv[1:]
    n = len(TARGETS)
    if "--n" in args:
        i = args.index("--n")
        n = int(args[i + 1])
        del args[i:i + 2]
    name = args.pop(0) if args else config.JARVIS_BACKEND
    if args[:1] == ["--list"]:
        from google import genai
        from handsfree.jarvis.keys import get_key
        client = genai.Client(api_key=get_key("GEMINI_API_KEY"))
        for m in client.models.list():
            if "generateContent" in (m.supported_actions or []) or not m.supported_actions:
                print(m.name.removeprefix("models/"))
        return
    if name == "gemini":
        from handsfree.jarvis.backends.gemini import GeminiBackend
        backend = GeminiBackend(**({"model": args[0]} if args else {}))
        about = f"thinking {backend.thinking_level}"
    elif name == "ollama":
        from handsfree.jarvis.backends.ollama import OllamaBackend
        backend = OllamaBackend(**({"model": args[0]} if args else {}))
        about = "local CPU (first request also loads the model)"
    elif name == "claude":
        from handsfree.jarvis.backends.claude import ClaudeBackend
        backend = ClaudeBackend(**({"model": args[0]} if args else {}))
        about = f"effort {backend.effort} (paid: ~$0.001 per target with Haiku 5.5)"
    else:
        sys.exit(f"unknown backend {name!r}")
    img = draw_page()
    # Same size the app would send this backend (e.g. Ollama: smaller, faster on a CPU).
    sw, sh = getattr(backend, "shot_max", None) or (W, H)
    k = min(sw / W, sh / H, 1.0)
    if k < 1.0:
        img = img.resize((round(W * k), round(H * k)), Image.LANCZOS)
    out = config.JARVIS_LOG_DIR / "model_check_page.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    shot = Screenshot(img, img.size, time.time(), 0.0)
    print(f"{name} model {backend.model}, {about}, image {img.size[0]}x{img.size[1]}; "
          f"test page saved to {out}")
    hits = 0
    for label, rect in TARGETS[:n]:
        x0, y0, x1, y1 = (round(v * k) for v in rect)
        t0 = time.perf_counter()
        try:
            d = backend.next_action(f"Click the '{label}'.", shot, [])
        except Exception as e:  # show API errors (bad key, quota, unknown model) plainly
            print(f"  {label:<16} API error: {type(e).__name__}: {str(e)[:300]}")
            continue
        dt = time.perf_counter() - t0
        try:
            if d.error:
                raise ActionError(d.error)
            a = parse_action(d.action, shot.size)
            ok = a.x is not None and x0 <= a.x <= x1 and y0 <= a.y <= y1
            hits += ok
            where = f"({a.x}, {a.y})" if a.x is not None else a.describe()
            print(f"  {label:<16} {'HIT ' if ok else 'MISS'} {a.kind} {where:<12} "
                  f"{dt:4.1f} s  tokens in/out {d.input_tokens}/{d.output_tokens}")
        except ActionError as e:
            print(f"  {label:<16} INVALID ({e}); raw: {d.raw[:100]!r}")
        if name == "gemini":
            time.sleep(1.0)   # stay gentle with free-tier per-minute limits
    print(f"Hits: {hits}/{n}")


if __name__ == "__main__":
    main()
