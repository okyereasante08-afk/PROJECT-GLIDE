"""Ask Gemini for words that the speech hint (config.JARVIS_VOICE_PROMPT) could include:
Ghanaian names, places, apps and words, spoken keyboard shortcuts, and computer words
that Whisper may mis-hear in a Ghanaian accent.

The answer is only a CANDIDATE list (a language model's guess, not measured): Whisper
keeps only ~223 tokens of the hint, so pick the few that matter, then check them with
experiments/voice_check.py, and the hint's size with experiments/hint_tokens.py.
Prints the list only; nothing is saved.

Run:  .venv\\Scripts\\python.exe experiments\\suggest_hint_words.py
Needs GEMINI_API_KEY in .env (one text request, free tier).
"""
import json
import re

from handsfree import config
from handsfree.jarvis.backends.gemini import GeminiBackend

QUESTION = """A Windows voice assistant in Ghana uses Whisper (base.en) to transcribe
short spoken computer tasks such as "Open Spotify and play Kweku the Traveller by Black
Sherif" or "close it with Alt plus F4". Whisper often mis-hears Ghanaian names and some
English words in a Ghanaian accent (examples seen: "Black Sheriff" for Black Sherif,
"Quaker Quaker Quaker" for Kweku, "all plus F4" for Alt plus F4, "mood spot" for Notepad).

List words and phrases worth adding to Whisper's initial_prompt, in these categories:
1. artists: popular Ghanaian musicians (correct spelling), and a few hit songs
2. places: Ghanaian cities, universities, well-known places
3. apps_sites: apps and websites popular in Ghana (payments, shopping, transport, news)
4. words: Ghanaian English or Twi words people would say in a computer task
5. shortcuts: keyboard shortcuts as people SAY them (e.g. "Control C", "Alt plus Tab")
6. misheard: common computer/English words likely mis-heard in a Ghanaian accent

At most 12 per category, most useful first. Correct spelling only; do not invent names.
Reply with JSON only: {"artists": [{"term": "...", "note": "..."}], "places": [...], ...}
note = why it is useful or what it may be mis-heard as (short)."""


def main():
    b = GeminiBackend()
    request = dict(model=b.model, input=[{"type": "text", "text": QUESTION}],
                   generation_config={"thinking_level": "low", "max_output_tokens": 4096},
                   store=False, timeout=90)
    model, reply = b._create(request)
    text = reply.output_text or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0) if m else text)
    except json.JSONDecodeError:
        print(f"Could not read the reply as JSON ({model}):\n{text}")
        return
    print(f"Candidates from {model} (unchecked suggestions):")
    for cat, items in data.items():
        print(f"\n{cat}:")
        for it in items:
            print(f"  {it.get('term', '')!s:32} {it.get('note', '')}")


if __name__ == "__main__":
    main()
