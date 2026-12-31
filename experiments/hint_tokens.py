"""How much of the Jarvis speech hint (config.JARVIS_VOICE_PROMPT) Whisper actually uses.
faster-whisper keeps only the LAST ~223 tokens of initial_prompt; words before that are
silently dropped. Run after editing the hint:

    .venv\\Scripts\\python.exe experiments\\hint_tokens.py
"""
from faster_whisper import WhisperModel

from handsfree import config


def main():
    m = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
    ids = m.hf_tokenizer.encode(" " + config.JARVIS_VOICE_PROMPT.strip(),
                                add_special_tokens=False).ids
    limit = m.max_length // 2 - 1
    print(f"hint: {len(ids)} tokens, Whisper keeps the last {limit}"
          + ("" if len(ids) <= limit else f" -> the first {len(ids) - limit} are DROPPED"))


if __name__ == "__main__":
    main()
