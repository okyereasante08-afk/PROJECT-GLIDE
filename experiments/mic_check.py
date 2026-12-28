"""Microphone check: lists input devices and shows how loud each one is.

Run:  .venv\\Scripts\\python.exe experiments\\mic_check.py
Talk while it runs. Nothing is saved. A level of exactly 0.0000 on every device usually
means Windows blocks microphone access for desktop apps (Settings > Privacy & security >
Microphone) or the microphone is muted. Put the number of the device that reacts to your
voice into config.MIC_DEVICE (None = Windows default).
"""
import numpy as np
import sounddevice as sd

SECONDS = 3.0


def main():
    apis = sd.query_hostapis()
    print(f"Speak now... each device records {SECONDS:.0f} s in turn.")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1 or apis[d["hostapi"]]["name"] != "MME":
            continue
        rate = int(d["default_samplerate"])
        try:
            a = sd.rec(int(SECONDS * rate), samplerate=rate, channels=1, dtype="float32",
                       device=i)
            sd.wait()
            a = a[:, 0]
            n = rate // 50
            rms = np.sqrt((a[:len(a) // n * n].reshape(-1, n) ** 2).mean(axis=1))
            level = f"median {np.median(rms):.4f}, loudest {rms.max():.4f}"
        except Exception as e:  # device busy or blocked
            level = f"could not open ({str(e)[:60]})"
        print(f"  {i:>2}  {d['name'][:40]:<40} {level}")
    print(f"Windows default input: {sd.default.device[0]}. "
          "Speech is usually 0.02-0.3 (loudest); room noise below 0.01.")


if __name__ == "__main__":
    main()
