"""Tests for EndOfSpeech (when a spoken Jarvis task is over). Loudness traces are
synthetic (20 ms blocks), not recorded from users."""
from handsfree.speech import EndOfSpeech

DT = 0.02


def run(levels, **kw):
    """Feed (rms, seconds) segments; return the time it ended, or None."""
    e, t = EndOfSpeech(silence_s=1.2, no_speech_s=6.0, max_s=15.0, **kw), 0.0
    for rms, seconds in levels:
        for _ in range(round(seconds / DT)):
            t += DT
            if e.update(rms, t, DT):
                return round(t, 2)
    return None


QUIET, VOICE = 0.003, 0.08


def near(end, expected):
    """Within one 20 ms audio block (time is summed in floating point)."""
    return end is not None and abs(end - expected) <= DT + 1e-6


def test_ends_after_a_pause_following_speech():
    end = run([(QUIET, 0.5), (VOICE, 2.0), (QUIET, 3.0)])
    assert end is not None and 3.6 <= end <= 3.8      # 0.5 + 2.0 + 1.2 s of quiet


def test_short_pauses_between_words_do_not_end_it():
    words = [(VOICE, 0.4), (QUIET, 0.5)] * 4            # pauses of 0.5 s < 1.2 s
    end = run([(QUIET, 0.5)] + words + [(QUIET, 3.0)])
    assert end is not None and end > 0.5 + 4 * 0.9      # only after the last word


def test_gives_up_when_nobody_speaks():
    assert near(run([(QUIET, 10.0)]), 6.0)


def test_a_click_is_not_speech():
    assert near(run([(QUIET, 0.5), (VOICE, 0.06), (QUIET, 10.0)]), 6.0)  # 60 ms < 0.2 s


def test_noisy_room_raises_the_threshold():
    noisy = 0.03                                        # fan / street noise
    assert near(run([(noisy, 10.0)]), 6.0)                 # noise alone is not speech
    end = run([(noisy, 0.5), (0.2, 1.5), (noisy, 3.0)])
    assert end is not None and end < 4.0


def test_maximum_length():
    assert near(run([(QUIET, 0.5), (VOICE, 20.0)]), 15.0)
