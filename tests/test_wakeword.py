"""Wake-word logic developed for this project (no model or microphone needed)."""
import numpy as np

from handsfree.wakeword import FRAME, FrameBuffer, WakeTrigger


def test_frame_buffer_hands_out_whole_int16_frames():
    buf = FrameBuffer()
    assert buf.push(np.zeros(FRAME - 1)) == []
    frames = buf.push(np.full(FRAME + 10, 0.5))
    assert len(frames) == 2                           # (FRAME-1) + (FRAME+10) = 2 frames + 9
    assert frames[0].dtype == np.int16 and frames[0].size == FRAME
    assert frames[0][0] == 0 and frames[0][-1] == int(0.5 * 32767)
    assert buf.push(np.zeros(FRAME - 10)) == []       # 9 + FRAME-10 = one short
    assert len(buf.push(np.zeros(1))) == 1


def test_frame_buffer_clips_and_clears():
    buf = FrameBuffer()
    (frame,) = buf.push(np.full(FRAME, 2.0))
    assert frame.max() == 32767
    buf.push(np.zeros(FRAME // 2))
    buf.clear()
    assert buf.push(np.zeros(FRAME // 2)) == []


def test_trigger_fires_once_per_utterance_then_cools_down():
    trig = WakeTrigger(threshold=0.5, frames=1, cooldown_s=3.0)
    assert not trig.update(0.2, 0.0)
    assert trig.update(0.9, 0.08)
    assert not trig.update(0.9, 0.16)      # same utterance, still high
    assert not trig.update(0.9, 3.0)       # still cooling down
    assert trig.update(0.9, 3.2)
    assert trig.best == 0.9


def test_trigger_needs_frames_in_a_row():
    trig = WakeTrigger(threshold=0.5, frames=3, cooldown_s=0.0)
    assert not trig.update(0.6, 0.0)
    assert not trig.update(0.6, 0.1)
    assert not trig.update(0.1, 0.2)       # broken run starts again
    assert not trig.update(0.6, 0.3)
    assert not trig.update(0.6, 0.4)
    assert trig.update(0.6, 0.5)


def test_trigger_reset_forgets_partial_run():
    trig = WakeTrigger(threshold=0.5, frames=2, cooldown_s=0.0)
    trig.update(0.7, 0.0)
    trig.reset()
    assert not trig.update(0.7, 0.1)
    assert trig.update(0.7, 0.2)
