import numpy as np

from pocket_voice.model import _split_point
from pocket_voice.vad import FRAME, TurnSegmenter


class FakeVAD:
    """Treats any frame with non-zero samples as speech."""

    def reset(self) -> None:
        pass

    def __call__(self, frame: np.ndarray) -> float:
        return 1.0 if np.any(frame) else 0.0


def _frames(n: int, speech: bool) -> np.ndarray:
    return np.full(n * FRAME, 0.1 if speech else 0.0, dtype=np.float32)


def test_segmenter_returns_utterance_after_silence_window():
    seg = TurnSegmenter(FakeVAD(), min_silence_ms=320, min_speech_ms=96, preroll_ms=64)
    assert seg.push(_frames(5, False)) == []
    assert seg.push(_frames(20, True)) == []
    assert seg.push(_frames(9, False)) == []  # 288 ms of silence: still listening
    (utt,) = seg.push(_frames(1, False))  # 320 ms closes the turn
    # 2 pre-roll frames, 20 speech frames, 10 silence frames
    assert len(utt) == (2 + 20 + 10) * FRAME


def test_segmenter_drops_blips_shorter_than_min_speech():
    seg = TurnSegmenter(FakeVAD(), min_silence_ms=96, min_speech_ms=256)
    assert seg.push(np.concatenate([_frames(2, True), _frames(5, False)])) == []


def test_segmenter_handles_odd_chunk_sizes():
    seg = TurnSegmenter(FakeVAD(), min_silence_ms=96, min_speech_ms=64, preroll_ms=0)
    audio = np.concatenate([_frames(10, True), _frames(5, False)])
    out = []
    for i in range(0, len(audio), 333):
        out += seg.push(audio[i : i + 333])
    assert len(out) == 1


def test_split_point_sentence_and_clause():
    assert _split_point("Sure thing. And") == len("Sure thing. ")
    assert _split_point("Sure thing") is None
    long_clause = "Bring your insurance card and a list of medicines, plus"
    assert _split_point(long_clause) == long_clause.index("plus")
    assert _split_point("Well, ok") is None  # too short to split on a comma
