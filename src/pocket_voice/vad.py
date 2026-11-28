"""Silero VAD (v5+ ONNX) and a simple end-of-turn segmenter."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pocket_voice.runtime import onnx_session

SAMPLE_RATE = 16_000
FRAME = 512  # samples per VAD frame at 16 kHz (32 ms)
_CONTEXT = 64  # Silero v5 prepends the last 64 samples of the previous frame


class SileroVAD:
    """One per conversation: it carries recurrent state between frames."""

    def __init__(self, model_path: Path) -> None:
        # 2 MB model on 32 ms frames: a GPU round trip would cost more than it saves
        self._sess = onnx_session(model_path, cpu_only=True, threads=1)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 frame."""
        if frame.shape != (FRAME,):
            raise ValueError(f"VAD frame must be {FRAME} samples, got {frame.shape}")
        x = np.concatenate([self._context, frame[np.newaxis, :]], axis=1)
        out, self._state = self._sess.run(
            None,
            {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)},
        )
        self._context = x[:, -_CONTEXT:]
        return float(out[0][0])


class TurnSegmenter:
    """Feeds audio frames through the VAD and returns a full utterance when the user stops."""

    def __init__(
        self,
        vad: SileroVAD,
        threshold: float = 0.5,
        min_silence_ms: int = 600,
        min_speech_ms: int = 250,
        preroll_ms: int = 200,
    ) -> None:
        self._vad = vad
        self._on = threshold
        self._off = max(threshold - 0.15, 0.01)
        frame_ms = FRAME * 1000 // SAMPLE_RATE
        self._frame_ms = frame_ms
        self._silence_frames = max(min_silence_ms // frame_ms, 1)
        self._min_speech_frames = max(min_speech_ms // frame_ms, 1)
        self._preroll_frames = preroll_ms // frame_ms
        self.reset()

    def reset(self) -> None:
        self._vad.reset()
        self._frames: list[np.ndarray] = []
        self._speaking = False
        self._speech_frames = 0
        self._silent = 0
        self._pending = np.zeros(0, dtype=np.float32)

    @property
    def speech_ms(self) -> int:
        """Speech so far in the utterance now open; 0 when nobody is talking."""
        return self._speech_frames * self._frame_ms if self._speaking else 0

    def push(self, audio: np.ndarray) -> list[np.ndarray]:
        """Add 16 kHz mono float32 audio of any length; return finished utterances."""
        self._pending = np.concatenate([self._pending, audio.astype(np.float32, copy=False)])
        done: list[np.ndarray] = []
        while len(self._pending) >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            utterance = self._step(frame)
            if utterance is not None:
                done.append(utterance)
        return done

    def _step(self, frame: np.ndarray) -> np.ndarray | None:
        p = self._vad(frame)
        self._frames.append(frame)
        if not self._speaking:
            if p >= self._on:
                self._speaking = True
                self._speech_frames = 1
                self._silent = 0
            else:
                # keep only the pre-roll while idle
                self._frames = self._frames[-self._preroll_frames :] if self._preroll_frames else []
            return None

        if p >= self._off:
            self._speech_frames += 1
            self._silent = 0
            return None

        self._silent += 1
        if self._silent < self._silence_frames:
            return None

        utterance = np.concatenate(self._frames)
        enough = self._speech_frames >= self._min_speech_frames
        self._frames = []
        self._speaking = False
        self._speech_frames = 0
        self._silent = 0
        return utterance if enough else None
