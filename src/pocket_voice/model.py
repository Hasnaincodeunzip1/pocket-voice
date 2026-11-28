"""VoiceModel: one loadable unit wrapping VAD -> STT -> LLM -> TTS.

The package directory holds every weight file plus ``config.json``. ``VoiceModel.load(dir)``
loads the shared engines once; each call gets its own ``Conversation`` (history + VAD state).
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pocket_voice.llm import LLM, LocalLLM, ServerLLM
from pocket_voice.runtime import onnx_session
from pocket_voice.stt import MoonshineSTT
from pocket_voice.vad import SAMPLE_RATE, SileroVAD, TurnSegmenter

# Flush text to TTS at a sentence end, or at a clause break once the buffer is long enough.
_SENTENCE_END = re.compile(r"[.!?]['\")\]]*\s")
_CLAUSE_END = re.compile(r"[,;:]\s")
_CLAUSE_MIN_CHARS = 40


@dataclass
class Event:
    kind: str  # "user_text" | "assistant_text" | "audio" | "turn_done"
    text: str = ""
    audio: np.ndarray | None = None  # float32 mono at VoiceModel.output_sample_rate
    timings: dict[str, float] = field(default_factory=dict)


class VoiceModel:
    output_sample_rate = 24_000  # Kokoro

    def __init__(self, package_dir: Path, config: dict, *, llm_url: str | None = None) -> None:
        from kokoro_onnx import Kokoro

        self.package_dir = package_dir
        self.config = config
        self.llm_url = llm_url
        stt_cfg, llm_cfg, tts_cfg = config["stt"], config["llm"], config["tts"]

        self._stt = MoonshineSTT(package_dir / stt_cfg["dir"], stt_cfg["model"])
        self._llm: LLM = (
            ServerLLM(llm_url)
            if llm_url
            else LocalLLM(
                package_dir / llm_cfg["file"],
                n_ctx=llm_cfg["n_ctx"],
                n_gpu_layers=llm_cfg["n_gpu_layers"],
            )
        )
        self._tts = Kokoro.from_session(
            onnx_session(package_dir / tts_cfg["file"]), str(package_dir / tts_cfg["voices"])
        )

    @classmethod
    def load(cls, package_dir: str | Path, *, llm_url: str | None = None, cpu: bool = False) -> VoiceModel:
        """Load the package. ``llm_url`` points at a llama-server; ``cpu`` keeps a local LLM off the GPU."""
        package_dir = Path(package_dir)
        config = json.loads((package_dir / "config.json").read_text())
        if cpu:
            config["llm"]["n_gpu_layers"] = 0
        return cls(package_dir, config, llm_url=llm_url)

    def conversation(self) -> Conversation:
        return Conversation(self)

    def warm_up(self) -> None:
        """Pay one-time kernel and graph setup costs before the first caller does.

        A remote LLM is skipped: llama-server may still be loading, and it warms itself.
        """
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.synthesize("Hello there.")
        if self.llm_url is None:
            for _ in self.generate([{"role": "user", "content": "Say hi."}]):
                pass

    def transcribe(self, audio16k: np.ndarray) -> str:
        return self._stt(audio16k)

    def synthesize(self, text: str) -> np.ndarray:
        cfg = self.config["tts"]
        # kokoro-onnx serializes its espeak phonemizer internally; the ONNX run is thread-safe
        samples, sr = self._tts.create(text, voice=cfg["voice"], speed=cfg["speed"], lang=cfg["lang"])
        if sr != self.output_sample_rate:
            raise RuntimeError(f"TTS returned {sr} Hz, expected {self.output_sample_rate}")
        return samples.astype(np.float32, copy=False)

    def generate(self, messages: list[dict[str, str]], cancel: threading.Event | None = None) -> Iterator[str]:
        """Reply text deltas. Generation runs on its own thread so TTS overlaps with it.

        Setting ``cancel`` stops generation after the current token: leaving the stream loop
        closes the HTTP stream (llama-server frees the slot) or the local generator.
        """
        cfg = self.config["llm"]
        out: queue.Queue[str | BaseException | None] = queue.Queue()

        def produce() -> None:
            try:
                for delta in self._llm.stream(messages, max_tokens=cfg["max_tokens"], temperature=cfg["temperature"]):
                    if cancel is not None and cancel.is_set():
                        break
                    out.put(delta)
                out.put(None)
            except BaseException as exc:  # handed to the consumer, re-raised there
                out.put(exc)

        threading.Thread(target=produce, daemon=True, name="llm-generate").start()
        while (item := out.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            if cancel is not None and cancel.is_set():
                return
            yield item


class Conversation:
    """One caller's state: chat history and VAD. Not thread-safe; use one per call."""

    def __init__(self, model: VoiceModel) -> None:
        self.model = model
        vad_cfg = model.config["vad"]
        self._segmenter = TurnSegmenter(
            SileroVAD(model.package_dir / vad_cfg["file"]),
            threshold=vad_cfg["threshold"],
            min_silence_ms=vad_cfg["min_silence_ms"],
            min_speech_ms=vad_cfg["min_speech_ms"],
        )
        self._history: list[dict[str, str]] = []
        self._last_reply: list[str] = []  # sentences of the latest reply, as sent to TTS

    def reset(self) -> None:
        self._history.clear()
        self._last_reply = []
        self._segmenter.reset()

    def push(self, audio16k: np.ndarray) -> list[np.ndarray]:
        """Feed caller audio to the VAD; returns any utterances it closed."""
        return self._segmenter.push(audio16k)

    @property
    def user_speech_ms(self) -> int:
        """How long the caller has been talking in the utterance now open (0 when silent)."""
        return self._segmenter.speech_ms

    def truncate_last_reply(self, heard_sentences: int) -> None:
        """After a barge-in, keep only the part of the last reply the caller actually heard.

        The model then sees what was really said, so it does not assume the caller heard
        sentences that were generated but cut off before playback.
        """
        if not self._history or self._history[-1]["role"] != "assistant":
            return
        heard = self._last_reply[: max(heard_sentences, 0)]
        if heard:
            self._history[-1]["content"] = " ".join(heard) + " ..."
        else:
            self._history.pop()

    def _reply_chunks(self, user_text: str, cancel: threading.Event | None) -> Iterator[str]:
        """Stream the reply as TTS-ready chunks and record the turn in history."""
        cfg = self.model.config["llm"]
        self._history.append({"role": "user", "content": user_text})
        turns = self._history[-2 * cfg["history_turns"] :]
        messages = [{"role": "system", "content": cfg["system_prompt"]}, *turns]
        self._last_reply = reply = []
        buf = ""
        try:
            for delta in self.model.generate(messages, cancel):
                buf += delta
                while (cut := _split_point(buf)) is not None:
                    chunk, buf = buf[:cut].strip(), buf[cut:]
                    if chunk:
                        reply.append(chunk)
                        yield chunk
            if buf.strip() and not (cancel and cancel.is_set()):
                reply.append(buf.strip())
                yield buf.strip()
        finally:
            # also runs when the consumer stops early on a barge-in
            if reply:
                self._history.append({"role": "assistant", "content": " ".join(reply)})

    def respond(self, user_text: str, cancel: threading.Event | None = None) -> Iterator[Event]:
        """Text in, streamed text + audio out. Timings are ms since the call started.

        With ``cancel`` set mid-reply, it stops before the next sentence and yields
        ``turn_done`` with ``interrupted: 1``.
        """
        t0 = time.perf_counter()
        first_audio = None
        chunks = self._reply_chunks(user_text, cancel)
        with closing(chunks):  # closing runs its finally (history write) right away on a break
            for chunk in chunks:
                if cancel is not None and cancel.is_set():
                    break
                yield Event("assistant_text", text=chunk, timings={"text_ready_ms": _ms(t0)})
                audio = self.model.synthesize(chunk)
                if cancel is not None and cancel.is_set():
                    break
                t_audio = _ms(t0)
                first_audio = first_audio or t_audio
                yield Event("audio", audio=audio, timings={"audio_ready_ms": t_audio})
        timings = {"first_audio_ms": first_audio or 0.0, "total_ms": _ms(t0)}
        if cancel is not None and cancel.is_set():
            timings["interrupted"] = 1
        yield Event("turn_done", timings=timings)

    def turn(self, audio16k: np.ndarray, cancel: threading.Event | None = None) -> Iterator[Event]:
        """One finished user utterance (16 kHz float32) -> transcript, reply text and audio."""
        t0 = time.perf_counter()
        text = self.model.transcribe(audio16k)
        stt_ms = _ms(t0)
        yield Event("user_text", text=text, timings={"stt_ms": stt_ms})
        if not text:
            yield Event("turn_done", timings={"stt_ms": stt_ms})
            return
        for ev in self.respond(text, cancel):
            # re-base reply timings on the end of the user's speech (flags stay as they are)
            ev.timings = {k: v if k == "interrupted" else v + stt_ms for k, v in ev.timings.items()}
            if ev.kind == "turn_done":
                ev.timings["stt_ms"] = stt_ms
            yield ev

    def stream(self, audio_in: Iterable[np.ndarray]) -> Iterator[Event]:
        """Continuous 16 kHz mono float32 audio in, events out.

        Half duplex: while a reply is being produced, incoming audio is not consumed, so the
        caller should drop what it captured during playback (no echo cancellation).
        """
        for chunk in audio_in:
            for utterance in self._segmenter.push(chunk):
                yield from self.turn(utterance)


def _split_point(buf: str) -> int | None:
    m = _SENTENCE_END.search(buf)
    if m:
        return m.end()
    if len(buf) >= _CLAUSE_MIN_CHARS:
        m = _CLAUSE_END.search(buf, _CLAUSE_MIN_CHARS // 2)
        if m:
            return m.end()
    return None


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


__all__ = ["SAMPLE_RATE", "Conversation", "Event", "VoiceModel"]
