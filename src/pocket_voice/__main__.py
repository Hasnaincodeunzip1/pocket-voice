"""CLI: `python -m pocket_voice bench|chat|serve [--package models] [--cpu] [--llm-url URL]`."""

from __future__ import annotations

import argparse
import os
import queue
import statistics
import sys
import time

import numpy as np
import soxr

from pocket_voice.model import SAMPLE_RATE, VoiceModel
from pocket_voice.runtime import providers

BENCH_PROMPTS = [
    "Hi, can you hear me okay?",
    "What should I bring to my doctor's appointment tomorrow?",
    "I keep forgetting to take my blood pressure pills. Any tips?",
    "Can you explain what a deductible is in simple words?",
    "Thanks, that's all for today.",
]


def _load(args: argparse.Namespace) -> VoiceModel:
    t0 = time.perf_counter()
    model = VoiceModel.load(args.package, llm_url=args.llm_url, cpu=args.cpu)
    where = args.llm_url or ("CPU" if args.cpu else "GPU/Metal")
    print(f"loaded {model.config['name']} {model.config['version']} in {time.perf_counter() - t0:.1f}s"
          f" (llm: {where}; onnx: {', '.join(providers())})", file=sys.stderr)
    return model


def bench(args: argparse.Namespace) -> None:
    model = _load(args)
    conv = model.conversation()
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1 s so the VAD closes the turn
    list(conv.respond("Say hello."))  # warm up the LLM and TTS
    conv.reset()
    rows = []
    for prompt in BENCH_PROMPTS:
        # Kokoro speaks the prompt as the "user"; downsample 24k -> 16k for STT.
        user_audio = soxr.resample(model.synthesize(prompt), model.output_sample_rate, SAMPLE_RATE)
        audio = np.concatenate([silence[:4000], user_audio, silence]).astype(np.float32)
        events = list(conv.stream([audio]))
        user = next((e.text for e in events if e.kind == "user_text"), None)
        done = next((e for e in events if e.kind == "turn_done"), None)
        if user is None or done is None:
            raise RuntimeError(f"VAD did not close a turn for prompt: {prompt!r}")
        reply = " ".join(e.text for e in events if e.kind == "assistant_text")
        reply_audio_s = sum(len(e.audio) for e in events if e.kind == "audio") / model.output_sample_rate
        t = done.timings
        rows.append(t)
        print(f"\nuser  > {user}\nagent > {reply}\n"
              f"  stt {t['stt_ms']:.0f} ms | first audio {t['first_audio_ms']:.0f} ms | "
              f"full reply {t['total_ms']:.0f} ms for {reply_audio_s:.1f} s of speech")
    vad_wait = model.config["vad"]["min_silence_ms"]
    first = [r["first_audio_ms"] for r in rows]
    print(f"\nfirst audio after end of speech: median {statistics.median(first):.0f} ms,"
          f" max {max(first):.0f} ms (plus {vad_wait} ms VAD silence window)")


def chat(args: argparse.Namespace) -> None:
    import sounddevice as sd

    model = _load(args)
    conv = model.conversation()
    mic: queue.Queue[np.ndarray] = queue.Queue()
    drain = False

    def on_audio(indata, frames, t, status):  # noqa: ARG001
        mic.put(indata[:, 0].copy())

    def frames():
        nonlocal drain
        while True:
            if drain:  # drop what the mic heard while we were speaking (no echo cancellation)
                while not mic.empty():
                    mic.get_nowait()
                drain = False
            yield mic.get()

    print("Listening. Speak, then pause. Ctrl+C to quit.", file=sys.stderr)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=512, callback=on_audio):
        try:
            for ev in conv.stream(frames()):
                if ev.kind == "user_text":
                    print(f"you   > {ev.text}")
                elif ev.kind == "assistant_text":
                    print(f"agent > {ev.text}")
                elif ev.kind == "audio":
                    sd.wait()
                    sd.play(ev.audio, model.output_sample_rate)
                elif ev.kind == "turn_done":
                    sd.wait()
                    if "first_audio_ms" in ev.timings:
                        print(f"        ({ev.timings['first_audio_ms']:.0f} ms to first audio)",
                              file=sys.stderr)
                    drain = True
        except KeyboardInterrupt:
            pass


def main() -> None:
    p = argparse.ArgumentParser(prog="pocket_voice")
    p.add_argument("command", choices=["bench", "chat", "serve"])
    p.add_argument("--package", default="models", help="directory holding config.json and weights")
    p.add_argument("--cpu", action="store_true", help="run an in-process LLM on CPU only (no Metal/CUDA)")
    p.add_argument("--llm-url", default=os.environ.get("POCKET_VOICE_LLM_URL"),
                   help="llama-server base URL; default runs the LLM in process")
    p.add_argument("--host", default="0.0.0.0", help="serve: bind address")
    p.add_argument("--port", type=int, default=8000, help="serve: port")
    args = p.parse_args()
    if args.command == "serve":
        from pocket_voice.server import serve

        serve(_load(args), host=args.host, port=args.port)
    else:
        {"bench": bench, "chat": chat}[args.command](args)


if __name__ == "__main__":
    main()
