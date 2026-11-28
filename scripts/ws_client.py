"""Smoke-test a pocket-voice server: send a 16 kHz mono PCM16 WAV, print events, save the reply.

    uv run python scripts/ws_client.py ws://localhost:8000 question.wav reply.wav
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
import wave

from websockets.asyncio.client import connect

CHUNK_MS = 20


async def main(url: str, wav_in: str, wav_out: str) -> None:
    with wave.open(wav_in, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16_000, 1, 2):
            raise SystemExit("input must be 16 kHz mono 16-bit PCM WAV")
        pcm = w.readframes(w.getnframes())
    pcm += b"\x00\x00" * 16_000  # 1 s of silence so the server's VAD closes the turn

    reply = bytearray()
    async with connect(url, max_size=2**24) as ws:
        ready = json.loads(await ws.recv())
        print("ready", ready)
        step = 16_000 * CHUNK_MS // 1000 * 2
        for i in range(0, len(pcm), step):
            await ws.send(pcm[i : i + step])
        sent = time.perf_counter()
        first_audio = None
        async for msg in ws:
            if isinstance(msg, bytes):
                first_audio = first_audio or time.perf_counter()
                reply += msg
                continue
            ev = json.loads(msg)
            print(ev["type"], ev.get("text") or "", ev.get("timings") or "")
            if ev["type"] in ("turn_done", "error"):
                break
    if first_audio:
        print(f"client saw first audio {1000 * (first_audio - sent):.0f} ms after sending the last chunk")
    with wave.open(wav_out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ready["output_sample_rate"])
        w.writeframes(bytes(reply))
    print(f"saved {len(reply) / 2 / ready['output_sample_rate']:.1f} s of reply audio to {wav_out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    asyncio.run(main(*sys.argv[1:]))
