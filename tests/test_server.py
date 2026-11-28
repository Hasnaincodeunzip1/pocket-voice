import asyncio
import json
import threading

import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve as ws_serve

from pocket_voice import server
from pocket_voice.model import Event


class FakeConversation:
    """A chunk of >= 0.5 s of zeros closes a turn; any non-zero chunk is 1 s of caller speech.

    Each reply is one sentence with 5 s of audio, then it waits for a cancel (barge-in).
    """

    def __init__(self):
        self.user_speech_ms = 0
        self.truncated = []
        self.cancelled = threading.Event()

    def push(self, chunk):
        self.user_speech_ms = 1000 if np.any(chunk) else 0
        return [chunk] if len(chunk) >= 8000 and not np.any(chunk) else []

    def turn(self, utterance, cancel):
        yield Event("user_text", text="hello")
        yield Event("assistant_text", text="Hi there.")
        yield Event("audio", audio=np.full(5 * 24_000, 0.5, dtype=np.float32))
        if cancel.wait(5):
            self.cancelled.set()
        yield Event("turn_done", timings={"first_audio_ms": 1.0, **({"interrupted": 1} if cancel.is_set() else {})})

    def truncate_last_reply(self, n):
        self.truncated.append(n)


class FakeModel:
    output_sample_rate = 24_000
    llm_url = None
    config = {"vad": {"barge_in_ms": 400, "min_silence_ms": 600}}

    def __init__(self):
        self.conversations = []

    def conversation(self):
        self.conversations.append(FakeConversation())
        return self.conversations[-1]


@pytest.fixture
def ws_url():
    """Run the real handler with a fake model on a background event loop."""
    loop = asyncio.new_event_loop()
    started, stop = threading.Event(), None
    port = {}
    model = FakeModel()

    async def run():
        nonlocal stop
        stop = asyncio.Event()
        handler = server._handler(model)
        async with ws_serve(handler, "127.0.0.1", 0) as srv:
            port["n"] = srv.sockets[0].getsockname()[1]
            started.set()
            await stop.wait()

    t = threading.Thread(target=loop.run_until_complete, args=(run(),), daemon=True)
    t.start()
    started.wait(5)
    yield f"ws://127.0.0.1:{port['n']}", model
    loop.call_soon_threadsafe(stop.set)
    t.join(5)


def test_pcm_round_trip():
    audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    back = server._pcm16_to_float(server._float_to_pcm16(audio))
    assert np.allclose(back, audio, atol=1 / 32768)


def _kinds(msgs):
    return [m if isinstance(m, bytes) else json.loads(m)["type"] for m in msgs]


def test_reply_streams_text_then_audio(ws_url):
    url, _ = ws_url

    async def talk():
        async with connect(url) as ws:
            ready = json.loads(await ws.recv())
            await ws.send(np.zeros(8000, dtype="<i2").tobytes())
            return ready, [await ws.recv() for _ in range(3)]

    ready, msgs = asyncio.run(talk())
    assert ready == {"type": "ready", "input_sample_rate": 16000, "output_sample_rate": 24000}
    kinds = _kinds(msgs)
    assert kinds[:2] == ["user_text", "assistant_text"]
    assert isinstance(kinds[2], bytes) and len(kinds[2]) == 5 * 24_000 * 2


def test_caller_talking_over_agent_interrupts_and_trims_history(ws_url):
    url, model = ws_url

    async def talk():
        async with connect(url) as ws:
            await ws.recv()  # ready
            await ws.send(np.zeros(8000, dtype="<i2").tobytes())
            first = [await ws.recv() for _ in range(3)]
            await ws.send(np.ones(320, dtype="<i2").tobytes())  # caller speaks over the reply
            rest = [await asyncio.wait_for(ws.recv(), 5) for _ in range(2)]
            await ws.send(json.dumps({"type": "heard", "sentences": 1}))
            await ws.send(json.dumps({"type": "heard", "sentences": "lots"}))  # malformed: ignored
            for _ in range(50):
                if model.conversations[0].truncated:
                    break
                await asyncio.sleep(0.02)
            return first, rest

    first, rest = asyncio.run(talk())
    conv = model.conversations[0]
    assert isinstance(first[2], bytes)
    assert json.loads(rest[0]) == {"type": "interrupt", "text": "", "timings": {}}
    done = json.loads(rest[1])
    assert done["type"] == "turn_done" and done["timings"]["interrupted"] == 1
    assert conv.cancelled.is_set()
    assert conv.truncated == [1]


def test_short_sound_over_agent_is_not_a_turn(ws_url):
    url, model = ws_url

    async def talk():
        async with connect(url) as ws:
            await ws.recv()
            await ws.send(np.zeros(8000, dtype="<i2").tobytes())
            [await ws.recv() for _ in range(3)]
            # 0.5 s utterance while the agent talks: under barge_in_ms + the closing silence
            await ws.send(np.zeros(8000, dtype="<i2").tobytes())
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(ws.recv(), 0.5)
            # checked before hanging up, which cancels the reply on purpose
            assert not model.conversations[0].cancelled.is_set()

    asyncio.run(talk())
