"""WebSocket front end for a VoiceModel.

Protocol, one conversation per connection:
  client -> server  binary: PCM16 little-endian mono at 16 kHz, any chunk size
  server -> client  text:   {"type": "ready" | "user_text" | "assistant_text" | "turn_done" | "error", ...}
                    binary: PCM16 little-endian mono at 24 kHz, the reply audio for the
                            preceding assistant_text

  client -> server  text:   {"type": "heard", "sentences": n} after an interrupt
  server -> client  text:   {"type": "interrupt"} when the caller talks over the agent

Full duplex with barge-in: keep sending mic audio while the agent speaks. When the caller talks
for vad.barge_in_ms over the agent, the server cancels the reply and sends "interrupt"; the
client must stop playback at once and answer with how many reply sentences had started playing,
so the model's history keeps only what the caller heard. The client must cancel its own echo
(browser echoCancellation), or the agent will interrupt itself.
GET /health returns 200 once the model is loaded and, when used, llama-server is healthy.
GET / without an Upgrade header returns the live test page (web/index.html).
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
import time
from http import HTTPStatus
from importlib.resources import files

import httpx
import numpy as np
from websockets.asyncio.server import ServerConnection
from websockets.asyncio.server import serve as ws_serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from pocket_voice.model import SAMPLE_RATE, Event, VoiceModel

log = logging.getLogger("pocket_voice.server")
_END = None


def _pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class _Session:
    """One caller. Audio keeps flowing into the VAD while the agent talks, so the caller can
    interrupt (barge in): the reply is cancelled and the client is told to stop playback.

    Threads: ``_run`` owns the inbox and the VAD; each reply runs on its own thread with its
    own cancel event. History is only touched by the reply thread, or by ``_run`` after it has
    joined that thread.
    """

    def __init__(self, model: VoiceModel, loop: asyncio.AbstractEventLoop) -> None:
        self._conv = model.conversation()
        vad = model.config["vad"]
        self._barge_in_ms = vad["barge_in_ms"]
        self._turn_close_ms = vad["min_silence_ms"]
        self._out_rate = model.output_sample_rate
        self._loop = loop
        self._inbox: queue.Queue[np.ndarray | tuple[str, int] | None] = queue.Queue()
        self.events: asyncio.Queue[Event | Exception | None] = asyncio.Queue()
        self._reply: threading.Thread | None = None
        self._cancel = threading.Event()
        self._interrupted = False
        # Estimated moment the caller's playback of everything sent so far ends.
        self._playback_lock = threading.Lock()
        self._playback_until = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True, name="voice-session")

    def start(self) -> None:
        self._thread.start()

    def feed(self, audio: np.ndarray) -> None:
        self._inbox.put(audio)

    def heard(self, sentences: int) -> None:
        """Client report after an interrupt: how many reply sentences had started playing."""
        self._inbox.put(("heard", sentences))

    def close(self) -> None:
        self._inbox.put(_END)

    def _emit(self, item: Event | Exception | None) -> None:
        self._loop.call_soon_threadsafe(self.events.put_nowait, item)

    def _agent_talking(self) -> bool:
        if self._reply is not None and self._reply.is_alive():
            return True
        with self._playback_lock:
            return time.monotonic() < self._playback_until

    def _interrupt(self) -> None:
        self._cancel.set()
        self._interrupted = True
        with self._playback_lock:
            self._playback_until = 0.0
        self._emit(Event("interrupt"))

    def _join_reply(self) -> None:
        if self._reply is not None:
            self._reply.join()
            self._reply = None

    def _start_reply(self, utterance: np.ndarray) -> None:
        self._join_reply()  # a cancelled reply stops within one sentence
        self._cancel = threading.Event()
        self._interrupted = False
        self._reply = threading.Thread(
            target=self._reply_worker, args=(utterance, self._cancel), daemon=True, name="voice-reply"
        )
        self._reply.start()

    def _reply_worker(self, utterance: np.ndarray, cancel: threading.Event) -> None:
        try:
            for ev in self._conv.turn(utterance, cancel):
                if cancel.is_set() and ev.kind != "turn_done":
                    continue  # stale output from a reply the caller cut off
                if ev.kind == "audio":
                    with self._playback_lock:
                        start = max(time.monotonic(), self._playback_until)
                        self._playback_until = start + len(ev.audio) / self._out_rate
                self._emit(ev)
        except Exception as exc:  # reported to the client, then the connection closes
            log.exception("reply failed")
            self._emit(exc)

    def _on_utterance(self, utterance: np.ndarray) -> None:
        if self._agent_talking() and not self._interrupted:
            speech_ms = len(utterance) * 1000 // SAMPLE_RATE - self._turn_close_ms
            if speech_ms < self._barge_in_ms:
                return  # a short sound over the agent ("mm-hm", a cough, echo): not a turn
            self._interrupt()
        self._start_reply(utterance)

    def _run(self) -> None:
        try:
            while (item := self._inbox.get()) is not _END:
                if isinstance(item, tuple):
                    self._join_reply()
                    self._conv.truncate_last_reply(item[1])
                    continue
                for utterance in self._conv.push(item):
                    self._on_utterance(utterance)
                if (
                    not self._interrupted
                    and self._conv.user_speech_ms >= self._barge_in_ms
                    and self._agent_talking()
                ):
                    self._interrupt()
        except Exception as exc:
            log.exception("session failed")
            self._emit(exc)
        finally:
            self._cancel.set()  # caller hung up: stop any reply in flight
            self._join_reply()
            self._emit(None)


async def _send_events(ws: ServerConnection, session: _Session) -> None:
    try:
        await _forward(ws, session)
    except ConnectionClosed:
        pass  # caller hung up mid-reply; the worker finishes the turn and exits


async def _forward(ws: ServerConnection, session: _Session) -> None:
    while (item := await session.events.get()) is not None:
        if isinstance(item, Exception):
            await ws.send(json.dumps({"type": "error", "message": "internal error"}))
            await ws.close(1011, "internal error")
            return
        if item.kind == "audio":
            await ws.send(_float_to_pcm16(item.audio))
        else:
            await ws.send(json.dumps({"type": item.kind, "text": item.text, "timings": item.timings}))


def _on_control(session: _Session, message: str) -> None:
    """Client JSON messages. Only {"type": "heard", "sentences": n} is defined; others are ignored."""
    try:
        msg = json.loads(message)
    except json.JSONDecodeError:
        log.warning("ignoring a control message that is not JSON")
        return
    if isinstance(msg, dict) and msg.get("type") == "heard":
        n = msg.get("sentences")
        if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 1000:
            session.heard(n)
        else:
            log.warning("ignoring heard message with sentences=%r", n)


def _handler(model: VoiceModel):
    async def handler(ws: ServerConnection) -> None:
        await ws.send(json.dumps({
            "type": "ready",
            "input_sample_rate": SAMPLE_RATE,
            "output_sample_rate": model.output_sample_rate,
        }))
        session = _Session(model, asyncio.get_running_loop())
        session.start()
        sender = asyncio.create_task(_send_events(ws, session))
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    session.feed(_pcm16_to_float(message))
                else:
                    _on_control(session, message)
        finally:
            session.close()
            await sender

    return handler


def serve(model: VoiceModel, *, host: str, port: int) -> None:
    llm_url = model.llm_url
    page = files("pocket_voice").joinpath("web/index.html").read_text(encoding="utf-8")

    async def http_routes(conn: ServerConnection, request: Request) -> Response | None:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None  # continue with the WebSocket handshake
        if request.path == "/":
            response = conn.respond(HTTPStatus.OK, page)
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            return response
        if request.path != "/health":
            return conn.respond(HTTPStatus.NOT_FOUND, "not found\n")
        if llm_url:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    r = await client.get(f"{llm_url.rstrip('/')}/health")
                if r.status_code != 200:
                    return conn.respond(HTTPStatus.SERVICE_UNAVAILABLE, "llm not ready\n")
            except httpx.HTTPError:
                return conn.respond(HTTPStatus.SERVICE_UNAVAILABLE, "llm unreachable\n")
        return conn.respond(HTTPStatus.OK, "ok\n")

    async def main() -> None:
        async with ws_serve(_handler(model), host, port, process_request=http_routes, max_size=2**20) as server:
            log.info("listening on http://%s:%d (test page at /, WebSocket at /)", host, port)
            await server.serve_forever()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per health probe otherwise
    log.info("warming up")
    model.warm_up()
    asyncio.run(main())
