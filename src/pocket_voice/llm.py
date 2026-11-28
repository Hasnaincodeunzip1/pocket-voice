"""LLM backends: llama.cpp in process (laptop) or a llama-server over HTTP (GPU deploy).

Both stream reply text deltas. The server backend lets llama-server batch many calls on one
GPU; the in-process backend serves one generation at a time behind a lock.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import httpx


class LLM(Protocol):
    def stream(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> Iterator[str]: ...


class LocalLLM:
    def __init__(self, model_path: Path, *, n_ctx: int, n_gpu_layers: int) -> None:
        from llama_cpp import Llama

        self._llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)
        self._lock = threading.Lock()  # a Llama context is not safe to share between threads

    def stream(self, messages, *, max_tokens, temperature):
        with self._lock:
            for part in self._llm.create_chat_completion(
                messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True
            ):
                delta = part["choices"][0]["delta"].get("content")
                if delta:
                    yield delta


class ServerLLM:
    """OpenAI-compatible /v1/chat/completions streaming client (llama-server)."""

    def __init__(self, base_url: str, *, timeout_s: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)

    def stream(self, messages, *, max_tokens, temperature):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": True}
        with self._client.stream("POST", "/v1/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                resp.read()
                raise RuntimeError(f"llama-server returned {resp.status_code}: {resp.text[:300]}")
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    return
                choices = json.loads(data).get("choices") or []
                delta = choices[0].get("delta", {}).get("content") if choices else None
                if delta:
                    yield delta
