"""Moonshine speech-to-text on ONNX Runtime.

Greedy decoding over the merged encoder/decoder export, following the reference loop in
useful-moonshine-onnx (MIT), but with explicit execution providers so it runs on CUDA builds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from pocket_voice.runtime import onnx_session

_SHAPES = {"tiny": (6, 8, 36), "base": (8, 8, 52)}  # layers, kv heads, head dim
_START, _EOS = 1, 2
# Moonshine emits about 6.5 tokens per second of audio; cap well above that.
_TOKENS_PER_SECOND = 13


class MoonshineSTT:
    def __init__(self, model_dir: Path, model: str) -> None:
        if model not in _SHAPES:
            raise ValueError(f"unknown Moonshine model {model!r}, expected one of {sorted(_SHAPES)}")
        self._layers, self._heads, self._head_dim = _SHAPES[model]
        self._encoder = onnx_session(model_dir / "encoder_model.onnx")
        self._decoder = onnx_session(model_dir / "decoder_model_merged.onnx")
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def __call__(self, audio16k: np.ndarray) -> str:
        audio = audio16k.astype(np.float32, copy=False)[np.newaxis, :]
        hidden = self._encoder.run(None, {"input_values": audio})[0]
        cache = {
            f"past_key_values.{i}.{part}.{kv}": np.zeros(
                (0, self._heads, 1, self._head_dim), dtype=np.float32
            )
            for i in range(self._layers)
            for part in ("decoder", "encoder")
            for kv in ("key", "value")
        }
        max_len = max(int(audio.shape[1] / 16_000 * _TOKENS_PER_SECOND), 16)
        tokens, next_ids = [_START], [[_START]]
        for step in range(max_len):
            use_cache = step > 0
            logits, *present = self._decoder.run(
                None,
                {
                    "input_ids": np.array(next_ids, dtype=np.int64),
                    "encoder_hidden_states": hidden,
                    "use_cache_branch": np.array([use_cache]),
                    **cache,
                },
            )
            token = int(logits[0, -1].argmax())
            if token == _EOS:
                break
            tokens.append(token)
            next_ids = [[token]]
            # the encoder cross-attention cache is fixed after the first step
            for name, value in zip(cache, present, strict=True):
                if not use_cache or ".decoder." in name:
                    cache[name] = value
        return self._tokenizer.decode(tokens[1:]).strip()
