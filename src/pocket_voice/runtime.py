"""ONNX Runtime session factory: CUDA when the build has it, CPU otherwise."""

from __future__ import annotations

import functools
from pathlib import Path

import onnxruntime as ort


@functools.cache
def providers() -> list[str]:
    if "CUDAExecutionProvider" in ort.get_available_providers():
        # cuDNN comes from the nvidia-cudnn pip wheel, which is not on the loader path;
        # the CUDA runtime itself comes from the base image (LD_LIBRARY_PATH).
        ort.preload_dlls(cuda=False, cudnn=True)
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def onnx_session(path: Path, *, cpu_only: bool = False, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path),
        sess_options=opts,
        providers=["CPUExecutionProvider"] if cpu_only else providers(),
    )
