# pocket-voice code image for an NVIDIA GPU (T4 / sm_75 and newer, CUDA 12, driver >= 535).
# Build: docker buildx build --platform linux/amd64 -t pocket-voice:0.1.0 .
# It carries no weights. The model package (Dockerfile.weights) is mounted at /mnt/models,
# by KServe as a modelcar in the cluster, or with -v models:/mnt/models:ro locally.

# llama.cpp's own CUDA 12.8 server image: prebuilt llama-server plus the CUDA runtime libraries
FROM ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.0.0-b12359-b1b770d@sha256:a8cf841eef4e9d6ea28bb4d88eea1004032a2bf0d1302bff7b8d2100e801ed16

COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /usr/local/bin/uv

ENV POCKET_VOICE_PACKAGE=/mnt/models \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/srv/pocket-voice/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /srv/pocket-voice

# Dependencies first so code edits do not re-download the CUDA wheels
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY README.md ./
RUN uv sync --frozen --no-dev

COPY docker/serve.sh /usr/local/bin/serve.sh

RUN useradd --system --uid 10001 voice
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s CMD curl -fsS http://localhost:8000/health || exit 1
ENTRYPOINT ["/usr/local/bin/serve.sh"]
