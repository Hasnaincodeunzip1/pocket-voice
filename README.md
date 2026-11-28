# pocket-voice

A self-hosted voice agent that replaces a hosted voice API. Four small models ship as one
package and load through one class:

| Stage | Model | Runtime | Size |
|---|---|---|---|
| Voice activity / end of turn | Silero VAD v5+ | ONNX Runtime | 2 MB |
| Speech to text | Moonshine base | ONNX Runtime | 250 MB |
| Reply | Qwen2.5-1.5B-Instruct Q4_K_M | llama.cpp (Metal on Mac, CUDA on GPU, or CPU) | 1.0 GB |
| Text to speech | Kokoro-82M v1.0 | ONNX Runtime | 325 MB + 28 MB voices |

Total on disk is about 1.6 GB. You can talk over the agent: it stops within about 0.4 s and
remembers only what you actually heard.

## Measured

Apple M4 Pro, 24 GB, `pocket-voice bench`: five scripted turns, timed from the moment the VAD
decides you stopped talking to the first reply audio being ready.

| Setup | First audio (median) | Worst |
|---|---|---|
| LLM on Metal GPU, speech models on CPU | 0.45 s | 1.1 s |
| Everything on CPU | 0.72 s | 1.0 s |

What a caller waits is that plus the 0.6 s end-of-speech window (`vad.min_silence_ms`), so about
1.1 s on Metal and 1.3 s CPU-only. Speech to text takes 40 to 80 ms per turn, and a full reply
is generated 4 to 5 times faster than it is spoken. Talking over the agent stopped its audio in
0.41 s in the browser test. Not yet measured: a cloud CPU, the T4 image, and how many calls one
machine serves at once.

## The package

`models/` is the model package: every weight file plus `config.json`, the manifest that names
the files and holds the settings (VAD thresholds, system prompt, voice, sampling). Weights are
not committed; fetch them with:

```sh
./scripts/fetch_models.sh models
```

Load it as one model. The engines load once; each caller gets a `Conversation` with its own
history and VAD state:

```python
from pocket_voice import VoiceModel

model = VoiceModel.load("models")                 # in-process LLM (Metal on a Mac)
# model = VoiceModel.load("models", llm_url="http://127.0.0.1:8080")   # LLM in llama-server
conv = model.conversation()
for event in conv.stream(mic_chunks):              # 16 kHz mono float32 numpy arrays
    ...  # event.kind: user_text | assistant_text | audio (24 kHz float32) | turn_done
```

`conv.turn(audio)` handles one finished utterance, and `conv.respond(text)` skips STT.

## Run it

```sh
uv sync
uv run python -m pocket_voice bench          # scripted 5-turn conversation with latency numbers
uv run python -m pocket_voice bench --cpu    # same, LLM forced onto the CPU
uv run python -m pocket_voice chat           # talk through the mic in the terminal
uv run python -m pocket_voice serve --port 8765   # WebSocket server + live test page
uv run pytest
```

`bench` has Kokoro speak each test prompt, then runs that audio through the whole path:
VAD, STT, LLM, TTS. The latency it reports is measured from the moment the VAD closes the
turn. Add the `min_silence_ms` window (600 ms by default) to get the time a caller waits.

### Live test page

`serve` also answers plain `GET /` with a small page: open http://localhost:8765, press
Start talking, and speak. It shows the transcript, each reply, and per-turn latency:

- **perceived**: measured in the browser from the last loud mic frame to the moment the reply
  starts playing. This is what a caller feels; it includes the 600 ms end-of-turn window.
- **stt**, **first audio**, **full reply**: measured on the server from the moment the turn closed.

The mic stays live while the agent speaks. Talk over it for `vad.barge_in_ms` (400 ms) and it
stops: the server cancels the LLM and TTS mid-reply, the page stops playback and reports how
many sentences you heard, and only those stay in the model's history, so the next reply knows
what you actually heard. Shorter sounds over the agent ("mm-hm", a cough) are ignored. The
page uses the browser's echo cancellation so the agent does not interrupt itself.
Browsers only allow the mic on `localhost` or HTTPS, so for a remote server use
`kubectl port-forward` or an SSH tunnel to reach it as localhost.

### WebSocket protocol

One conversation per connection, on `/`. Send PCM16 little-endian mono at 16 kHz as binary
frames. You receive JSON text frames (`ready`, `user_text`, `assistant_text`, `turn_done`,
`error`, `interrupt`) and, after each `assistant_text`, a binary frame with that sentence as
PCM16 mono at 24 kHz. Keep sending audio while the agent talks. On `interrupt`, stop playback
and send `{"type": "heard", "sentences": n}` with the number of reply sentences that had
started playing. `scripts/ws_client.py` is a command-line client for smoke tests:

```sh
uv run python scripts/ws_client.py ws://localhost:8765 question.wav reply.wav
```

## Images (T4) and Kubernetes

Two images, released separately:

| Image | Contents | Size |
|---|---|---|
| `pocket-voice-weights` (`Dockerfile.weights`) | The model: every weight file, `config.json` and `SHA256SUMS` under `/models`. Data only. | ~1.7 GB |
| `pocket-voice` (`Dockerfile`) | The code: llama.cpp's CUDA 12.8 `llama-server`, onnxruntime-gpu 1.26 and the voice server. No weights. | ~4.3 GB download |

```sh
./scripts/fetch_models.sh models
docker buildx build --platform linux/amd64 -f Dockerfile.weights -t pocket-voice-weights:0.1.0 .
docker buildx build --platform linux/amd64 -t pocket-voice:0.1.0 .
# local GPU run: mount the package where the modelcar would put it
docker run --gpus all -p 8000:8000 -v "$PWD/models:/mnt/models:ro" pocket-voice:0.1.0
```

On Kubernetes with KServe, deploy the code image as a custom predictor and the weights image as
its `storageUri: oci://…`. KServe runs the weights image as a "modelcar" sidecar and exposes its
`/models` in the serving pod at `/mnt/models`, so nothing is copied and a new model version is
a new weights tag with no code change. The cluster needs `enableModelcar: true` in KServe's
`inferenceservice-config`, both images must run as the same uid (10001), and the GPU node needs
an NVIDIA driver of 535 or newer (the code image is CUDA 12.8).

Inside the code image, `llama-server` runs the LLM on localhost:8080 with `LLM_PARALLEL`
(default 8) slots it batches together, and the voice server runs Moonshine and Kokoro on the GPU
and listens on 8000. `/health` returns 200 only when llama-server is ready.

## Models and licenses

| Model | License |
|---|---|
| [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| [Moonshine base](https://huggingface.co/UsefulSensors/moonshine) | MIT |
| [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | Apache-2.0 |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) | Apache-2.0 |

The Moonshine decoding loop in `stt.py` follows useful-moonshine-onnx (MIT). This repository's
own code is Apache-2.0. Weights are downloaded by `scripts/fetch_models.sh`, not committed.

## Limits of this version

- Barge-in works through the server (and so the test page), not in the terminal `chat`
  command, which has no echo cancellation and stays half duplex.
- Barge-in relies on the client cancelling its own echo. The browser does this; a phone or SIP
  bridge must too, or the agent will hear itself and stop. Tune `vad.barge_in_ms` (400 ms)
  upward if it cuts itself off, downward if it is slow to yield.
- End of turn is a fixed silence window. A turn model such as Smart Turn would cut the wait
  when the caller has clearly finished.
- With the in-process LLM, generations from different calls take turns. Behind llama-server
  (the GPU image) they are batched. Kokoro calls are serialized because its espeak
  phonemizer is not thread-safe; each sentence takes tens of milliseconds on a GPU.
