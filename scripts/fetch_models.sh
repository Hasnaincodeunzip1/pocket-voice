#!/usr/bin/env bash
# Download every weight file the pocket-voice package needs into a package dir (default: models/).
set -euo pipefail

dir="${1:-models}"
mkdir -p "$dir/moonshine-base"

fetch() {  # url dest
  if [[ -s "$2" ]]; then echo "have $2"; return; fi
  echo "get  $2"
  curl -sSLf --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

hf=https://huggingface.co
gh=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0

fetch "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" "$dir/silero_vad.onnx"
fetch "$hf/UsefulSensors/moonshine/resolve/main/onnx/merged/base/float/encoder_model.onnx" "$dir/moonshine-base/encoder_model.onnx"
fetch "$hf/UsefulSensors/moonshine/resolve/main/onnx/merged/base/float/decoder_model_merged.onnx" "$dir/moonshine-base/decoder_model_merged.onnx"
fetch "$hf/UsefulSensors/moonshine-base/resolve/main/tokenizer.json" "$dir/moonshine-base/tokenizer.json"
fetch "$hf/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf" "$dir/qwen2.5-1.5b-instruct-q4_k_m.gguf"
fetch "$gh/kokoro-v1.0.onnx" "$dir/kokoro-v1.0.onnx"
fetch "$gh/voices-v1.0.bin" "$dir/voices-v1.0.bin"

du -sh "$dir"
