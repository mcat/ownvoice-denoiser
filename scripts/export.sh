#!/usr/bin/env bash
# Reproduce denoiser_model.onnx from upstream DeepFilterNet3 weights.
#
# Output: ../denoiser_model.onnx (run from the scripts/ dir, or adjust path).
# Expected SHA-256: 14b2627f24df36c9b68c1325ce3878f35d7a460fb85c6807f8e412112fefb511

set -euo pipefail

GRAZDER_COMMIT=408414f2bdb9ed772580558d1c3ec26c5dc002d7
WORKDIR=$(mktemp -d -t df3-retrace.XXXXXX)
echo "workdir: $WORKDIR"

cd "$WORKDIR"
git clone https://github.com/grazder/DeepFilterNet.git
cd DeepFilterNet
git checkout "$GRAZDER_COMMIT"

uv venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install --quiet \
    torch torchaudio \
    deepfilternet \
    loguru onnxsim soundfile scipy onnx onnxruntime numpy

OUT="${1:-$(pwd)/../denoiser_model.onnx}"
python torchDF/model_onnx_export.py --minimal --output-path "$OUT"

echo "exported: $OUT"
shasum -a 256 "$OUT"
