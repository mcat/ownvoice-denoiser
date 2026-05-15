# ownvoice-denoiser

A redistributable ONNX export of [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
packaged as a single combined graph (raw PCM in, raw PCM out) for use in
browser environments via [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/).

Maintained as a separate provenance record for [OwnVoice](https://github.com/<owner>/ownvoice),
an in-patient AAC PWA that uses this model to denoise voice-clone enrollment
recordings before they reach the speech-encoder stage.

## Artifact

| | |
|---|---|
| File | `denoiser_model.onnx` |
| Size | 12,401,175 bytes (12.4 MB) |
| SHA-256 | `14b2627f24df36c9b68c1325ce3878f35d7a460fb85c6807f8e412112fefb511` |
| Sample rate | 48 kHz |
| Hop size | 480 samples (10 ms) |
| Lookahead | 30 ms |
| Inputs | `input_frame` (480 float32) + 12 named state tensors |
| Outputs | `enhanced_audio_frame` (480 float32) + 12 `new_*` states + `lsnr` |

### Required state initialization

State tensors must be initialized to non-zero defaults on the first frame;
zero-init produces NaN via divide-by-sqrt(0):

- `erb_norm_state` (32): `linspace(-60, -90, 32)`
- `band_unit_norm_state` (96): `linspace(0.001, 0.0001, 96)`
- all other state tensors: zeros of the appropriate shape

Subsequent frames pass `new_*` outputs back in as the next `*` inputs.

## Reproduction

See [`scripts/export.sh`](scripts/export.sh). Roughly:

```sh
git clone https://github.com/grazder/DeepFilterNet.git
cd DeepFilterNet
git checkout 408414f2bdb9ed772580558d1c3ec26c5dc002d7
uv venv && source .venv/bin/activate
uv pip install torch torchaudio deepfilternet loguru onnxsim soundfile scipy
python torchDF/model_onnx_export.py --minimal \
    --output-path ../denoiser_model.onnx
```

Upstream DF3 weights (`model_120.ckpt.best`) auto-download on first run.

### Caveats

- The non-minimal export path (`--simplify` without `--minimal`) is broken
  against `deepfilternet==0.5.6` (`Encoder.df_conv0_ch` attribute missing).
  Use `--minimal`.
- A previous community re-trace exists at
  [`yuyun2000/SpeechDenoiser`](https://github.com/yuyun2000/SpeechDenoiser)
  but ships without a LICENSE file. The graph here is numerically equivalent
  (waveform cosine 1.0000 on real speech) with cleaner I/O semantics (named
  state tensors instead of a single opaque 45,304-element blob) and proper
  upstream attribution.

## License

Dual-licensed [Apache-2.0](LICENSE-APACHE) OR [MIT](LICENSE-MIT), inherited
from upstream DeepFilterNet. See [`NOTICE`](NOTICE) for attribution.
