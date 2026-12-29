# Dependencies and External Sources

| Name | Version | License | Use | Source / notes |
|---|---|---|---|---|
| `sherpa-onnx` | `>=2.0.4` (PyPI) | Apache-2.0 | Qwen3-ASR inference runtime (ONNX) | optional extra `sherpa`; CPU-only PyPI wheel; Qwen3 factory `OfflineRecognizer.from_qwen3_asr` added in 2.0.x (docs `k2-fsa.github.io/sherpa/onnx/qwen3-asr/`) |
| Qwen3-ASR-0.6B int8 ONNX export | `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` | Qwen3-ASR model Apache-2.0 | model weights + tokenizer | GitHub release asset `asr-models`, size 878,702,423 B, sha256 `393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96` (read 2026-12-29) |
| `pywhispercpp` | bump to `>=1.5.2` | MIT | Whisper engines + turbo models | 1.5.2 fixes CJK tokenization (`local-stt-runtimes-2026-12.md:200,206`); installed dev wheel 1.5.1+ has turbo names in `constants.py:40-42`; `ensure_model` still checks `AVAILABLE_MODELS` at runtime |
| `faster-whisper` | existing optional | MIT | Whisper alternative | supports `large-v3-turbo` name; downloads from HF on init; fresh installs with PyAV 19 are a known unrelated risk (`local-stt-runtimes-2026-12.md:138,146`) |
| `platformdirs` | existing `>=4` | MIT | app cache dir for sherpa model | already a base dependency |

No new transitive dependency enters the base install. The Qwen archive is
fetched from `github.com/k2-fsa/sherpa-onnx/releases`; if upstream replaces
the asset, the pinned hash fails closed (RISK-0002) and this file +
`models.py` constants must be updated together.
