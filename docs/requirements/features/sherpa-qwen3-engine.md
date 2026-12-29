# Feature — `sherpa_onnx` engine with Qwen3-ASR-0.6B

**Status:** design. **Requirements:** REQ-STT-001/002/003/010/011..019/021..033.

## What the user gets

- `config.toml`:
  ```toml
  [transcribe]
  engine = "sherpa_onnx"

  [profile.primary]
  model = "qwen3-asr-0.6b"
  language = "en"

  [profile.secondary]
  model = "qwen3-asr-0.6b"
  language = "zh"
  ```
- Install once: `pip install -e ".[sherpa]"` (extra pulls
  `sherpa-onnx>=2.0.4`; Linux and macOS wheels are CPU-only).
- First start downloads the Qwen3-ASR-0.6B int8 export (~879 MB) from the
  sherpa-onnx GitHub release, verifies sha256, unpacks to the app cache
  (~1 GiB), then works offline.
- Speech in English and Chinese is transcribed by one model per press,
  selected by each profile's `language`.

## What is deliberately different from Whisper profiles

| Knob | Behaviour under `sherpa_onnx` | Why |
|------|-------------------------------|-----|
| `initial_prompt` / continuity hints | ignored (not sent) | Qwen3 prompt context leaks into silent/short clips (upstream issue #186) |
| `beam_size` | ignored; must still be 1..10 | Qwen3 factory is greedy-only |
| `translate` | ignored | not supported by the ONNX export |
| `use_gpu` | CPU only; `true` prints one warning | PyPI wheel is CPU-only; CUDA requires separate tarballs (out of scope) |
| `gpu_device` | ignored | same |
| `zh_conversion` | applies as before | post-processing is engine-independent |
| `language` | per call: `en`→English, `zh`→Chinese, `auto`→unset | sherpa sets language per stream |

## Key limits

- Only one curated model: `qwen3-asr-0.6b` (directory
  `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`). Qwen3-ASR-1.7B exists only
  outside sherpa's curated exports → out of scope (mlx-audio later).
- No streaming/partials; one decode per ≤15 s slice (`_SHERPA_SLICE_SECONDS`),
  each slice bounded by the overall `recovery.transcribe_timeout_s`
  (default 30 s). sherpa benchmark evidence: RTF 0.12–0.15 for the 0.6B
  int8 model on 4 Xeon threads (`sherpa-onnx#3399`).
- Accuracy expectation for the **0.6B** model (sourced in
  `docs/research/stt-models-2026.md`): FLEURS en **4.23 %**, zh **7.57 %**
  CER (Handy, Q8_0); zh-TW dictation 6.3 % CER. Comparator Whisper
  `large-v3-turbo`: FLEURS en 4.38 %, zh 8.50 %; zh-TW dictation 9.1 %.
  So 0.6B is a modest accuracy gain over Whisper turbo on these benchmarks
  (the 1.7B model's 3.23/7.14/4.9 % numbers do **not** apply to the 0.6B
  export). Real gains on the user's microphone must be measured before
  recommending Qwen over Whisper (T-0036 records CER/WER on a fixed local
  clip set in addition to download/language/latency checks).

## Acceptance summary

- Engine runs both profiles from one shared model instance; per-press
  language switches correctly (REQ-STT-017/018/030).
- Missing package → no Qwen download, fallback to Whisper `small`
  (REQ-STT-011/012).
- Download stored only in the app cache, checked against pinned SHA-256,
  unpacked atomically (REQ-STT-021..028).
