# ADR-0002 — Add `sherpa_onnx` engine with Qwen3-ASR-0.6B int8

**Status:** accepted (design).

## Decision

Add optional engine `sherpa_onnx` backed by `sherpa-onnx>=2.0.4` and one
curated model `qwen3-asr-0.6b` (export
`sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`).

- Engine stays global (`[transcribe].engine`); no per-profile engine.
- One model covers English and Chinese. Profile `language` is applied per
  transcription call via `stream.set_option("language", "English" |
  "Chinese")`; `auto` leaves the option unset.
- Qwen output is greedy; `max_new_tokens=128`; `provider="cpu"`;
  `n_threads=0` maps to `min(4, cpu_count)`.
- Audio longer than 15 s is split into consecutive ≤15 s slices, each
  decoded in its own stream with the same language and concatenated in
  order. Reason: the export's `max_total_len=512` caps prompt + audio +
  output tokens; sherpa silently truncates audio placeholders when the
  budget is exceeded, and the app records for the entire key hold
  (`auto_stop_seconds=0` default, unbounded). At ≈13 audio tokens/s, 15 s
  ≈ 195 audio tokens + 128 new tokens + prompt overhead < 512.
- `initial_prompt`/hotwords are never sent (upstream prompt leakage on
  silence: Qwen3-ASR issue #186). `beam_size`/`translate` ignored.
- `use_gpu=true` prints exactly one warning; CPU is used.
- Package install is an optional extra `sherpa = ["sherpa-onnx>=2.0.4"]`.
- Missing package → availability check before any download → warn and fall
  back to `whispercpp` (existing product rule: optional engine missing
  never stops startup).
- Model download is owned by `models.py`, not sherpa: pinned size + SHA-256,
  staged download, safe tar.bz2 extraction, atomic rename into
  `user_cache_dir("speakinput")/models/`.

## Why

- Strong EN+ZH dictation results in the 2026-12 research for the **0.6B**
  model: FLEURS en 4.23 %, zh 7.57 % CER; zh-TW dictation CER 6.3 % (vs
  Whisper large-v3-turbo: 4.38 % / 8.50 % / 9.1 %); Apache-2.0; runs on
  CPU-only wheels with NumPy in-process
  (`docs/research/stt-models-2026.md`, `local-stt-runtimes-2026-12.md`).
  (The 3.23/7.14/4.9 % figures belong to the 1.7B model, not this export.)
- sherpa-onnx is the only cross-platform runtime covering the shortlisted
  models with small wheels (17 MB on Linux beyond the model), NumPy input,
  per-stream language, and a Qwen3-ASR factory.
- 0.6B int8 is the only Qwen3 export curated by sherpa; 1.7B requires
  mlx-audio (macOS-only) or llama-server → out of scope.
- The advantage over Whisper large-v3-turbo is therefore modest on
  published benchmarks; T-0036 measures both on the user's own clips before
  the docs recommend Qwen as the default.

## Alternatives rejected

- mlx-audio + Qwen3-ASR-1.7B: macOS/Apple Silicon only, heavier deps.
- onnx-asr: no prompt/language controls, duplicate of sherpa's role.
- llama.cpp server: extra process, open prompt/language bugs.
- Transformers/PyTorch: multi-GB dependency stack.
- Passing the layered `initial_prompt` as sherpa hotwords: known leakage on
  silence/short clips; could inject words the user did not say.

## Consequences / limits

- 879 MB first-use download (unpacked ~1 GiB); needs ~2 GiB free disk.
  Download redirects to `release-assets.githubusercontent.com` (allowlisted
  host, HTTPS only; see contracts/protocols.md).
- CPU RTF estimate 0.12–0.15 on 4 Xeon threads; third-party CPU peak RSS
  2.5–4.0 GB (`speakmore` benchmark, 2026-10-17); both must be measured on
  the target machine (T-0036).
- No streaming/partials, no word timestamps, no translation for Qwen in v1.
- 15 s slice boundaries can split a word; accepted limitation.
- PyInstaller frozen build must include sherpa-onnx data/onnxruntime
  binaries (see `operations/build.md`).
