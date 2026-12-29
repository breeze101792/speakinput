# Scope — STT model upgrade (Qwen3-ASR engine + Whisper large-v3-turbo)

Feature: add a second non-Whisper STT engine (`sherpa_onnx`, Qwen3-ASR-0.6B
int8) and add Whisper `large-v3-turbo` models to the existing Whisper engines.

## Must-have

| # | Item | Req |
|---|------|-----|
| M1 | `[transcribe].engine = "sherpa_onnx"` accepted; package `sherpa-onnx>=2.0.4` | REQ-STT-001 |
| M2 | Curated model `qwen3-asr-0.6b` valid only under `sherpa_onnx` | REQ-STT-002/003 |
| M3 | First-use download (~879 MB archive, ~1 GiB unpacked) into the app cache, before the listener starts | REQ-STT-021/022 |
| M4 | Per-profile `language` (`en`/`zh`/`auto`) applied per transcription call; one loaded instance shared | REQ-STT-017/018/030 |
| M5 | Whisper models: `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0` for `whispercpp`; `large-v3-turbo` for `faster_whisper` | REQ-STT-004/005 |
| M6 | New model names in CLI `-m/--model` and `-L/--list-models` | REQ-STT-035/036 |
| M7 | Engine-init failure falls back to `whispercpp` (same Whisper model if valid, else `small`), with a warning | REQ-STT-011/012 |
| M8 | Engine-aware config validation: model must belong to the selected engine | REQ-STT-001..009 |
| M9 | Download integrity: pinned size + SHA-256, safe atomic unpack, clean retry, disk-space check, read-only cache handling | REQ-STT-023..028 |
| M10 | Qwen ignores `initial_prompt`, `beam_size`, `translate`, `gpu_device`; CPU only in v1 with one warning if `use_gpu=true` | REQ-STT-031/032 |
| M11 | Startup banner shows effective engine and effective model per profile | REQ-STT-016/039 |

## Should-have

- `-L` shows models grouped by engine with size notes (REQ-STT-035).
- `--diagnose` uses the configured engine and model (REQ-STT-034).
- Existing `apple` engine no longer triggers a Whisper model download (REQ-STT-006).

## Out of scope (v1)

- Qwen3-ASR-1.7B, other Qwen sizes, any second sherpa model family.
- Cohere Transcribe 2 / Nano, Parakeet, SenseVoice, Fun-ASR, Moonshine, Nemotron.
- `mlx-audio`, llama.cpp, Transformers/PyTorch, vLLM, onnx-asr engines.
- Qwen hotword/prompt biasing (`initial_prompt` or continuity hints).
- Streaming / partial transcripts; GPU or CoreML acceleration for sherpa.
- Per-profile engine selection; `--engine` CLI flag.
- Absolute model-directory paths for sherpa (curated name only in v1).
- Model cache eviction, cache sharing with pywhispercpp.
- Migration or rewriting of existing configs.
- GUI / menu-bar / installer changes beyond docs (the build agent updates
  README, `config.example.toml`, `DESIGN.md`).

## MVP line

MVP = M1–M11. Everything in "Must-have" ships together; the fallback,
validation, and download-integrity rules are part of MVP, not follow-ups.
