# ADR-0003 — Add Whisper `large-v3-turbo` models

**Status:** accepted (design).

## Decision

Add to the Whisper catalog:
- `whispercpp`: `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0`
  (present in pywhispercpp `AVAILABLE_MODELS`; verified in the installed
  dev wheel `constants.py:40-42`). **Bump `pyproject.toml` to
  `pywhispercpp>=1.5.2`**: the current `>=1.2` lower bound does not
  guarantee the turbo names, and 1.5.2 is the release that fixes the CJK
  tokenization bug (`docs/research/local-stt-runtimes-2026-12.md:200,206`).
  `ensure_model` still checks `AVAILABLE_MODELS` at runtime as a guard.
- `faster_whisper`: `large-v3-turbo` only (CTranslate2 model name; ggml
  quant suffixes are not valid).

All are multilingual (`english_only=False`); language rules unchanged.
No change to prompt handling, GPU probing, or cache location for whisper.

## Why

- A real accuracy step over `small`/`medium` with no code change in the
  engine adapter; OAL 8.75 % vs large-v3 and much faster than large-v3.
- TheWhisper large-v3-turbo variant (OAL 5.65 %) has no whisper.cpp
  support and needs PyTorch/ONNX — rejected for this release.

## Alternatives rejected

- Defaulting `large-v3-turbo` over `small`: too heavy (~574 MB–1.6 GB) to
  change the default; users opt in.
- Adding only the unquantised name: quantised variants cost nothing and
  are the practical CPU choices.

## Consequences

- README model table, `-L` output, and `-m` choices gain the names.
- `faster_whisper` + quant suffix is a config error handled by validation.
- `pywhispercpp>=1.5.2` also fixes the Chinese `UnicodeDecodeError` in
  token text and rejects older wheels; macOS Intel has no pywhispercpp
  1.5.3 wheel (unchanged platform constraint).
- Known unrelated risk: `faster-whisper` fresh installs with PyAV 19 can
  break (`docs/research/local-stt-runtimes-2026-12.md:138,146`); no pin is
  added in this change (out of scope), documented in `operations/build.md`.
