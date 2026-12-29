# Test Plan — STT engine upgrade

## Strategy

All new logic is host-testable in Python with no network and no model
downloads:

- Pure functions (`models` catalog, `config` validation, fallback helper) —
  direct unit tests.
- `models.ensure_model` sherpa path — fake HTTP (`urllib.request.urlopen`
  patched to return a small in-memory tar.bz2 stream or raise), tmp cache
  dir via monkeypatched `_cache_root`.
- `SherpaOnnxTranscriber` — fake `sherpa_onnx` module injected into
  `sys.modules` (same pattern as `tests/test_transcriber.py`'s
  `_inject_faster_whisper`), recording factory kwargs, stream options,
  and `accept_waveform`/`decode_stream` calls.
- `app` integration — existing `_build_transcribers` / `App` tests extend
  with monkeypatched `ensure_model`, `engine_available`, and
  `WhisperCppTranscriber`; no real model files.
- `cli` — `main(argv)` with `--list-models`, `-m`, `--diagnose` patched to
  avoid audio.

Real-model verification (one manual smoke): 879 MB download, real decode,
language switching, timing vs Whisper on the target machine. Not in CI.

Framework: pytest (existing). Test files: `tests/test_models.py`,
`tests/test_config.py`, `tests/test_transcriber.py`, `tests/test_app.py`,
`tests/test_cli.py`, `tests/test_recovery.py`, plus the STT-upgrade files
`tests/test_sherpa_transcriber.py`, `tests/test_stt_app.py`,
`tests/test_stt_cli.py`.

## Existing tests that must be updated (expected breakage)

| Area | Why |
|---|---|
| `test_config.py` model/engine tests | `VALID_MODELS`/`_ENGLISH_ONLY_MODELS` removed; engine-model matrix; keep `.en` + `auto` accepted; `apple` skips model/English-only checks |
| `test_models.py` | `resolve_for_language(engine, model, language)` signature (6 call sites); `fake_pw_utils` fixture needs `large-v3-turbo*` names and `_pw_utils` becomes a lazily-imported accessor (patch the accessor or `pywhispercpp.utils`); unknown-engine/`apple` cases |
| `test_transcriber.py` | registry has 4 engines; fake module pattern copied for `sherpa_onnx`; protocol gains `language=None`; per-call language tests for whispercpp/faster_whisper; Apple per-call locale needs fake `Foundation`/`Speech`/`Locale` modules or is marked macOS-only (existing file only tests off-macOS rejection) |
| `test_recovery.py` | registry/validation list |
| `test_app.py` `ensure_model` monkeypatches (~26 sites) | `ensure_model` takes keyword `engine`; new `_resolve_model`/`_construct_transcriber` split (tests that patch `_build_transcribers` internals or `WhisperCppTranscriber`); cache key; banner test asserting `model=small` (line ~1223) must keep passing |
| `test_cli.py` `-m` choice tests, `-L` output | choices from catalog; grouped output; post-override validation changes expected exit codes for wrong-engine models |

## Host vs target

| Suite | Where | Proves |
|---|---|---|
| unit + fake-module + fake-HTTP | host/CI | contracts, error codes, state machine, validation |
| manual T-0036 | target machine (Linux/macOS) | real model download, decode, language, latency, no prompt leakage |

## Coverage target

Every REQ-STT-001..040 has at least one T in `cases.md` and is listed in
`trace.md`. Real-accuracy claims stay `unverified` until T-0036 is run.
