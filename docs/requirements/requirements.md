# Requirements — STT engine and model upgrade

Each requirement is individually testable. `stability` = must-have (MVP).
Citations are to the current source at design time; line numbers move.

## A. Model selection and config validation

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-001 | `[transcribe].engine = "sherpa_onnx"` is accepted alongside `whispercpp`, `faster_whisper`, `apple`. Any other string fails config load with exit code 1 and a message naming the allowed engines. | T-0001 |
| REQ-STT-002 | With `engine = "sherpa_onnx"`, the only valid `profile.*.model` is `qwen3-asr-0.6b`. Any other value fails config load with exit 1; the message names the profile, the engine, the offending value, and the allowed value. | T-0002 |
| REQ-STT-003 | With any non-`sherpa_onnx` engine other than `apple`, `qwen3-asr-0.6b` fails config load with exit 1; the message names the engine's allowed models. | T-0002 |
| REQ-STT-004 | `whispercpp` accepts `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0` in addition to the current list (`config.py:36-45`). Exact, case-sensitive match. | T-0003, T-0007 |
| REQ-STT-005 | `faster_whisper` accepts `large-v3-turbo` in addition to the current list and rejects `large-v3-turbo-q5_0` / `large-v3-turbo-q8_0` with exit 1 naming `faster_whisper`. | T-0003, T-0008 |
| REQ-STT-006 | `apple` ignores `profile.model`: any model name in the catalog (including `qwen3-asr-0.6b` and turbo names) is accepted. `ensure_model` for `apple` does not create, download, or check any file. | T-0004, T-0009 |
| REQ-STT-007 | `large-v3-turbo*` are multilingual: `language = "zh"` and `"auto"` are accepted. The existing `.en` rule is unchanged: an English-only model rejects only `language` values outside `("auto", "en")` (i.e. `zh`); `.en` + `auto` stays valid and the existing runtime auto-upgrade at `resolve_for_language` still runs. | T-0003, T-0005 |
| REQ-STT-008 | A profile model that does not belong to the selected engine (any combination) fails at config load with exit 1 before any download or package import, naming profile + engine. | T-0002 |
| REQ-STT-009 | Existing configs (no `engine` key, `model = "small"`) load and behave as before; no new rule rejects them. | T-0005 |

## B. Engine initialisation, fallback, reporting

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-010 | With `sherpa_onnx` + `qwen3-asr-0.6b` and a valid installed `sherpa_onnx` (`from_qwen3_asr` present), the engine is used and no Whisper model file is loaded or downloaded for that profile. | T-0018, T-0036 |
| REQ-STT-011 | If `sherpa_onnx` is not importable, or lacks `from_qwen3_asr`, the app does not fail and does not download the Qwen model: it prints one stderr warning naming the cause and "falling back to whispercpp", then starts with the fallback model (REQ-STT-012). | T-0019, T-0023, T-0035 |
| REQ-STT-012 | Fallback model rule: if the profile's model is a valid `whispercpp` name (or a `.bin` path), that model is used; otherwise the multilingual default `small` is used. The Qwen name is never passed to `whispercpp`. | T-0023, T-0025 |
| REQ-STT-013 | Fallback applies for the whole run and all profiles; profile `language` values (`en`, `zh`, `auto`) remain valid because `small` supports both languages. | T-0023 |
| REQ-STT-014 | If `sherpa_onnx` initialises but recognizer construction raises, the app warns, falls back per REQ-STT-012, and leaves the Qwen cache on disk. | T-0024 |
| REQ-STT-015 | If `engine = "whispercpp"` (default or explicit) fails to initialise, the error propagates (startup fails non-zero) as today (`transcriber.py:591-592`). | T-0023 |
| REQ-STT-016 | The startup banner reports the **effective** engine and the **effective** model per profile after a fallback, not the configured ones. | T-0029, T-0035, T-0029 |

## C. Model sharing and per-call language

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-017 | Two profiles with the same resolved model and same `beam_size` share one transcriber instance: one model load, one download, one banner instance. | T-0026 |
| REQ-STT-018 | One shared instance serves profiles with different `language` values: the language passed on a transcription applies to that call only and never to another profile's next call. | T-0020, T-0022, T-0026, T-0027 |
| REQ-STT-019 | Cache key is `(model_ref_identity)` plus `beam_size` **only for `whispercpp`** (where beam strategy is fixed at construction). For `faster_whisper`, `apple`, `sherpa_onnx`, `beam_size` is not in the key, so profiles differing only in `beam_size` share one instance. Profiles differing in `initial_prompt`/`translate` always share. For sherpa, differing `beam_size`/`initial_prompt`/`translate` produce no error and no effect on output. | T-0018, T-0026 |
| REQ-STT-020 | Profiles using two different Whisper model names (e.g. `large-v3-turbo-q5_0` and `large-v3-turbo-q8_0`) load two instances; identical names share one. | T-0026 |

## D. Download, cache, integrity

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-021 | If the Qwen model is absent or incomplete when `sherpa_onnx` starts, the app downloads and unpacks it before the hotkey listener starts, printing progress to stderr. | T-0010, T-0011, T-0034 |
| REQ-STT-022 | The Qwen model lives only under `user_cache_dir("speakinput")/models/` (platformdirs; Lin. `~/.cache/speakinput/models`, macOS `~/Library/Caches/speakinput/models`), not in pywhispercpp's cache. Error messages print the path. | T-0010, T-0012 |
| REQ-STT-023 | Before downloading, stale transient paths for this model (`<dirname>.part`, `.staging-<dirname>-*`, and `<dirname>.old-*` only when the final dir is complete) are swept best-effort, then free space on the cache filesystem is checked against archive size + unpacked estimate + 256 MiB headroom + the size of any existing incomplete final directory. Insufficient space exits 2 with required/available bytes and path **before** creating the cache root or any file. | T-0015 |
| REQ-STT-024 | Download is staged (`.part` archive + staging dir in the cache root) and promoted by atomic rename only after checksum, extraction, and required-file checks pass. Any failure or interruption leaves no directory that a later run treats as complete, and staging paths are removed on handled failure. | T-0011, T-0013 |
| REQ-STT-025 | The downloaded archive is verified against pinned byte size and SHA-256 **before** extraction. A mismatch aborts with exit 2, prints model name and expected/actual digest, and deletes staging data. | T-0011, T-0012 |
| REQ-STT-026 | An existing final model directory is accepted when all required files exist and are non-empty; otherwise it is repaired by the staged download path. If repair is required but the cache is not writable, exit 2 names the path and permission problem; a complete model in a read-only cache starts normally. | T-0010, T-0014, T-0016 |
| REQ-STT-027 | Any download/unpack failure (network error, HTTP error, disk full, permissions) raises `ModelDownloadError`; the CLI prints `model error: ...` and exits 2 with no ready directory. | T-0013, T-0016 |
| REQ-STT-028 | Archive extraction rejects members with absolute paths, `..` traversal, symlinks/hardlinks/devices. The model directory is located by finding `conv_frontend.onnx` inside the extracted tree, not by assuming the archive's top-level name. | T-0011, T-0017 |

## E. Qwen transcription behaviour

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-029 | Audio is passed as 1-D float32 mono with the configured sample rate (`audio.sample_rate`, default 16000). Empty audio returns `""` without calling the model. Audio longer than `_SHERPA_SLICE_SECONDS = 15` s is split into consecutive non-overlapping slices of at most 15 s, each decoded in its own stream with the same language, and the stripped slice texts are joined in order with a single space, so long presses are never silently truncated by the 512-token KV budget. Output is stripped and goes through the existing `zh_conversion` and injection path unchanged. | T-0020, T-0037, T-0036 |
| REQ-STT-030 | Per-call language mapping for Qwen: `en` → `English`, `zh` → `Chinese` via `stream.set_option("language", ...)`; `auto` → option not set. | T-0020 |
| REQ-STT-031 | Qwen does not receive `initial_prompt` or any hotword string. Default, set, and empty prompts produce identical calls; no prompt-derived text appears on silence. | T-0021, T-0036 |
| REQ-STT-032 | For Qwen, `beam_size`, `translate`, `gpu_device` are ignored; `beam_size` bounds validation still applies. `use_gpu = true` prints one warning line that sherpa runs CPU-only and continues; `auto` and `false` print no GPU warning. | T-0018, T-0036 |
| REQ-STT-033 | A transcription exception or timeout follows the existing recovery path (`app.py:1297-1368`): model ensure (unbounded) then constructor (bounded by `transcribe_timeout_s`), reload, retry up to `transcribe_retries`, then drop the chunk with a warning, never switching engine silently. A reload replaces every profile key that shared the old instance. After a Qwen timeout the abandoned daemon decode may still hold the old instance until it returns; this is an accepted memory risk (RISK-0001), not silently masked. | T-0028 |
| REQ-STT-034 | `--diagnose` uses the configured engine, model, `use_gpu`, `gpu_device`, and `n_threads` for bootstrap and warmup. | T-0033 |

## F. CLI

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-035 | `-L/--list-models` lists all curated models grouped by engine (whispercpp, faster_whisper, apple, sherpa_onnx), works with no config file, no sherpa package installed, downloads nothing, exits 0. | T-0030 |
| REQ-STT-036 | `-m/--model` accepts every catalog model name (union across engines); an unknown name is an argparse error (exit 2) before config load. A name valid for a different engine switches to the first engine that accepts it and remaps incompatible profile models to that engine's default; `--engine NAME` overrides the engine directly (same remap, except `apple`). Incompatible config without an override still fails validation exit 1 before any download. | T-0031, T-0032 |
| REQ-STT-037 | `-m` still overrides the primary profile only; the secondary profile is unchanged; turbo and qwen names can be selected. | T-0032 |
| REQ-STT-038 | Config overrides applied on the CLI are re-validated before startup (`-m`, `-g`, `--gpu-device`, `--threads`, etc.); an invalid result exits 1 with `config error: ...`. | T-0032 |

## G. Run-time switching

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-STT-039 | The startup banner prints one `transcribe:` line naming the effective engine and its GPU/CPU summary (`engine_gpu_summary`), profile lines with the effective model per profile, and the existing `models : loaded ...` shared-instance summary. | T-0029 |
| REQ-STT-040 | `[transcribe].engine` is read once per run. Between runs there is no migration or cache deletion; selecting an engine whose catalog does not contain the configured profile models fails at config load (exit 1) before import/download. | T-0002, T-0032 |

(Trace for every ID: `docs/testing/trace.md`.)

## Assumptions

- A1: `sherpa-onnx>=2.0.4` PyPI wheels exist for Linux x86_64/aarch64 and macOS x86_64/arm64 and expose `OfflineRecognizer.from_qwen3_asr`. If not, REQ-STT-011 handles it.
- A2: `small` is the fallback default (multilingual, existing app default).
- A3: Existing gates (silence floor, VAD, trim), `zh_conversion`, trailing space, single-instance lock, busy lock, and `transcribe_timeout_s` apply unchanged to Qwen output.
- A4: sherpa `accept_waveform(sample_rate, audio)` resamples to the model rate (confirmed in sherpa docs log: 44.1 kHz input resampled to 16 kHz).
- A5: `-P/--initial-prompt` remains accepted and is ignored by Qwen (same as `apple`).
