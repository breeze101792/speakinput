# Data Model

## Entities

### Profile (unchanged fields; new vocabulary)

| Field | Type | Valid values | Notes |
|---|---|---|---|
| `key` | str | `VALID_HOTKEYS` | distinct across profiles |
| `model` | str | engine-scoped model name | validated against `transcribe.engine` |
| `language` | str | `auto`, `en`, `zh` | now applied per transcription call |
| `beam_size` | int | 1..10 | ignored by sherpa; part of transcriber cache key |
| `initial_prompt` | str | any | ignored by sherpa/apple |
| `zh_conversion` | str | off/simplified/traditional | post-processing, engine-independent |

### TranscribeConfig

| Field | Type | Valid values | Notes |
|---|---|---|---|
| `engine` | str | `whispercpp`, `faster_whisper`, `apple`, `sherpa_onnx` | single source: `models.ENGINES` |
| `use_gpu` | bool \| None | `auto`→None, true, false | sherpa: CPU only, warns if true |
| `gpu_device` | int | ≥0 | ignored by sherpa/apple |
| `n_threads` | int | ≥0 (0=auto) | sherpa: `min(4, cpu_count)` when 0 |

### ModelSpec (`models.py`)

| Field | Type | Meaning |
|---|---|---|
| `name` | str | config-facing model name |
| `engine` | str | owning engine |
| `kind` | str | `package` (engine lib downloads), `download` (we download), `none` |
| `english_only` | bool | rejects `language` not in `("auto", "en")` (i.e. `zh`); `.en` + `auto` is valid and upgraded at runtime by `resolve_for_language` |
| `multilingual_upgrade` | str \| None | swap target for `.en` + non-English |
| `dirname` | str | cache subdirectory (sherpa) |
| `url`, `size`, `sha256` | str, int, str | pinned download manifest (sherpa) |
| `unpacked_estimate` | int | bytes, for disk-space check |
| `required_files` | tuple[str] | relative paths that must exist, non-empty |

### Catalog

`whispercpp` (kind `package`, 11 names): `tiny.en`, `base.en`, `small.en`,
`tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`,
`large-v3-turbo-q5_0`, `large-v3-turbo-q8_0`.

`faster_whisper` (kind `package`, 9 names): the existing 8 + `large-v3-turbo`.
No ggml quant suffixes.

`apple` (kind `none`): empty list; `get_spec("apple", name)` returns `None`;
any name is accepted and ignored; no English-only check applies.

`sherpa_onnx` (kind `download`, 1 name): `qwen3-asr-0.6b`
- `dirname`: `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`
- `url`: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2`
- `size`: `878702423` bytes
- `sha256`: `393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96`
  (GitHub release asset digest, read 2026-12-29)
- `unpacked_estimate`: `1000000000` bytes (docs listing: 42M + 721M + 174M + tokenizer ~4M)
- `required_files`: `conv_frontend.onnx`, `encoder.int8.onnx`,
  `decoder.int8.onnx`, `tokenizer/vocab.json`, `tokenizer/merges.txt`,
  `tokenizer/tokenizer_config.json`
- licenses: model Apache-2.0 (Qwen3-ASR); runtime Apache-2.0 (sherpa-onnx)

Whisper `english_only` set: `tiny.en`, `base.en`, `small.en`
(`multilingual_upgrade`: `tiny`, `base`, `small`). All turbo names: `False`.

## Storage and lifetime

| Data | Location | Lifetime |
|---|---|---|
| Whisper model files | pywhispercpp cache (`~/.cache/pywhispercpp/models/`, macOS `~/Library/Application Support/pywhispercpp/models/`) | user-managed; unchanged |
| Qwen model dir | `user_cache_dir("speakinput")/models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` | persistent; reused; never auto-deleted |
| Download staging | `<cache>/models/<dirname>.part`, `<cache>/models/.staging-<dirname>-<pid>` | removed on success/failure |
| Transcriber cache (in memory) | `App.transcribers`, keyed by profile key; built from key `(str(model_ref), beam_size)` for `whispercpp`, else `(str(model_ref),)` | process lifetime |

## State transitions — sherpa model path

```
absent ──download ok, hash ok, extract ok, rename ok──► complete
  │                                                          │
  └─ any failure ─► absent (staging/.part removed)           │
                                                             ▼
complete ──required file missing/empty──► repair (same as absent; old dir renamed aside)
```

`complete` = final dir exists and every `required_files` entry exists with
size > 0.
