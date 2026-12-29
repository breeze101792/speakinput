# Contracts — Schemas and Formats

**IF-0001** config TOML schema · **IF-0002** model catalog manifest ·
**IF-0003** cache layout.

## IF-0001 — `config.toml` (user-facing schema)

New/changed keys only; everything else is unchanged (see
`src/speakinput/config.py` and `config.example.toml`).

```toml
[transcribe]
engine = "whispercpp"     # whispercpp | faster_whisper | apple | sherpa_onnx

[profile.primary]
model = "small"           # must belong to the engine's model list
language = "auto"         # auto | en | zh   (applied per transcription call)

[profile.secondary]       # optional
model = "small"
language = "zh"
```

### Engine ↔ model matrix (exact, case-sensitive)

| Engine | Accepted `profile.*.model` |
|---|---|
| `whispercpp` | `tiny.en`, `base.en`, `small.en`, `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0` |
| `faster_whisper` | `tiny.en`, `base.en`, `small.en`, `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` |
| `apple` | none required — model is ignored; any catalog name accepted |
| `sherpa_onnx` | `qwen3-asr-0.6b` |

Validation rules:
1. `transcribe.engine` ∈ `("whispercpp","faster_whisper","apple","sherpa_onnx")`.
2. `profile.<label>.model` accepted for the engine (except `apple`, where
   model is ignored: skip rules 2 and 3).
3. `*.en` models + `language not in ("auto", "en")` → error (i.e. only
   `zh` is rejected; `.en` + `auto` stays valid, as today, and
   `resolve_for_language` upgrades it at runtime).
4. Existing language, key, beam, zh_conversion, audio, inject, recovery
   rules unchanged.

Error message shapes (`ValueError` → CLI prints `config error: <msg>`,
exit 1):
- `transcribe.engine must be one of ('whispercpp', 'faster_whisper', 'apple', 'sherpa_onnx'), got 'x'`
- `profile.primary.model must be one of (...,) with engine='sherpa_onnx', got 'small'`
- `profile.primary: model 'small.en' is English-only; set language to 'en' or 'auto', or pick a multilingual model.` (unchanged)

## IF-0002 — Model catalog manifest (`models.CATALOG`)

| Field | Type | Unit/range | Source |
|---|---|---|---|
| `name` | str | config name | — |
| `engine` | str | one of `ENGINES` | — |
| `kind` | str | `package` \| `download` \| `none` | — |
| `english_only` | bool | — | — |
| `multilingual_upgrade` | str \| None | catalog name | — |
| `dirname` | str | cache subdir | archive name |
| `url` | str | https | sherpa docs / GitHub release |
| `size` | int | bytes, > 0 | GitHub asset metadata 2026-12-29 |
| `sha256` | str | 64 hex | GitHub asset digest 2026-12-29 |
| `unpacked_estimate` | int | bytes | docs `ls -lh` listing |
| `required_files` | tuple[str] | relative paths | docs listing |

`sherpa_onnx` / `qwen3-asr-0.6b` value:

| Field | Value |
|---|---|
| `dirname` | `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25` |
| `url` | `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2` |
| `size` | `878702423` |
| `sha256` | `393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96` |
| `unpacked_estimate` | `1000000000` |
| `required_files` | `conv_frontend.onnx`, `encoder.int8.onnx`, `decoder.int8.onnx`, `tokenizer/vocab.json`, `tokenizer/merges.txt`, `tokenizer/tokenizer_config.json` |

Disk-space requirement before download:
`size + unpacked_estimate + 268435456` bytes (256 MiB headroom) =
2,147,137,879 bytes.

## IF-0003 — Cache layout

| Path | Content |
|---|---|
| `user_cache_dir("speakinput", appauthor=False)/models/<dirname>/` | unpacked Qwen model (only appears complete) |
| `.../models/<dirname>.part` | in-progress download (transient) |
| `.../models/.staging-<dirname>-<pid>/` | in-progress extraction (transient) |
| `.../models/<dirname>.old-<pid>/` | replaced incomplete dir (transient) |
| `user_cache_dir("speakinput", appauthor=False)/models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/conv_frontend.onnx` | required, non-empty |
| `.../encoder.int8.onnx`, `.../decoder.int8.onnx` | required, non-empty |
| `.../tokenizer/{vocab.json,merges.txt,tokenizer_config.json}` | required, non-empty |

Linux: `~/.cache/speakinput/models/…`; macOS:
`~/Library/Caches/speakinput/models/…`. Platform: `platformdirs` 4.x.
Whisper models stay in pywhispercpp's own cache (unchanged).
