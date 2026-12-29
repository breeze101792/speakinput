# Flows

Use cases for the Qwen3 engine and Whisper large-v3-turbo models. Each step
names the module responsible (`models`, `transcriber`, `config`, `app`, `cli`).

## F1 — First run with `sherpa_onnx`

**Trigger:** `config.toml` has `[transcribe] engine = "sherpa_onnx"` and both
profiles `model = "qwen3-asr-0.6b"`; Qwen model not in the app cache.

1. `cli` parses args, takes the single-instance lock, loads and validates
   config (`config` checks engine first, then model membership).
2. `app` builds transcribers for each profile (`_build_transcribers`):
   resolves model per engine, calls `models.ensure_model("qwen3-asr-0.6b",
   engine="sherpa_onnx")`.
3. `models.ensure_model`:
   - final dir missing → disk-space check → download to `<archive>.part`
     while hashing → verify size + sha256 → extract to staging (safe
     members only) → find dir with `conv_frontend.onnx` → atomic rename to
     final → delete archive/staging.
   - prints `checking model qwen3-asr-0.6b...`,
     `downloading qwen3-asr-0.6b (838 MiB)...`, progress at 10 % steps,
     `model ready: <dir>` on stderr.
4. `transcriber.create_transcriber` imports `sherpa_onnx`, constructs
   `SherpaOnnxTranscriber` (CPU, `num_threads = min(4, cpu_count)` when
   `n_threads=0`), one instance.
5. Second profile finds the same `(effective_engine, model_name)` in the
   bootstrap name cache (no second `ensure_model`) and reuses the cached
   instance (cache key `(str(model_dir),)` — no `beam_size` component for
   sherpa).
6. `app` prints banner: engine `sherpa_onnx`, two profile lines with
   `model=qwen3-asr-0.6b`, `models : loaded 1 into memory (shared: 1
   transcriber, 2 profiles)`.
7. Listener starts. Press → transcribe → inject.

**Branches**
- Model dir present and required files non-empty → step 3 fast path.
- Model dir present but a required file missing/empty → step 3 repairs via
  staging; old dir renamed aside then removed.
- `use_gpu = true` → one warning line in step 4; continue CPU.

**Failure / recovery**
- `sherpa_onnx` missing or no `from_qwen3_asr` → step 4 raises
  `TranscriberError` before any Qwen download; `create_transcriber` falls
  back to `whispercpp` with `small` (F3).
- Insufficient disk space → `ModelDownloadError` before any write; `cli`
  prints `model error: ...`, exit 2.
- Download / checksum / unpack failure → staging and `.part` removed;
  `ModelDownloadError`; exit 2.
- Read-only cache, complete model → fast path, starts. Read-only cache,
  repair needed → `ModelDownloadError` naming path; exit 2.

## F2 — English + Chinese profiles sharing `qwen3-asr-0.6b`

**Trigger:** primary `language = "en"`, secondary `language = "zh"`, both
`model = "qwen3-asr-0.6b"`, engine `sherpa_onnx`.

1. Primary bootstrap loads the model once; secondary reuses the instance
   (same model, same `beam_size`).
2. Primary press: `app` calls `transcribe(audio, 16000, initial_prompt=...,
   language="en")`; `SherpaOnnxTranscriber` creates a stream, sets option
   `language=English`, decodes, returns stripped text. `zh_conversion`
   skipped (no CJK). Injected.
3. Secondary press on the same instance: `language="zh"` → option
   `Chinese`; output goes through `zh_conversion` (default traditional).
4. Alternating presses: each call sets only its own stream option; no
   state leaks between calls.

**Branches**
- Press longer than 15 s → audio split into consecutive ≤15 s slices, each
  decoded with the same language and concatenated in order.
- Profile with `language = "auto"` → no language option set; model
  decides per call.
- Profiles differ in `initial_prompt`/`beam_size` (not 1) → still shared
  only if `beam_size` equal; Qwen ignores both.

**Failure / recovery**
- Qwen `decode_stream` raises or exceeds `transcribe_timeout_s` → existing
  recovery reloads, retries up to `recovery.transcribe_retries`; reload
  updates every profile key that pointed at the old instance. After
  retries are exhausted the chunk is dropped with a warning; next press
  uses the reloaded instance or the old one (existing behaviour).

## F3 — Engine missing / init failure → Whisper fallback

**Trigger:** `engine = "sherpa_onnx"`, package missing, or recognizer
construction raises.

1. `app._resolve_model` first calls `transcriber.engine_available(engine)`
   → `(False, reason)` when `sherpa_onnx` is not importable or lacks
   `OfflineRecognizer.from_qwen3_asr`. This happens **before**
   `ensure_model`, so no Qwen archive is downloaded.
2. `_resolve_model` prints one warning:
   `[transcribe] engine 'sherpa_onnx' unavailable (<reason>); falling back
   to whispercpp with model 'small'`.
3. Fallback model = `resolve_for_language("whispercpp",
   models.whisper_fallback_model(model), profile.language)` → `small`
   (or the multilingual upgrade if the model was `.en` + `zh`/`auto`).
4. `_resolve_model` ensures the fallback model
   (`ensure_model("small", engine="whispercpp")`, downloading if absent);
   `_construct_transcriber` builds `WhisperCppTranscriber(model=<path>,
   language=profile.language)` (same constructor the whispercpp engine
   uses, so tests can still patch `WhisperCppTranscriber`).
5. `create_transcriber` keeps a second-layer catch for `TranscriberError`
   raised during recognizer construction (e.g. sherpa model init fails):
   it warns, computes `fb = whisper_fallback_model(model)`, resolves it
   through `ensure_model(fb, engine="whispercpp")` (so a download failure
   is a `ModelDownloadError` → `model error:` exit 2, not a raw
   pywhispercpp exception), then builds `WhisperCppTranscriber(model=
   <path>)`. (REQ-STT-014, REQ-STT-027)
6. Banner shows effective engine `whispercpp`, effective model `small`.
7. Listener starts; hotkeys work as stock Whisper.

**Failure / recovery**
- `small` download fails → `model error: ...`, exit 2.
- `whispercpp` itself broken → exit non-zero with the underlying error.
- User installs `sherpa-onnx` and reruns → F1 path; Qwen cache reused.

## F4 — Whisper `large-v3-turbo` on an existing config

**Trigger:** engine `whispercpp` (default), primary changes to
`model = "large-v3-turbo-q5_0"` (or `-m large-v3-turbo`); secondary stays
`small`.

1. Config validates: turbo names in whispercpp catalog; multilingual.
2. `ensure_model("large-v3-turbo-q5_0", engine="whispercpp")` → pywhispercpp
   download to its cache (574 MiB q5_0 / 874 MiB q8_0 / 1.62 GB full).
3. Two transcribers (different model paths); banner shows 2 loaded.
4. Prompt, continuity hints, beam size, GPU selection unchanged.

**Branches**
- `faster_whisper` + `large-v3-turbo`: valid; `ensure_model` returns the
  name string; faster-whisper fetches from HF on init.
- `faster_whisper` + `-q5_0`/`-q8_0`: validation error exit 1.
- `-L` shows the new names without downloading.

**Failure / recovery**
- Download failure → existing `ModelDownloadError` path, exit 2.
- Model file deleted after startup → recovery reload re-ensures.

## F5 — Engine switch between runs

1. User edits `[transcribe].engine` and the profile models.
2. Next run validates engine first, then each profile's model.
3. Only the selected engine's models are ensured/downloaded; other cached
   models (Whisper `.bin`s, Qwen dir) stay on disk untouched.
4. Switching `engine` without updating models → exit 1 naming the required
   model before any import or download (REQ-STT-008, REQ-STT-040).
