# MOD-0004 — `app.py` (orchestration)

**Purpose:** build and cache transcribers, run the press lifecycle, apply
recovery, and print the banner.

**Must not:** know model download details (delegates to `models`) or engine
internals (delegates to `transcriber`).

## Changes

### Two helper steps instead of one monolith (keeps reload's bounded split)

    def _resolve_model(profile, *, engine, name_cache) -> tuple[str, str, str | Path]
        # returns (effective_engine, effective_model_name, model_ref)

    def _construct_transcriber(profile, *, effective_engine, model_ref,
                               use_gpu, gpu_device, n_threads) -> Transcriber

`App._reload_transcriber` calls `_resolve_model` **outside**
`_bounded_call` (download/ensure is intentionally unbounded, as today
`app.py:1383-1403`) and wraps only `_construct_transcriber(...
allow_fallback=False)` in `_bounded_call(timeout_s=transcribe_timeout_s)`.
If that bounded construct raises `TranscriberError` for a non-whispercpp
engine, the reload computes the fallback model, calls `ensure_model`
unbounded, and runs a second bounded construct on `whispercpp` — so no
download ever happens inside the timeout. `_build_transcribers` calls
both directly (startup is not bounded); the factory's own fallback stays
enabled there.

The fallback warning is deduped by `(engine, profile.model)` in a
run-scoped `App._warned_engines` set shared with reloads (one warning per
model name per run).

`_resolve_model`:
1. `effective_engine = engine`; `model_name = profile.model`.
2. If `engine != "whispercpp"` and `engine_available(engine)` is
   `(False, reason)`:
   - if `(engine, model_name)` not already warned this run, print
     `[transcribe] engine '<engine>' unavailable (<reason>); falling back
     to whispercpp with model '<fb>'` where `fb =
     resolve_for_language("whispercpp", whisper_fallback_model(model_name),
     profile.language)[0]`;
   - `effective_engine = "whispercpp"`; `model_name = fb`; warn once only
     (module-level set or `name_cache` sentinel).
3. `model_name, upgrade_msg = resolve_for_language(effective_engine,
   model_name, profile.language)`; print the upgrade message once per
   model name.
4. `name_cache[(effective_engine, model_name)]` holds the resolved
   `model_ref`; if absent, `ensure_model(model_name,
   engine=effective_engine)` is called and stored. This is a pre-call cache,
   so two profiles sharing a model call `ensure_model` once (T-0026).

`_construct_transcriber`:
- `effective_engine == "whispercpp"` → construct `WhisperCppTranscriber(
  model=model_ref, language=profile.language, beam_size=profile.beam_size,
  initial_prompt=profile.initial_prompt, use_gpu=…, gpu_device=…,
  n_threads=…)` directly (keeps tests monkeypatching
  `speakinput.app.WhisperCppTranscriber` working).
- else → `create_transcriber(engine=effective_engine, model=model_ref,
  language=profile.language, beam_size=profile.beam_size,
  initial_prompt=profile.initial_prompt, use_gpu=…, …)`.
- Returns the instance. If `create_transcriber` fell back internally
  (recognizer init error), its returned object is a
  `WhisperCppTranscriber`; callers detect the effective engine via
  `getattr(t, "ENGINE_NAME", effective_engine)`.

### `_build_transcribers(...)`

Signature unchanged (`profiles, transcriber_overrides=None, *, use_gpu,
gpu_device, n_threads, engine`).

- Cache key: `(str(model_ref), profile.beam_size)` when
  `effective_engine == "whispercpp"`, else `(str(model_ref),)` — REQ-STT-019.
  Profiles with the same key share one instance even with different
  `language`/`initial_prompt`.
- Returns `by_key` (profile key → transcriber).

### `App._transcribe_with_recovery`

- `_bounded_call(transcriber.transcribe, audio,
  self.config.audio.sample_rate, initial_prompt=prompt or None,
  language=profile.language, timeout_s=timeout, name="transcribe")`
  (REQ-STT-018).
- The existing timeout/exception reload + retry loop is unchanged. After a
  Qwen timeout the abandoned daemon call may still hold the old instance;
  bounded memory is a documented risk (RISK-0001), not masked.

### `App._reload_transcriber`

- Resolve (unbounded, with a fresh `name_cache`) → bounded construct.
- On success, replace every `self.transcribers[k]` whose current value
  `is` the old instance for the reloaded profile, so shared profiles stay
  shared; update effective metadata for those keys (REQ-STT-033).

### Banner

- Effective engine per run = `ENGINE_NAME` of the first transcriber that
  exposes a string `ENGINE_NAME`, else `config.transcribe.engine`.
- Profile line model: if the profile's transcriber has a string
  `ENGINE_NAME` different from `config.transcribe.engine`, show
  `resolve_for_language("whispercpp", whisper_fallback_model(profile.model),
  profile.language)[0]` (fallback model); else show `profile.model`. This
  keeps existing Whisper banner text unchanged (REQ-STT-009) and reports
  the fallback model after an engine fallback.
- `transcribe: engine=<effective engine>, <engine_gpu_summary(effective
  engine, cfg.use_gpu, cfg.gpu_device)>`.
- `models : loaded N into memory` shared line unchanged.

## INVARIANTS

- One engine per run: all profiles use the same effective engine.
- Bootstrap completes (including downloads) before listeners start.
- No new locks; the event worker remains the only caller of `transcribe`.
- `ensure_model` is never inside a bounded-call timeout.

## VERIFICATION

T-0026..T-0029, T-0034, T-0035.
