# Architecture Overview — STT engine upgrade

Scope: the change described in `docs/requirements/`. The rest of the system
(audio capture, VAD, hotkeys, injection, recovery, platforms) is unchanged
and documented in `../architecture.md`, `../error-recovery.md`,
`../platforms.md`.

## Context

```
config.toml ──► config.Config (validated, engine-aware)
                    │
              app._resolve_model → models.ensure_model
              app._construct_transcriber
                ├─ transcriber.engine_available
                └─ create_transcriber
                        ├─ WhisperCppTranscriber   (whispercpp, pywhispercpp, .bin)
                        ├─ FasterWhisperTranscriber(faster_whisper, HF name)
                        ├─ AppleSpeechTranscriber  (apple, OS)
                        └─ SherpaOnnxTranscriber   (sherpa_onnx, model dir)
                                 │
              app._transcribe_with_recovery ──► transcribe(audio, sr,
                                                initial_prompt=…, language=profile.language)
```

Dependencies (acyclic):

```
cli ──► config ──► models
 │        │
 └──────► app ──► transcriber ──► models
                 │
                 └─(lazy) sherpa_onnx / faster_whisper / pywhispercpp / Speech
```

`models.py` has no dependency on `config`, `transcriber`, or `app` and
imports no engine package at module load (`pywhispercpp` and `urllib` are
lazy).
`transcriber.py` depends on `models` for `whisper_fallback_model`,
`resolve_for_language`, `ensure_model` (factory fallback), and
`QWEN3_ASR_REQUIRED_FILES`.
`config.py` imports `models.ENGINES`, `models.models_for`,
`models.get_spec` for validation (new dependency direction: config → models).

## Modularization decision

**No new modules.** The existing five-module split owns everything this
change needs:

| Module | Why it stays a module | Change |
|---|---|---|
| `models.py` (MOD-0001) | model catalog + bootstrap; must be testable with fake HTTP/bytes | becomes engine-aware catalog + sherpa downloader/verifier |
| `config.py` (MOD-0003) | validation is a separate, testable boundary | engine-first validation, engine-scoped model lists |
| `transcriber.py` (MOD-0002) | runtime abstraction; engines lazy-import their packages | + `SherpaOnnxTranscriber`, `engine_available`, `engine_gpu_summary`, per-call language |
| `app.py` (MOD-0004) | orchestrates bootstrap, cache sharing, recovery | `_resolve_model` + `_construct_transcriber` split, cache key `(model_ref, beam_size)` only for whispercpp, per-call language, effective banner metadata |
| `cli.py` (MOD-0005) | user entry + exit codes | `-m` union choices, `-L` per engine, re-validate overrides, diagnose uses engine |

Not creating: a separate `sherpa.py` (one engine class, no second caller),
a `registry.py` (catalog lives in `models.py`; engine classes in
`transcriber.py`), a per-engine transcriber factory per file (no
duplication trigger). No new runtime state; single-instance lock already
serializes downloads.

## Startup (bootstrap) flow

```
cli.main
  load_config (validate: engine first, then per-profile model)
  apply overrides → config.validate()   # REQ-STT-038
  App(config)
    _build_transcribers(profiles, engine=cfg.transcribe.engine, …)
      name_cache = {}                      # (effective_engine, model_name) → model_ref
      for each profile:
        effective_engine, model_name, ref = _resolve_model(profile, …)
          if engine != whispercpp and not engine_available(engine):
              warn once; effective = whispercpp;
              model = resolve_for_language("whispercpp",
                        whisper_fallback_model(model), language)
          model = resolve_for_language(effective, model, language)
          ref = name_cache.get((effective, model)) or ensure_model(...)
        t = _construct_transcriber(...)
          WhisperCppTranscriber(...) if effective==whispercpp else
          create_transcriber(engine=effective, model=ref, …)
            (catches TranscriberError → warns → ensure_model(fallback)
             → WhisperCppTranscriber(model=fallback_ref))
        cache[(str(ref), beam_size if effective=="whispercpp" else None)] ← t
    _print_banner: effective engine + effective model tracked per profile
  start listeners
```

`App._reload_transcriber` reuses `_resolve_model` (unbounded, includes
`ensure_model`) and only wraps `_construct_transcriber` in
`_bounded_call(transcribe_timeout_s)`, then replaces every
`self.transcribers[k]` whose value was the old instance.

## Per-press flow

Unchanged: listen → record → release → trim → speech gate →
`_transcribe_with_recovery(transcriber, audio, profile, prompt)` →
`transcribe(audio, sample_rate, initial_prompt=prompt or None,
language=profile.language)` → `zh_conversion` → inject.

## Design risks

| ID | Risk | Mitigation |
|---|---|---|
| RISK-0001 | sherpa-onnx PyPI wheel CPU-only; Qwen3-ASR 0.6B accuracy is only modestly better than Whisper turbo on benchmarks (en 4.23 vs 4.38 %, zh 7.57 vs 8.50 %, zh-TW 6.3 vs 9.1 %); third-party CPU peak RSS 2.5–4.0 GB and RTF 0.12–0.15 on 4 Xeon threads; a timed-out decode thread may overlap a reloaded instance (default `transcribe_retries=2`, so up to 3 attempts) | keep Whisper engines selectable; measure accuracy/latency/RSS on target in T-0036; document memory; users can lower `recovery.transcribe_retries` |
| RISK-0006 | Qwen `max_total_len=512` truncates long presses; ≤15 s slicing assumes prompt overhead fits the budget | fixed 15 s slicing + per-slice decode (REQ-STT-029); verify token budget in T-0036, lower slice length if sherpa logs truncation |
| RISK-0002 | Upstream release asset `asr-models` is mutable; asset could change | pinned size + sha256; mismatch fails closed with clear error |
| RISK-0003 | Qwen prompt/hotword leakage on silence | `initial_prompt` never sent to sherpa; VAD/silence gate stays in front |
| RISK-0004 | Per-call language changes `Transcriber` protocol | all four engines implement/accept `language=None`; existing calls remain valid |
| RISK-0005 | `sherpa-onnx` wheel/onnxruntime size and PyInstaller bundling | lazily imported; optional extra; frozen-build hidden-import note in `operations/build.md` |
