# ADR-0001 — Engine-aware model catalog in `models.py`

**Status:** accepted (design).

## Decision

`models.py` owns the only model catalog: `ENGINES`, `ModelSpec`, `CATALOG`,
`models_for(engine)`, `get_spec(engine, name)`, `all_model_names()`,
`ensure_model(name, *, engine="whispercpp")`, `resolve_for_language(engine,
model, language)`, `whisper_fallback_model(model)`.

`config.py` validates `transcribe.engine` first, then each profile's model
against that engine's catalog. `VALID_MODELS` and `_ENGLISH_ONLY_MODELS`
are removed from `config.py`; no duplicate lists exist in `cli.py`.

`ensure_model` keeps the name-first signature with keyword-only `engine`
so existing single-argument callers/tests remain valid. It returns:
whispercpp → `Path` to `.bin`; faster_whisper → model name `str` (no local
download); apple → name `str` (no-op); sherpa_onnx → `Path` to model dir.

## Why

- One non-Whisper model name makes the flat `VALID_MODELS` allowlist and
  `ENGLISH_ONLY_MODELS` set wrong: validation must be per engine.
- Current code downloads a ggml `.bin` for `faster_whisper` and for `apple`
  that those engines never load (`app.py:593`, `models.py:96`). Making
  `ensure_model` engine-aware removes the wasted download and matches the
  documented intent (`DESIGN.md:193-194`).
- Keeping the catalog function-free of engine imports keeps validation
  fast and testable without packages installed.

## Alternatives rejected

- Per-engine model lists inside each transcriber class: validation would
  import optional packages and duplicate engine knowledge.
- Keeping `VALID_MODELS` as the union and only special-casing Qwen: leaves
  faster-whisper/Apple downloads broken and allows engine/model mismatch
  to pass validation.
- `ensure_model(engine, name)` positional: silent argument-swap risk
  between two strings; keyword-only avoids it and preserves existing tests.

## Consequences

- `config.py` gains a dependency on `models.py` (acyclic).
- Existing tests that import `VALID_MODELS` / call single-arg
  `ensure_model` / monkeypatch `speakinput.app.ensure_model` need updates
  (documented in `docs/testing/cases.md`).
- CLI `-m` choices derive from `models.all_model_names()`.
