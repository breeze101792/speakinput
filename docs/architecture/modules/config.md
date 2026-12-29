# MOD-0003 — `config.py` (config load and validation)

**Purpose:** parse `config.toml` into frozen dataclasses and reject invalid
combinations before any model work starts.

**Must not:** import engine packages, download models, or build transcribers.

**Dependencies:** `models.ENGINES`, `models.models_for`, `models.get_spec`.
New direction: `config` → `models` (models does not import config).

## Changes

- `VALID_ENGINES = models.ENGINES` (no second list). Remove
  `VALID_MODELS` and `_ENGLISH_ONLY_MODELS`; model lists come from
  `models.models_for(engine)` / `ModelSpec.english_only`.
- `Config.validate()` order:
  1. Validate `self.transcribe.engine` first (existing message, allowed
     list from `VALID_ENGINES`).
  2. Engine `apple`: skip the model membership check and the English-only
     check entirely (model is ignored; any name accepted — REQ-STT-006).
  3. Other engines: `spec = models.get_spec(engine, profile.model)`; on
     `ModelNotFoundError` raise `ValueError`:
     `profile.<label>.model must be one of (<allowed for engine>) with
     engine=<engine>, got <value>`.
  4. Existing checks unchanged: language; English-only check uses
     `spec.english_only` with the **existing** condition
     `language not in ("auto", "en")` → error naming the model (so `.en` +
     `auto` stays valid, matching `config.py:465-472` and current tests);
     key, beam_size 1..10, zh_conversion, distinct keys, audio bounds,
     inject backend, engine knobs, recovery bounds.
- `Config.with_overrides(...)` unchanged in behaviour; callers must call
  `validate()` after applying overrides (CLI does, REQ-STT-038).

## PROVIDES

- `VALID_ENGINES`
- `Config.from_dict`, `Config.from_toml`, `Config.validate`,
  `Config.with_overrides` (signatures unchanged).
- No model-name constants exported from this module (callers use
  `models`).

## ERRORS

`ValueError` on any invalid config, with the message shapes above (CLI
prints `config error: <msg>`, exit 1).

## INVARIANTS

- A validated `Config` implies every profile model is valid for
  `transcribe.engine`.
- Reading config performs no I/O beyond the TOML file and no package
  imports.

## VERIFICATION

T-0001..T-0005 (engine validation, engine-model matrix, turbo/English-only
rules, apple, existing configs), T-0032 (post-override validation).
