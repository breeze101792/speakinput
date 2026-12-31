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

## Config TUI additions (MOD-0003 delta, `--tui`)

Feature: `docs/requirements/features/config-tui.md`; ADR-0006. New PROVIDES:

### `save_config_preserving`

    save_config_preserving(config: Config, path: Path, original_text: str) -> Path

| Field | Content |
| --- | --- |
| Purpose | Apply `config` to the existing TOML text, preserving comments, key order, commented-out keys and untouched formatting; write atomically. |
| Parameters | `config` (in): validated `Config` (the caller validates; the writer does not). `path` (in): target file. `original_text` (in): exact text previously read from `path`, or `""` for an empty/new file; must be `""` or parse + construct a `Config` via `Config.from_dict(tomllib.loads(...))`. |
| Returns | `Path` written (a symlink target is resolved; the link is preserved). |
| Postconditions | (a) Re-parsing the written text with `tomllib.loads` + `Config.from_dict` yields a `Config` equal to `config`. (b) Every comment line, blank line and commented-out key of `original_text` is still present in the same relative order **except** comment lines inside a `[profile.secondary]` table that is removed with the table, and trailing blank lines at end of file (normalised to one terminator). (c) A key whose target value equals its loaded value is untouched (position, indentation, inline comment, formatting); float fields are compared after normalising int literals to `float` (`80` equals `80.0`). (d) A changed key present in a table is replaced in place by tomlkit mapping assignment `table[key] = value` with the Python value; on the pinned `tomlkit>=0.13,<1` (verified 0.15.3) this keeps the key's position, indentation and trailing comment (there is no `Trivia` setter; the writer does not touch trivia). (e) A changed key absent from an existing table is appended with the same assignment at the end of that table's container (after any comments trailing the table's last key, before the next table header). (f) A key absent from the file whose target equals its loaded value stays absent. (g) `audio.device = None` deletes the key; `transcribe.use_gpu = None` writes `"auto"`; a changed float is written with a decimal point; an unchanged integer literal in a float field is not rewritten; strings are serialized by tomlkit from the Python `str` (escaping done by tomlkit; the round-trip check proves the value). (h) A missing table whose section is present in `config` is created with all its fields in catalog order. The two profile tables (`profile.primary` and `profile.secondary`) are set on the `profile` container, so they render together in the profile region (before the next non-profile table header): a missing `[profile.secondary]` renders at the end of the `profile` region (after any comments that follow `[profile.primary]`); a missing `[profile.primary]` added next to an existing `[profile.secondary]` renders after it; when no `[profile.*]` table exists at all, the new `profile` container is appended at the end of the document (after existing non-profile tables). Other missing tables (`audio`, `inject`, `transcribe`, `recovery`) are set on the document root and render at the end of the file in canonical order. (i) A `[profile.secondary]` table present while `config.secondary is None` is deleted with all its lines (comments above the table stay; comments inside the table are removed with it). (j) Output ends with exactly one line terminator: `\r\n` when `original_text` used CRLF on every line ending and contained no bare `\n`, otherwise `\n`; trailing blank lines are dropped. (k) On any failure the target file is unchanged and no temp file remains. |
| Preconditions | `original_text` is `""` or valid TOML constructible into `Config`; it is the text decoded from the file bytes (UTF-8, no BOM). |
| Side effects | Creates parent directories, replaces the target atomically, may delete stale temp files only by unlinking its own temp path. |
| Errors | `OSError` (I/O); `ValueError` — `tomlkit` parse failure, creating a missing table inside an inline table (`tomlkit` raises `ValueError: Inline tables cannot contain a table`; dotted keys and inline tables otherwise accept scalar edits/new keys through the normal mapping), or round-trip mismatch (`internal error: preserved write did not round-trip`); `ImportError` — `tomlkit` absent (packaging fault). |
| Context | main thread, blocking, not reentrant on the same path. |
| Timing | O(file size), bounded by disk. |
| Verification | T-0054, T-0055, T-0056. |

`tomlkit` is imported inside this function only. `save_config` and
`save_config_preserving` both write through a new private `_atomic_write(path,
text) -> Path`: `path = Path(path).expanduser()` (as today); if `path` is a
symlink, write to `path.resolve()` so the link is preserved; `resolved.parent
.mkdir(parents=True, exist_ok=True)`; `tempfile.mkstemp(dir=resolved.parent,
prefix=f".{resolved.name}.", suffix=".tmp")`; write UTF-8 + `flush` +
`os.fsync`; copy the existing resolved target's mode (`stat.S_IMODE`) or
`0o600` for a new file; `os.replace(tmp, resolved)`; unlink the temp path on
failure; **return `path` (the expanded path as supplied, not the resolved
target)** so `save_config`'s `config saved: <path>` output is unchanged for
relative, `~` and symlinked paths. `save_config` keeps its signature and
`to_toml()` output; its new-file mode becomes `0o600` and a symlinked target
is written through (no existing test asserts either; add a `~`/relative-path
test).

`Config.from_toml` / `from_dict` / `validate` / `to_toml` / `with_overrides`
and all `VALID_*` constants are unchanged. `load_config` is not used by
`--tui` (it validates); `ConfigEditor.load` calls `from_toml` through the same
`tomllib.load` + `from_dict` path.
