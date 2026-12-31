# MOD-0006 — `tui.py` (config editor: catalog, state core, curses view)

**Purpose:** edit every writable `Config` field from a terminal, validate the
draft with `Config.validate()`, and hand a validated `Config` to
`config.save_config_preserving()`.

**Must not:**

- import `curses` or `tomlkit` at module load (import inside `run_tui` only);
- import `app`, `audio`, `transcriber`, `injector`, `silence`, `hotkey`,
  `media`, `sounddevice`, `numpy`, or any engine/clipboard package;
  download anything; acquire any lock; start a subprocess or open a socket;
- read or write any file other than the target config through
  `ConfigEditor.load` / `ConfigEditor.save` (the writer owns the temp file);
- invent validation rules outside the widget bounds (the draft is saved only
  after `Config.validate()` passes);
- mutate `Config` values directly from the view; every change goes through a
  `ConfigEditor` method.

**Dependencies and direction:** `cli → tui → config → models`, `tui → models`
(`ENGINES`, `models_for`, `default_model_for`, `get_spec`), `tui →
languages`, `tui → stdlib (tomllib, curses lazy, locale, math, enum,
dataclasses, pathlib)`. Acyclic. Internal: imported only by
`cli._tui_config`.

**State owned:** `CATALOG` (immutable module constant); one `ConfigEditor`
per session (per-field draft values, baseline `original`, snapshot bytes,
retained secondary draft, per-section remembered focus); view-transient state
(edit buffer, picker cursor, scroll offsets, popup/dialog mode, status).
No module-level mutable state. Lifetime: one `run_tui` call.

**Canonical section order:** `profile.primary`, `profile.secondary`, `audio`,
`inject`, `transcribe`, `recovery` (matches `Config.to_toml()` and the UI tab
order).

## Catalog

```python
class FieldKind(enum.Enum):
    PICKER = "picker"
    TRI_STATE = "tri_state"     # transcribe.use_gpu: None | True | False
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    TEXT = "text"
    OPT_INT = "opt_int"         # audio.device: int | None
    SECONDARY = "secondary"     # profile.secondary.enabled pseudo-field

@dataclass(frozen=True)
class FieldSpec:
    path: str                   # "transcribe.engine", "profile.primary.model", "profile.secondary.enabled", ...
    section: str                # one of the six section ids above
    key: str                    # TOML key; "enabled" for SECONDARY
    kind: FieldKind
    label: str                  # display label (== key)
    help: str                   # one-line desc-pane description (ui/config-tui.md §4)
    choices: tuple[str, ...] = ()      # static choice list for PICKER; () otherwise
    min_value: float | None = None     # inclusive widget bound (INT/FLOAT/OPT_INT)
    max_value: float | None = None     # inclusive widget bound (INT/FLOAT/OPT_INT)

CATALOG: tuple[FieldSpec, ...]         # display order = ui/config-tui.md §4

class Key(enum.Enum):                  # canonical keys after normalize_key
    UP, DOWN, LEFT, RIGHT, ENTER, ESC, TAB, BTAB, HOME, END, PGUP, PGDN,
    BACKSPACE, DELETE, CTRL_U, CTRL_C, RESIZE, IGNORED, CHAR
```

Contents (37 data fields + `profile.secondary.enabled`), in display order:

| Section | `key` | Kind | Choices / bounds |
|---|---|---|---|
| profile.primary | `key` | PICKER | `VALID_HOTKEYS` |
| profile.primary | `model` | PICKER | dynamic: `field_choices` |
| profile.primary | `language` | PICKER | `VALID_LANGUAGES` |
| profile.primary | `beam_size` | INT | 1..10 |
| profile.primary | `zh_conversion` | PICKER | `VALID_ZH_CONVERSION` |
| profile.primary | `initial_prompt` | TEXT | — |
| profile.secondary | `enabled` | SECONDARY | — |
| profile.secondary | `key`, `model`, `language`, `beam_size`, `zh_conversion`, `initial_prompt` | as primary | as primary |
| audio | `device` | OPT_INT | 0..64 |
| audio | `sample_rate` | INT | 8000..192000 |
| audio | `silence_threshold` | FLOAT | 0..1 |
| audio | `vad_noise_margin` | FLOAT | 1..20 |
| audio | `vad_min_speech_ms` | FLOAT | 0..5000 |
| audio | `dead_mic_consecutive` | INT | 0..100 |
| audio | `auto_stop_seconds` | FLOAT | 0..600 |
| audio | `prev_clip_window_seconds` | FLOAT | 0..3600 |
| audio | `pause_media` | BOOL | — |
| inject | `restore_clipboard_ms` | INT | 0..5000 |
| inject | `trailing_space` | BOOL | — |
| inject | `backend` | PICKER | `VALID_INJECT_BACKENDS` |
| transcribe | `engine` | PICKER | `VALID_ENGINES` |
| transcribe | `use_gpu` | TRI_STATE | — (`auto` / `true` / `false`) |
| transcribe | `gpu_device` | INT | 0..32 |
| transcribe | `n_threads` | INT | 0..256 |
| recovery | `transcribe_retries` | INT | 0..20 |
| recovery | `transcribe_backoff_s` | FLOAT | 0..60 |
| recovery | `mic_failover_scan` | BOOL | — |
| recovery | `mic_open_retries` | INT | 0..20 |
| recovery | `injector_fallback` | BOOL | — |
| recovery | `listener_restart_min_interval_s` | FLOAT | 0..3600 |
| recovery | `transcribe_timeout_s` | FLOAT | 0..3600 |
| recovery | `inject_timeout_s` | FLOAT | 0..3600 |
| recovery | `busy_lock_timeout_s` | FLOAT | 0..3600 |

Every bound is inclusive. Every in-bound value is accepted by
`Config.validate()` (T-0046). Bounds are the only numeric rule the editor
enforces locally; `Config.validate()` remains the save gate.

## PROVIDES — pure helpers

### `field_choices`

    field_choices(spec: FieldSpec, config: Config) -> tuple[str, ...]

| Field | Content |
|---|---|
| Purpose | Resolve the closed option list for a `PICKER` or `TRI_STATE` row. |
| Returns | `model`: `models_for(engine)` when `engine in ENGINES`; `()` when `engine == "apple"` or unknown. `TRI_STATE`: `("auto", "true", "false")`. Other `PICKER`: `spec.choices`. Other kinds: `()`. Never `None`; never calls `models_for` with an unknown engine. |
| Context | pure, reentrant. |

### `field_default`

    field_default(spec: FieldSpec) -> object

| Field | Content |
|---|---|
| Purpose | Value of the field in a default config (facts line, `default:` display). |
| Returns | `profile.primary.*` → attribute of `primary_profile()`; `profile.secondary.*` → attribute of `secondary_profile()`; `profile.secondary.enabled` → `False`; other sections → attribute of the dataclass default (`AudioConfig()`, `InjectConfig()`, `TranscribeConfig()`, `RecoveryConfig()`). |
| Context | pure. |

### `field_notes`

    field_notes(spec: FieldSpec, config: Config) -> tuple[tuple[str, str], ...]

| Field | Content |
|---|---|
| Purpose | Option notes for the picker popup (`ui/config-tui.md` §5.2), aligned to `field_choices(spec, config)` order. |
| Returns | `(option, note)` pairs. Static tables for `engine`, `key`, `language`, `zh_conversion`, `backend`, `use_gpu`. `model`: for each name in `models_for(engine)`, derived from `models.get_spec(engine, name)`: `english_only` → `English-only`; engine `whispercpp` and name ends with `-q5_0`/`-q8_0` → `multilingual, quantised`; `sherpa_onnx` → `multilingual`; else `multilingual`. Empty tuple when choices are empty. |
| Context | pure. |

### `format_value`

    format_value(spec: FieldSpec, value: object, config: Config) -> str

| Field | Content |
|---|---|
| Purpose | Display string for a stored value (`ui/config-tui.md` §5.1), raw (the view sanitizes before drawing). |
| Returns | `model` rows while `config.transcribe.engine == "apple"` → `ignored (apple)`. BOOL/SECONDARY: `[x]` for `True`, `[ ]` for `False`. TRI_STATE: `auto` / `true` / `false`. OPT_INT: `(system default)` for `None`, else decimal digits. FLOAT: `repr(float)` with a trailing `.0` removed (`80.0`→`80`, `0.005`→`0.005`). TEXT: `(empty)` for `""`, else the text as-is. PICKER: the string. Any other Python value: `str(value)`. Never raises. |
| Context | pure, reentrant. |

### `sanitize_display`

    sanitize_display(text: str) -> str

| Field | Content |
|---|---|
| Purpose | The single view sanitizer (REQ-CFG-033): every dynamic string drawn on screen passes through it. |
| Returns | `\n` → `\n` (two chars `\` `n`), `\r` → `\r`, `\t` → `\t`; every other character outside 0x20–0x7E → `?`; printable ASCII kept. Idempotent. |
| Context | pure. |

### `parse_input`

    parse_input(spec: FieldSpec, text: str) -> int | float | str | None

| Field | Content |
|---|---|
| Purpose | Parse and bound-check an editor buffer on commit. |
| Returns | `INT`: `int` from decimal digits within bound (no sign; all bounds ≥ 0). `FLOAT`: finite `float` (`float(text)`, rejects `nan`/`inf`) within bound. `OPT_INT`: `None` for empty/whitespace-only text, else `int` in 0..64. `TEXT`: `text` unchanged (may be empty; view only feeds printable ASCII). |
| Errors | `ValueError` with the exact refusal text: int `enter a whole number from <min> to <max>`; float `enter a number from <min> to <max>`; opt_int `enter a device index from 0 to 64, or leave empty for the system default`. Bounds rendered with trailing `.0` removed. Wrong kind → `ValueError`. |
| Postconditions | Result is in the widget bound or `ValueError` raised; no state change. |
| Context | pure. |

### `get_field` / `replace_field`

    get_field(config: Config, path: str) -> object
    replace_field(config: Config, path: str, value: object) -> Config

| Field | Content |
|---|---|
| Purpose | Read or write one catalog leaf on an immutable `Config`. |
| Returns | `get_field`: the leaf value; `profile.secondary.enabled` → `config.secondary is not None`. `replace_field`: new `Config` with that leaf set; `profile.secondary.enabled = True` sets `secondary_profile()` when `secondary is None`, `False` sets `secondary = None`. No engine rule, no type/domain check, no validation. |
| Errors | `ValueError` for a path not in `CATALOG`. |
| Context | pure. |

### `map_validation_error`

    map_validation_error(message: str) -> str | None

| Field | Content |
|---|---|
| Purpose | Map a `Config.validate()` message to the field to select (`architecture/config-tui.md`). |
| Returns | Catalog path, or `None`. Rules in order: (1) longest data path `p` with `message.startswith(p + " ")` → `p`; (2) `profile.primary: ` prefix → `profile.primary.language`, same for `secondary`; (3) `primary and secondary profiles share the same key` prefix → `profile.secondary.key`; (4) else `None`. Always a catalog path when not `None`. |
| Context | pure. |

### `describe_engine_change`

    describe_engine_change(before: Config, after: Config) -> str

| Field | Content |
|---|---|
| Purpose | Exact status info after the engine picker changes `transcribe.engine` (`ui/config-tui.md` §5.7). |
| Returns | `engine set to <engine>`; plus `; reset <list> to <model>` where `<list>` is `primary.model`, `secondary.model`, or `primary.model, secondary.model` for each profile whose model differs between `before` and `after`. Profiles not reset are not named. |
| Context | pure. Used by the view after `set_value("transcribe.engine", …)`. |

## PROVIDES — `ConfigEditor`

### `ConfigEditor.load`

    ConfigEditor.load(path: Path) -> ConfigEditor          # classmethod

| Field | Content |
|---|---|
| Purpose | Read raw bytes, parse, type-check and build an editable draft without calling `validate()`. |
| Parameters | `path`: target; may be missing (no example was bundled). |
| Steps | 1. `raw = path.read_bytes()` if the file exists, else `b""`; other `OSError` → `ConfigFileError`. 2. `text = raw.decode("utf-8")`; `UnicodeDecodeError` → `ConfigFileError`. 3. Leading `\ufeff` → `ConfigFileError("UTF-8 BOM is not supported")`. 4. `tomllib.loads(text)` (or `{}` when `text` is blank); `TOMLDecodeError` → `ConfigFileError`. 5. `Config.from_dict(data)`; `TypeError`/`AttributeError`/`ValueError` → `ConfigFileError`. 6. Typed-load check over `CATALOG` data rows (table in architecture doc): wrong Python type or non-finite FLOAT → `ConfigFileError(f"{path}: expected {kind}, got {type} ({repr})")`. 7. Normalise float fields to `float` in the draft; build `original` from the same normalised values. |
| Returns | Editor with `original_bytes = raw`, `original_text = text`, `original` (floats as `float`), `config == original`, `dirty is False`, `file_present = bool(raw)`, `active_section = "profile.primary"`, `active_path = CATALOG[0].path`, retained secondary draft = `config.secondary`. |
| Errors | `ConfigFileError(msg)`; `validate()` is never called. |
| Postconditions | File bytes unchanged. |
| Context | main thread, blocking read. |

### Properties

| Property | Type | Meaning |
|---|---|---|
| `path` | `Path` | target file (expanded, as given) |
| `original_bytes` | `bytes` | raw snapshot at load / last successful save (`b""` when absent) |
| `original_text` | `str` | decoded snapshot passed to the writer |
| `original` | `Config` | baseline for `dirty` and the writer diff |
| `config` | `Config` | current draft (`secondary` `None` while disabled; `use_gpu` `None|bool`; `device` `int|None`; floats `float`) |
| `dirty` | `bool` | `config != original` |
| `active_section` | `str` | section whose tab is shown |
| `active_path` | `str` | focused catalog path; its section is `active_section` and it is an enabled row |

### Sections and focus

    spec(path: str) -> FieldSpec
    is_enabled(path: str) -> bool
    focus(path: str) -> None
    focus_section(section: str) -> None
    move_focus(delta: int) -> None

| Method | Behaviour |
|---|---|
| `spec` | Catalog lookup; unknown → `ValueError`. |
| `is_enabled` | `False` iff `spec(path).section == "profile.secondary"`, `spec(path).kind != SECONDARY`, and `config.secondary is None`; else `True`. The `enabled` row is always enabled. |
| `focus` | Sets `active_path` and `active_section = spec(path).section`, records the path as that section's remembered focus. Unknown path → `ValueError`. A disabled path focuses `profile.secondary.enabled` instead (same section). |
| `focus_section` | Switches to `section` (`ValueError` if unknown) and focuses that section's remembered path, or its first enabled row on first visit (`profile.secondary.enabled` for Secondary). |
| `move_focus` | Moves `delta` rows **within `active_section`'s row list** in display order, skipping disabled rows, stopping at the first/last enabled row (no wrap). Unknown `delta` sign: 0 is a no-op. |

### `next_value`

    next_value(path: str, delta: int) -> object

| Field | Content |
|---|---|
| Purpose | Compute the cycled value for `Left`/`Right` on `PICKER`, `TRI_STATE`, `BOOL`. |
| Returns | `PICKER`/`TRI_STATE`: next/previous entry of `field_choices(spec, config)` with wrap-around (TRI_STATE mapped `auto→None`, `true→True`, `false→False`); a current value not in the list selects the first (`delta > 0`) or last (`delta < 0`) entry. `BOOL`: `True`/`False` by sign of `delta` (Left=false, Right=true; `SECONDARY` uses the same bool rule). |
| Errors | `ValueError` when choices are empty (`model` under `apple`/unknown engine) or the kind is `INT`/`FLOAT`/`OPT_INT`/`TEXT`. No state change. The view calls `next_value` only when `field_choices(...)` is non-empty for picker kinds. |
| Context | pure with respect to editor state. |

### `set_value`

    set_value(path: str, value: object) -> None

| Field | Content |
|---|---|
| Purpose | Commit one draft value, applying the domain check and the engine rule. |
| Parameters | `path`; `value` typed per kind: BOOL/SECONDARY `bool`; INT `int` (not `bool`) in bound; FLOAT `int|float` finite in bound (stored `float`); TEXT `str`; OPT_INT `None` or `int` in bound; PICKER `str` in `field_choices(spec, config)`; TRI_STATE `None` or `bool` (exact type). |
| Errors | `ValueError` for unknown path, wrong type, out-of-bound value, picker value not in the list, or `model` while `field_choices` is empty; state unchanged. |
| Side effects | Writes the leaf into the draft. When `path == "transcribe.engine"` and the new engine is in `ENGINES` and is not `apple`: every enabled profile whose `model` is not in `models_for(new_engine)` gets `default_model_for(new_engine)`. Unknown engine names never reach this rule (picker refuses them); a loaded unknown engine is remapped away from once a valid engine is chosen. When `path == "profile.secondary.enabled"`: `True` restores the retained secondary draft if any else `secondary_profile()`, then applies the engine rule to its `model` when the current engine is in `ENGINES` and not `apple`; `False` stores the current `secondary` as retained draft, sets `secondary = None`, and if `active_path` was one of the six secondary data rows moves focus to `profile.secondary.enabled`. |
| Postconditions | `dirty == (config != original)`. `active_path` is an enabled row in `active_section`. |
| Context | main thread. |

### `validate_current` / `build_config` / `initialize_view`

    validate_current() -> str | None
    build_config() -> Config
    initialize_view() -> str | None

| Method | Behaviour |
|---|---|
| `validate_current` | Runs `config.validate()`; returns the error text, or `None`. Catches `(ValueError, TypeError)` and returns the message; never raises. Display only. |
| `build_config` | Runs `config.validate()`; returns `config` on success, raises `ValueError(msg)` on `ValueError` or `TypeError`. |
| `initialize_view` | Called once by `_run_view` after load: `msg = validate_current()`; if `msg`, `mapped = map_validation_error(msg)`, `if mapped: focus(mapped)` (switches section); returns `msg` (the view shows `! invalid config - fix the highlighted field, then save` when not `None`). |

### `save`

    save() -> SaveOutcome

| Field | Content |
|---|---|
| Purpose | Validate the draft, then write it with `config.save_config_preserving`. |
| Steps | 1. `build_config()`; `ValueError` → `SaveOutcome(INVALID, msg, map_validation_error(msg), None)`. 2. `not dirty` and `path.exists()` → `SaveOutcome(CLEAN, "no changes", None, None)` (no disk access). 3. Read `path.read_bytes()` (missing → `b""`; other `OSError`/decode → `SaveOutcome(FAILED, "config file changed on disk; reopen with --tui to reload", None, None)`). Bytes != `original_bytes` → same conflict outcome. 4. `config.save_config_preserving(cfg, self.path, self.original_text)`; `OSError`/`ValueError` → `SaveOutcome(FAILED, str(exc), None, None)`; draft and snapshot unchanged. 5. On success: `raw = path.read_bytes()`; `original = cfg`; `original_bytes = raw`; `original_text = raw.decode("utf-8")`; if `cfg.secondary is None`, clear the retained secondary draft; `SaveOutcome(SAVED, f"saved {written}", None, written)`. |
| Returns | `SaveOutcome(kind: SaveKind, message: str, field_path: str | None, written: Path | None)`, `SaveKind ∈ {SAVED, CLEAN, INVALID, FAILED}`. `field_path` only for `INVALID`. `written` only for `SAVED`. |
| Invariant | Only step 4 writes; `SAVED` implies `config.validate()` passed and `dirty is False` afterwards. A missing file with a clean draft reaches step 4 (step 2 skipped) and is created. |
| Context | main thread; blocking file I/O. |

## PROVIDES — view helpers and `run_tui`

### `normalize_key`

    normalize_key(raw: str | int) -> tuple[Key, str]

| Field | Content |
|---|---|
| Purpose | The single translation of `stdscr.get_wch()` results (and fake-driver inputs) into canonical keys. |
| Mapping | `str` of length 1: printable 0x20–0x7E → `(CHAR, ch)`; `"\x03"` → `(CTRL_C, "")`; `"\n"` or `"\r"` → `(ENTER, "")`; `"\x1b"` → `(ESC, "")`; `"\t"` → `(TAB, "")`; `"\x7f"` or `"\x08"` → `(BACKSPACE, "")`; `"\x15"` → `(CTRL_U, "")`; anything else → `(IGNORED, "")`. `int`: `KEY_UP/DOWN/LEFT/RIGHT/ENTER/HOME/END/PPAGE/NPAGE/BACKSPACE/DC/BTAB/RESIZE` → matching `Key`; every other code (including F-keys and unknown `KEY_*`) → `(IGNORED, "")`. |
| Context | pure. |

### `_run_view` (private)

- Sets `curses.set_escdelay(25)` when available, `curses.raw()`, `curses.noecho()`,
  `stdscr.keypad(True)`, `curses.curs_set(0)` at entry; in `finally`:
  `curses.noraw()`, `curses.echo()`, `stdscr.keypad(False)`, `curses.curs_set(1)`.
  (`curses.wrapper` still owns `endwin`.)
- Reads keys with `stdscr.get_wch()`, passes each through `normalize_key`, and
  dispatches per the key table in `ui/config-tui.md` §9; `RESIZE` recomputes
  layout from `stdscr.getmaxyx()` and redraws.
- Calls only `ConfigEditor` methods, the pure helpers above, and
  `sanitize_display` on every dynamic string before drawing.
- Returns 0 on clean quit/confirmed discard, 130 after `CTRL_C`.

### `run_tui`

    run_tui(target: Path | None, seed_example: Callable[[Path], None]) -> int

| Field | Content |
|---|---|
| Purpose | Own the startup guards, seeding, load, curses session and exit code. |
| Steps | 1. `import curses` and `import tomlkit`; `ImportError` → stderr message naming the missing module + `-C/--edit-config`, return 1 (no path access). 2. `TERM` unset or `"dumb"` → stderr message naming `terminal` and `-C`, return 1 (no path access). 3. `path = (target or default_config_path()).expanduser()`; `path.parent.mkdir(parents=True, exist_ok=True)`; if not `path.exists()` call `seed_example(path)` (its `OSError` and any `mkdir` `OSError` → stderr `config error: cannot create <path>: <reason>` + `-C` hint, return 1). 4. `ConfigEditor.load(path)`; `ConfigFileError` → stderr `config error: <msg>` + `use -C/--edit-config to edit the file in $EDITOR`, return 1. 5. `locale.setlocale(locale.LC_ALL, "")`. 6. `curses.wrapper(_run_view, editor)`: `curses.error` → stderr `error: cannot initialise terminal: <detail>; use -C/--edit-config to edit the file in $EDITOR`, best-effort `curses.endwin()` guarded by `try/except`, return 1; `KeyboardInterrupt` → return 130; other `Exception` → wrapper restored, stderr `error: <exc>`, return 1; normal → return the code from `_run_view` (0 or 130). |
| Preconditions | stdin and stdout are TTYs (checked in `cli._tui_config`). `seed_example` copies only when the target is missing and never overwrites. |
| Returns | `0`, `1`, or `130`. |
| Postconditions | Curses ended on every return path. Only `path` and the writer's temp file in `path.parent` may have changed. |

## REQUIRES

- `config`: `Config`, `Config.from_dict`, `Config.validate`,
  `primary_profile`, `secondary_profile`, `AudioConfig`, `InjectConfig`,
  `TranscribeConfig`, `RecoveryConfig`, `default_config_path`,
  `save_config_preserving`, `VALID_HOTKEYS`, `VALID_ZH_CONVERSION`,
  `VALID_INJECT_BACKENDS`, `VALID_ENGINES`.
- `languages`: `VALID_LANGUAGES`.
- `models`: `ENGINES`, `models_for`, `default_model_for`, `get_spec`.
- stdlib: `tomllib`, `dataclasses`, `enum`, `pathlib`, `locale`, `math`,
  `curses` (lazy), `tomlkit` (lazy, availability check only).

## OWNS

Field catalog and bounds; `ConfigEditor` state (including section focus);
key normalization; view state. Does not own section names/TOML
serialization/value syntax (MOD-0003) or the file-write mechanics.

## INVARIANTS

- Every leaf field of `Profile` (primary; secondary when enabled),
  `AudioConfig`, `InjectConfig`, `TranscribeConfig`, `RecoveryConfig`
  appears exactly once in `CATALOG` with the kind in the table; the only
  non-dataclass entry is `profile.secondary.enabled` (T-0046).
- `CATALOG` order equals the display order in `ui/config-tui.md` §4.
- After `set_value("transcribe.engine", e)` with `e in ENGINES` and
  `e != "apple"`, every enabled profile's model is in `models_for(e)`.
- `spec(active_path).section == active_section`; `active_path` names an
  enabled row.
- `dirty == (config != original)`; `dirty is False` after `SAVED`.
- `map_validation_error(p)` returns a path in `CATALOG` or `None`.
- `field_choices` never calls `models_for` with an unknown engine.
- `format_value`/`sanitize_display` never raise.
- Every string passed to a curses draw call has been through
  `sanitize_display`; no curses call outside `run_tui`/`_run_view`.

## ERRORS

| Error | Raised by | Meaning / handling |
|---|---|---|
| `ConfigFileError` | `ConfigEditor.load` | unreadable, non-UTF-8, BOM, invalid TOML, not constructible, or typed-load violation → stderr, exit 1 |
| `ValueError` | `spec`, `focus`, `focus_section`, `set_value`, `next_value`, `parse_input`, `build_config`, `get_field`, `replace_field` | programmer error (unknown path, wrong type/domain) or validation failure (`build_config`); the view shows `parse_input` refusals in the desc pane and stays in edit mode |
| `ImportError` | `run_tui` | `curses` or `tomlkit` missing → stderr, exit 1 |
| `curses.error` | `_run_view`/`curses.wrapper` | terminal init/draw failure → stderr, best-effort `endwin`, exit 1 |
| `SaveOutcome.kind != SAVED` | `ConfigEditor.save` | expected, displayable; editor stays open |

## CONCURRENCY

Single-threaded, main thread only. No locks, no threads, no signal handlers
installed. Raw mode makes `Ctrl-C` a key (`\x03`) handled by the view as
exit 130. An external `SIGINT` (`KeyboardInterrupt`) and any other exception
unwind through `curses.wrapper`, which ends curses; `run_tui` maps
`KeyboardInterrupt` to 130 and other exceptions to 1. `SIGTERM` is not
handled (terminal may need `reset`).

## RESOURCES

No GPU, audio, numpy, or engine imports. Memory O(config + terminal screen).
One temp file in the target directory during save (owned by
`config._atomic_write`). Curses screen state only.

## VERIFICATION

| Clause | Proof | Test |
|---|---|---|
| Catalog completeness, kinds, order, bounds within `validate()` | unit, dataclass reflection + `Config.validate` boundary calls | T-0046 |
| Picker lists, notes, apple model non-editable, no out-of-list value, unknown engine empty choices | unit | T-0047 |
| `field_default`, `format_value` (incl. apple/float), `describe_engine_change` forms | unit | T-0045, T-0051 |
| Bool toggles, `use_gpu` tri-state mapping + on-disk spelling, invalid loaded tri-state rejected at load | unit + writer test | T-0048, T-0043 |
| `parse_input` syntax/bounds/finite, refusal texts, unchanged on error | unit | T-0049 |
| `audio.device` empty → `None`, 0..64, no `sounddevice` import | unit + import hook | T-0049 |
| `initial_prompt` empty accepted, unlimited length, escape display, ASCII buffer commit | unit | T-0049 |
| Typed load rejects wrong scalar types / non-finite floats / BOM before curses | unit | T-0043 |
| Sections: `focus_section`, per-section memory, `move_focus` within section, skips disabled, `enabled` focusable when off | unit | T-0050, T-0052 |
| Engine rule matrix, unknown engine guard, status forms | unit | T-0051 |
| Secondary enable defaults/remap, disable retains draft, re-enable, clear after save, focus moves off secondary | unit | T-0052 |
| `save()` validation gate, mapped field, file untouched; `initialize_view` selection | unit | T-0044, T-0053 |
| `map_validation_error` against generated `validate()` messages | unit | T-0053 |
| Writer preservation, table creation/removal, CRLF, round-trip | unit on tmp files | T-0054, T-0055 |
| Atomic write, mode, symlink, conflict (raw bytes), temp cleanup, `save_config` unchanged | unit (patched `os.replace`) | T-0056 |
| `save()` outcomes CLEAN/absent-file/Failed/SAVED, dirty lifecycle | unit | T-0042, T-0057 |
| `normalize_key` table; quit paths, dialog keys, `Ctrl-C` 130, terminal restored, exit codes | unit + view driver | T-0058 |
| stdout/stderr text, TTY/module/TERM guards, seeding order | CLI unit | T-0039..T-0042 |
| Non-interference (no lock, no heavy imports, no sockets, no extra files) | unit audit from `cli.main` | T-0045 |
| Real terminal raw mode, `get_wch` keys, resize, colour/no-colour, `Ctrl-C` | manual smoke against `ui/parts/config-tui.html` | T-0050, T-0058 (unverified until run) |
