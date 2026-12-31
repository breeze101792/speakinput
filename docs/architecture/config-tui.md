# Architecture — Config TUI (`--tui`)

Scope: the feature in
[../requirements/features/config-tui.md](../requirements/features/config-tui.md).
The rest of the system (dictation pipeline, engines, recovery, injection) is
unchanged and documented in `../architecture.md`, `overview.md`, and the
existing module docs.

## Context

```
speakinput --tui [-c PATH]
  │
cli.main ──► _tui_config(target)            TTY check → run_tui()
  │
  ▼
tui.run_tui(target, seed_example)           module guards → TERM check → resolve/seed → load → curses
  │
  ├─ ConfigEditor (headless: CATALOG, typed load, field state, validation, save)
  │       │
  │       ├─ config.Config / Config.validate() / Config.from_dict
  │       ├─ models.models_for / default_model_for / ENGINES / get_spec
  │       ├─ languages.VALID_LANGUAGES
  │       └─ config.save_config_preserving ──► tomlkit (lazy) ──► _atomic_write
  │
  └─ _run_view (curses view: raw mode, key normalizer, draw loop; calls ConfigEditor + pure helpers only)
```

Dependencies (acyclic):

```
cli ──► tui ──► config ──► models
 │              └────────► languages
 ├──► config
 └──► app / audio / silence   (lazy: imported inside the functions that use them)
```

- `tui.py` imports `curses` and `tomlkit` only inside functions, never at
  module load: `import speakinput.tui` must work headless (tests, platforms
  without curses).
- `tui.py` imports `speakinput.config`, `speakinput.models`,
  `speakinput.languages`; it never imports `app`, `audio`, `transcriber`,
  `injector`, `silence`, `hotkey`, `media`, `numpy`, or any engine/audio/
  clipboard package.
- `config.py` imports `tomlkit` only inside `save_config_preserving`.
- `cli.py` imports `speakinput.tui` only inside `_tui_config` (after the
  TTY check), so normal startup and `-C` are unaffected.

### `cli.py` lazy imports (required for REQ-CFG-008)

Today `cli.py` top-level imports pull the whole application stack:
`speakinput.app` (line 13) → `audio`, `injector`, `hotkey` (→ `pynput`),
`media`, `transcriber`, `silence`, `numpy`; `speakinput.audio` (line 14) →
`sounddevice`, `numpy`; `speakinput.silence` (line 36). Any `--tui` process
would pay those imports before `main()` sees the flag. Change (MOD-0005
delta):

| Name used in `cli.py` | New form |
|---|---|
| `App(...)` (line 578) | module-level shim function `def App(*args, **kwargs)` that imports `speakinput.app.App` on call and returns the instance; the existing test patch point `cli.App` stays |
| `list_input_devices()` (line 276) | module-level shim function `def list_input_devices()` that imports `speakinput.audio.list_input_devices` on call; the existing test patch point `cli.list_input_devices` stays |
| `trim_trailing_silence`, `analyse_speech` (lines 456, 474 in `_diagnose`) | imported inside `_diagnose` only |
| `acquire_instance_lock` | unchanged top-level import (`singleinstance` imports only `os`, `sys`, `pathlib`, `platformdirs`) |

The shims preserve call signatures and patchability (`tests/test_cli.py:327,
341, 356, 423, 455, 471, 483, 625` patch `cli.list_input_devices` / `cli.App`).
No other `cli.py` behaviour changes.

## Modularization decision

**One new module, `src/speakinput/tui.py` (MOD-0006), plus a writer in
`config.py` (MOD-0003) and the `cli.py` lazy-import shims.**

| Unit | Why it is / is not a module | Change |
|---|---|---|
| `tui.py` (MOD-0006) | New user interface with a real trigger: all edit semantics (catalog, bounds, typed load, engine coupling, secondary toggle, validation mapping, save outcomes) must be testable without a terminal, and the curses layer must stay thin | new file: catalog, pure helpers, `ConfigEditor`, key normalizer, `run_tui` |
| `config.py` (MOD-0003) | Already owns `Config` ↔ TOML mapping (section list, `from_dict`, `to_toml`, `use_gpu`/`device` special cases). A separate writer module would duplicate that mapping | + `save_config_preserving`, private `_atomic_write` shared by `save_config` |
| `cli.py` (MOD-0005) | One-shot action + target resolution, same as `-C` | + `--tui` flag, `_tui_config`, lazy-import shims |
| `models.py`, `transcriber.py`, `app.py` | Unchanged | none |

Not created:

- `toml_edit.py` — the writer is ~80 lines on top of `tomlkit`; the section
  list and value syntax already live in `config.py` (ADR-0006).
- `tui_view.py` / `tui_fields.py` — one file; the view and the headless core
  are separated by an internal interface (the view calls only
  `ConfigEditor` methods and the pure helpers), not by a module boundary.
  Split only if the file grows a second caller.
- `curses` wrapper/abstraction — no second terminal library exists.

## Startup order (fixed, REQ-CFG-003..007)

```
cli.main
  _build_parser().parse_args()
  logging.basicConfig(...)
  if args.list_devices: return _list_devices()      # unchanged precedence
  if args.list_models:  return _list_models()       # unchanged precedence
  if args.edit_config:  return _edit_config(...)    # -C wins over --tui
  if args.tui:          return _tui_config(args.config)
  acquire_instance_lock() ...                       # not reached by --tui

_tui_config(target):
  1. sys.stdin.isatty() and sys.stdout.isatty()     # else message, return 1
  2. from speakinput.tui import run_tui
  3. return run_tui(target, _seed_example)

run_tui(target, seed_example):
  1. import curses; import tomlkit                  # ImportError → message, return 1
  2. TERM unset or "dumb"                           # stderr error + -C, return 1 (no path access)
  3. path = (target or default_config_path()).expanduser()
     path.parent.mkdir(parents=True, exist_ok=True)
     if not path.exists(): seed_example(path)       # OSError → config error, return 1
  4. editor = ConfigEditor.load(path)               # missing after seed → defaults, snapshot b""
                                                    # ConfigFileError → config error + -C, return 1
  5. locale.setlocale(LC_ALL, "")
     try: code = curses.wrapper(_run_view, editor)  # _run_view enters raw mode itself
     except curses.error as exc: stderr "error: cannot initialise terminal: …; use -C …",
          endwin best-effort, return 1
     except KeyboardInterrupt: return 130
     except Exception as exc: stderr "error: <exc>", return 1   # wrapper restored terminal
     return code                                    # 0 clean quit/discard, 130 Ctrl-C key
```

Invariants of the order: no path is read, created or seeded before the TTY
check, the `curses`/`tomlkit` import checks and the `TERM` check; no lock is
taken; no config override or `Config.validate()` runs before the parser
loads. A validate-failing but typed-load-valid file still opens. Terminal
initialisation happens after the path/parse steps; the only terminal
condition checked before touching the file is the pure `TERM` environment
check, so `TERM=dumb` never creates or seeds a file.

The seeding callback stays `cli._seed_example` (existing tests patch
`cli._example_config_path`); `run_tui` receives it as a parameter so
`tui.py` does not import `cli`.

## Load → edit → validate → write

```
ConfigEditor.load(path):
  if path missing: raw = b""                          # defaults; file created on first save
  else: raw = path.read_bytes()                       # OSError → ConfigFileError
  text = raw.decode("utf-8")                          # UnicodeDecodeError / BOM → ConfigFileError
  if text.startswith("\ufeff"): ConfigFileError("UTF-8 BOM is not supported")
  data = tomllib.loads(text)                          # TOMLDecodeError → ConfigFileError
  config = Config.from_dict(data)                     # TypeError/AttributeError/ValueError → ConfigFileError
  typed_load_check(config)                            # per catalog kind + finite floats → ConfigFileError
  original = normalize(config)                        # float fields coerced to float; baseline for dirty
  original_bytes = raw                                # snapshot for conflict check
  file_existed = bool(raw)                            # (missing file and empty file are both "create on save")
  (no validate())

edit: view → normalizer → editor.focus_section / move_focus / next_value / set_value / focus
      draft Config rebuilt from per-field state; dirty = draft != original

initialize_view(editor):
  msg = editor.validate_current()
  if msg: mapped = map_validation_error(msg); if mapped: editor.focus(mapped)  # may switch tab
  return msg

save():
  1. build_config() → ValueError → SaveOutcome(INVALID, msg, map_validation_error(msg))
  2. not dirty and path exists → SaveOutcome(CLEAN, "no changes", None)
  3. disk = path.read_bytes() or b"" (OSError other than missing → FAILED)
     disk != original_bytes → SaveOutcome(FAILED, "config file changed on disk; reopen with --tui to reload", None)
  4. config.save_config_preserving(draft, path, original_text)
       OSError/ValueError → SaveOutcome(FAILED, str(exc), None)
  5. original = draft; original_bytes = path.read_bytes(); original_text = decoded written text
     → SaveOutcome(SAVED, "saved <path>", None)
```

Steps 2–3 detail: if the draft is not dirty and the file does not exist
(no example was bundled), step 2 is skipped and step 3 compares `b""` with
`b""` (equal), so step 4 writes the defaults document — the "first clean
save creates the file" case. If the file appeared on disk meanwhile, its
bytes differ from `b""` and the save is refused as a conflict.

`ConfigEditor` keeps per-field draft values (the widgets' stored values),
so a loaded invalid value (e.g. `zh_conversion = "weird"`, an engine name
not in `VALID_ENGINES`, an out-of-bound number) can be shown verbatim and
fixed; the draft `Config` is derived from them. `use_gpu` is `None | True |
False`; `audio.device` is `int | None`; float fields are `float`.

### Typed load check (REQ-CFG-007)

`Config.from_dict` does not type-check: `beam_size = "x"` constructs and
then makes `Config.validate()` raise `TypeError` (`config.py:472-475,
490-491`), and `model = []` makes `get_spec` raise `TypeError`
(`models.py:196`). `load` therefore walks `CATALOG` data rows and checks
`get_field(config, path)`:

| Kind | Accepted value |
|---|---|
| PICKER, TEXT | `str` |
| BOOL | `bool` |
| INT | `int` and not `bool` |
| FLOAT | `int` or `float` (not `bool`), finite (`math.isfinite`) |
| OPT_INT | `None` or `int` (not `bool`) |
| TRI_STATE | `None` or `bool` |

Failure → `ConfigFileError(f"{path}: expected <kind>, got <type> (<repr>)")`
(cli prints `config error: <msg>` + `-C` hint, exit 1). Domain (choice-list)
membership and range bounds are **not** checked at load: those are shown as
invalid rows and mapped on save. Unknown keys inside the typed tables raise
in `from_dict`; unknown keys inside `[profile.*]` and unknown top-level
tables are ignored by `from_dict` and preserved by the writer.

`validate_current()` and `build_config()` catch `(ValueError, TypeError)`
defensively (returning/raising the message text); after typed load a
`TypeError` is unreachable for reachable states.

### Validation-error → field mapping (REQ-CFG-022)

`map_validation_error(message) -> str | None`, checked in order:

1. Longest catalog data path `p` with `message.startswith(p + " ")` →
   `p`. Covers every `Config.validate()` message that starts with the field
   path: `transcribe.engine must be one of…`,
   `profile.<label>.model must be one of…`,
   `profile.<label>.language must be one of…`,
   `profile.<label>.key must be one of…`,
   `profile.<label>.beam_size must be in [1, 10]…`,
   `profile.<label>.zh_conversion must be one of…`,
   `audio.<field> must …`, `inject.backend must be one of…`,
   `transcribe.use_gpu must …`, `transcribe.gpu_device must …`,
   `transcribe.n_threads must …`, `recovery.<field> must …`.
2. `message.startswith("profile.primary: ")` → `"profile.primary.language"`;
   same for `secondary` (English-only model message; the constraint is
   language vs model, the editable fix is the language picker).
3. `message.startswith("primary and secondary profiles share the same key")`
   → `"profile.secondary.key"`.
4. Anything else → `None` (status/desc pane only; selection unchanged).

The test drives real `Config` instances through `Config.validate()` and
asserts the map, so a reworded message fails the test instead of silently
losing focus. Selecting a mapped field switches the active section
(`ConfigEditor.focus` owns `active_section`).

## Writer (config.save_config_preserving)

Detailed contract in [modules/config.md](modules/config.md). Shape:

1. `doc = tomlkit.parse(original_text)` (or `tomlkit.document()` when blank);
   `orig = Config.from_dict(tomllib.loads(original_text))` (or `Config()`).
2. For each section in canonical order (`profile.primary`,
   `profile.secondary`, `audio`, `inject`, `transcribe`, `recovery`):
   - target absent (secondary disabled) and table present → delete the
     table (`del doc["profile"]["secondary"]`);
   - table absent and section present in target → create the table with
     all its fields in catalog order (`device` omitted when `None`;
     `use_gpu = "auto"` when `None`); `profile.primary` and
     `profile.secondary` are set on the `profile` container (they render
     together in the profile region; a missing `[profile.secondary]`
     renders at the end of that region before the next table header, a
     missing `[profile.primary]` next to an existing `[profile.secondary]`
     renders after it, and with no `[profile.*]` table present the new
     profile container is appended at the end of the file), the others are
     set on the document root and render at the end of the file in canonical
     order;
   - table present → for each field, compare the target value with the
     loaded value from `orig` (floats normalised to `float` so `80 == 80.0`
     is equal): equal → untouched (absent stays absent); different → assign
     `table[key] = value` with the Python value (`bool`/`int`/`float`/`str`).
     tomlkit replaces the value in place and keeps the key's position,
     indentation and inline comment on the pinned version (verified on
     0.15.3; there is no `Trivia` setter). A changed key absent from an
     existing table is appended with the same assignment at the end of that
     table's container (after any trailing comments, before the next table
     header). `audio.device = None` → `del table["device"]`.
3. `out = tomlkit.dumps(doc)`; strip trailing newlines, append one (`\n`,
   or `\r\n` when the original was CRLF throughout).
4. Round-trip self-check: `Config.from_dict(tomllib.loads(out)) == config`;
   mismatch → `ValueError("internal error: preserved write did not round-trip")`,
   nothing written.
5. `_atomic_write(path, out)`: `expanduser`; resolve a symlink target;
   `mkstemp` in the target directory; write UTF-8 bytes; fsync; copy the
   existing file's mode (new file `0o600`); `os.replace`; remove the temp
   file on failure; return the expanded `path` as supplied (not the resolved
   target), so existing `config saved: <path>` output is unchanged.

Dotted keys (`profile.primary.key = "alt_r"`) and inline tables
(`profile = { primary = { key = "alt_r" } }`) parse as mutable tomlkit
tables and accept scalar edits/new keys through the same mapping
assignment. Creating a missing *table* inside an inline table raises
`ValueError` from tomlkit; the writer lets it propagate as a save failure
(status `! save failed: …`, file untouched, `-C` fallback).

## Risks

| ID | Risk | Mitigation |
|---|---|---|
| RISK-CFG-01 | `tomlkit` version changes comment/trivia behaviour and a save silently strips comments | pin `tomlkit>=0.13,<1`; round-trip self-check before write; T-0054/T-0055/T-0056 run against the pinned range in CI |
| RISK-CFG-02 | External edit between the snapshot check and `os.replace` is lost (TOCTOU) | accepted; config files are not locked; window is one write, not an edit session. The raw-byte check catches edits made while the editor was open |
| RISK-CFG-03 | `curses` absent on Windows, or `TERM=dumb` in a container | `curses`/`tomlkit` import check and `TERM` check run before any filesystem change; clear message + `-C` fallback (REQ-CFG-005) |
| RISK-CFG-04 | Non-UTF-8 locale or non-ASCII config data | `locale.setlocale(LC_ALL, "")` before curses; one view sanitizer maps every char outside 0x20–0x7E to `?` (with `\n`/`\r`/`\t` shown escaped in prompt values); stored values are untouched unless edited; REQ-CFG-033 |
| RISK-CFG-05 | Widget bounds drift from `Config.validate()` | T-0046 asserts every bound value is accepted by `validate()` and every out-of-bound value is refused by the editor; bounds live only in the `tui.py` catalog and `ui/config-tui.md` §4 |
| RISK-CFG-06 | Frozen build misses `curses` hidden import or `tomlkit` data | `curses` is a stdlib C extension; add `curses`, `_curses`, `tomlkit` to `hiddenimports` in `speakinput.spec`; tomlkit is pure Python. Note in `operations/build.md` |
| RISK-CFG-07 | Temp file left in the config directory after a crash | temp is a dotfile in the target directory from `mkstemp`; removed in `finally` on every handled failure; `os.replace` means a crash leaves either the old or the new file |
| RISK-CFG-08 | Save failure is silent or fatal | failures are non-fatal status messages (`! save failed: …`), draft stays dirty, file untouched, exit code unaffected (REQ-CFG-025) |
| RISK-CFG-09 | A loaded value outside widget bounds is marked `!` but `validate()` accepts it, so saving succeeds unchanged | documented in A1; the marker disappears only when the user edits the field; save authority stays `Config.validate()` |
| RISK-CFG-10 | `Ctrl-C` leaves the terminal in raw/curses mode | `_run_view` sets `raw()` in a `try/finally` with `noraw()`/`echo()`; `curses.wrapper` ends on every exit; key `\x03` and `KeyboardInterrupt` both mapped to 130; T-0058 |
| RISK-CFG-11 | No bundled `config.example.toml` in pip/frozen installs | existing `-C` behaviour too; missing file opens on `Config()` defaults and the first save creates a complete document (REQ-CFG-006, 026, T-0042) |
| RISK-CFG-12 | Typed-load drift: a new dataclass field or kind misses the check | the check iterates `CATALOG`; T-0046 proves catalog completeness, T-0043 covers one wrong-type case per kind |
| RISK-CFG-13 | CRLF or BOM file gets rewritten to LF / fails to open | raw-byte snapshot; CRLF style detected from the original and re-applied on write; BOM refused at load with `config error:` (T-0043, T-0054) |

## Files touched (implementation)

- `src/speakinput/tui.py` — new (MOD-0006).
- `src/speakinput/config.py` — `save_config_preserving`, `_atomic_write`, `save_config` reuses `_atomic_write`.
- `src/speakinput/cli.py` — `--tui` argument, `_tui_config`, ordering after `-C` in `main()`, lazy-import shims for `App`, `list_input_devices`, `analyse_speech`, `trim_trailing_silence`.
- `pyproject.toml` — `tomlkit>=0.13,<1` in `[project] dependencies`.
- `speakinput.spec` — hidden imports `curses`, `_curses`, `tomlkit` (frozen build).
- `README.md`, `DESIGN.md`, `config.example.toml` — user docs mention `--tui` (build's job; root files are outside `docs/`).

Existing tests at risk: `tests/test_cli.py` (`cli.App`/`cli.list_input_devices`
patches still work through the shims; `_edit_config` tests unchanged; `--tui`
defaults False; `-T` unchanged); `tests/test_stt_cli.py`
(`test_help_lists_all_engines_and_models` substring assertions;
`--save-config` tests go through `_atomic_write`, stderr text
`config saved:` unchanged, new files now mode `0o600`, a symlinked target is
written through — no test asserts either); `tests/test_config.py` `to_toml`
tests unchanged.

## Test strategy

Host `pytest` only; no network. Real-terminal behaviour (raw mode, key
codes, resize, colour/no-colour) is covered by an explicit manual smoke
checklist in T-0058 because a fake screen driver cannot prove curses
terminal semantics:

- `tests/test_tui.py` (new): catalog completeness, bounds, pure helpers,
  typed load, `ConfigEditor` semantics (sections/focus, engine rule,
  secondary toggle, validation map, save outcomes), key normalizer, view
  driver on a fake screen/input queue.
- additions to `tests/test_cli.py`: `--tui` parsing, precedence, TTY guard,
  module/TERM guards, seeding, lazy-import audit.
- additions to `tests/test_config.py`: `save_config_preserving`
  preservation, table creation/removal, CRLF, atomic write, conflict,
  round-trip self-check; `_atomic_write` via `save_config`.

Cases: [../testing/cases.md](../testing/cases.md) T-0039..T-0058; trace
[../testing/trace.md](../testing/trace.md).
