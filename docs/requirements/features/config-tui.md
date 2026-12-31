# Feature — TUI config editor (`--tui`)

**Status:** design (pending build). **Requirements:** REQ-CFG-001..034.
**Architecture:** [../../architecture/config-tui.md](../../architecture/config-tui.md);
module [MOD-0006 tui.py](../../architecture/modules/tui.md);
UI [../../ui/config-tui.md](../../ui/config-tui.md) and
[../../ui/guidelines.md](../../ui/guidelines.md).

## What changes for the user

`speakinput --tui` (also `speakinput --tui -c PATH`) opens `config.toml`
as a full-screen terminal form covering every field the typed config
exposes. Constrained values are chosen from pickers, booleans are toggled,
numbers and `initial_prompt` are typed in place. `s` validates and saves;
comments, blank lines, commented-out keys and key order in the file survive
because the write goes through `tomlkit` and touches only changed keys.
`q`/`Esc` with unsaved changes asks before discarding; `Ctrl-C` exits
immediately (code 130). `--tui` works while the app is running (no
single-instance lock); saved changes take effect on the next app start.
Without an interactive terminal, without `curses`, or on a file that
cannot be parsed it prints an error to stderr, exits 1, and points at `-C`.

## Scope

### Must-have

| # | Item | Req |
|---|------|-----|
| M1 | Long-only `--tui`; one-shot, no single-instance lock, honours `-c`, ignored by `-l`/`-L` and `-C` precedence | REQ-CFG-001..003 |
| M2 | TTY guard and module (`curses`, `tomlkit`) guard run before any path is touched; terminal-setup failure restores the terminal | REQ-CFG-004, 005 |
| M3 | Seed missing file from `config.example.toml`; unparseable / wrong-type / unreadable file → `config error:` + `-C` hint, exit 1; validate-failing file opens for repair | REQ-CFG-006, 007 |
| M4 | Non-interference: no locks, engine/audio/inject imports, network, subprocesses, model access; writes only the target file and one temp file in its directory | REQ-CFG-008 |
| M5 | Every field of the five config dataclasses is editable through a typed widget; catalog completeness is test-enforced | REQ-CFG-009..016 |
| M6 | Engine change remaps invalid profile models to `default_model_for(engine)`; `apple` ignores the model | REQ-CFG-017, 018 |
| M7 | Enable/disable `[profile.secondary]` | REQ-CFG-019, 020 |
| M8 | Save gated by `Config.validate()`; refusal leaves the file untouched and selects the mapped field | REQ-CFG-021, 022 |
| M9 | Comment- and order-preserving atomic save via `tomlkit`; minimal diff; round-trip self-check; external-change refusal; write errors non-fatal | REQ-CFG-023..027 |
| M10 | Quit confirmation for unsaved changes; `Ctrl-C` hard exit 130; terminal always restored | REQ-CFG-028..031 |
| M11 | Usable down to 60×10; resize handling; ASCII-only, default-colour, no-colour-safe rendering | REQ-CFG-032, 033 |
| M12 | Exit codes 0, 1, 130 (2 only from argparse); 3 never returned | REQ-CFG-034 |

### Should-have

- Picker option notes (engine/model/key/language/zh_conversion/backend/use_gpu) shown in the popup — part of the MVP spec in `ui/config-tui.md` §5.2.
- Background validation after every edit (error clears / refreshes without moving the selection) — in MVP (`REQ-CFG-021`, `ui/config-tui.md` §7.3).

### Out of scope

- Editing anything outside the six tables; free-form TOML editing; new sections; table reordering.
- Reloading the file from disk while open (save refuses on external change instead); signalling or restarting a running app instance.
- Live probing: importing engines, downloading models, checking model files, enumerating audio devices (`audio.device` is a typed index; no `sounddevice` import), testing hotkeys or inject backends.
- Changing `-C`, `--save-config`, or `Config.to_toml()` output.
- A short flag for `--tui` (`-T` is `--no-trailing-space`); a `config` subcommand.
- Windows (`curses` absent → REQ-CFG-005 path), mouse, colour themes, undo history, multi-line `initial_prompt` editing, i18n, Unicode glyphs.
- Backup files (`.bak`) — atomic replace is the recovery mechanism.

### MVP line

MVP = M1–M12 (REQ-CFG-001..034). The TTY/module guards, validation gating,
comment-preserving atomic save and the exit-code contract ship together;
there is no reduced version.

## Field catalog (REQ-CFG-009)

Widgets and exact bounds are defined in `docs/ui/config-tui.md` §4 and §5.
`Config.validate()` remains the authority for cross-field and range rules;
the widget bounds are a closed subset of what `validate()` accepts (test
T-0046). Fields with no `validate()` rule still have a widget bound in §4.

| Section | Fields (TOML key) | Widget kinds |
|---|---|---|
| `profile.primary` | `key`, `model`, `language`, `beam_size`, `zh_conversion`, `initial_prompt` | picker, picker (engine-filtered), picker, int 1..10, picker, text |
| `profile.secondary` | `enabled` (pseudo-field) + same six as primary | bool, then same six |
| `audio` | in order: `device`, `sample_rate`, `silence_threshold`, `vad_noise_margin`, `vad_min_speech_ms`, `dead_mic_consecutive`, `auto_stop_seconds`, `prev_clip_window_seconds`, `pause_media` | int? (empty = default), int, float, float, float, int, float, float, bool (order per `ui/config-tui.md` §4.3) |
| `inject` | `restore_clipboard_ms`, `trailing_space`, `backend` | int, bool, picker |
| `transcribe` | `engine`, `use_gpu`, `gpu_device`, `n_threads` | picker, tri-state picker, int, int |
| `recovery` | `transcribe_retries`, `transcribe_backoff_s`, `mic_failover_scan`, `mic_open_retries`, `injector_fallback`, `listener_restart_min_interval_s`, `transcribe_timeout_s`, `inject_timeout_s`, `busy_lock_timeout_s` | int, float, bool, int, bool, float ×4 |

37 data fields + 1 `enabled` row. Order in the editor is the §4 order.

## Requirements

| ID | Requirement | Verification |
|----|-------------|--------------|
| REQ-CFG-001 | `--tui` is a long-only option with no short form, listed in `-h`. It is a one-shot action: it does not acquire the single-instance lock, does not start the app or load a model, and succeeds while another `speakinput` process holds the lock. Saved changes take effect on the next app start. | T-0039, T-0045 |
| REQ-CFG-002 | The target is `-c/--config` when given (with `~` expanded), else `default_config_path()`. Missing parent directories are created on demand. | T-0039, T-0042 |
| REQ-CFG-003 | Precedence matches the existing one-shot actions: `-l`/`-L` first, then `-C/--edit-config`, then `--tui`; `--tui` returns from `main()` before the lock, `load_config`, overrides and `App`. Other flags (`--engine`, `-m`, `-g`, `--save-config`, …) are ignored exactly as they are with `-C`. `--tui` introduces no new usage error, so exit 2 stays limited to argparse errors. | T-0039 |
| REQ-CFG-004 | If stdin or stdout is not a TTY, `--tui` prints `error: --tui needs an interactive terminal; use -C/--edit-config to edit the file in $EDITOR` to stderr, exits 1, and creates no directory, file or temp file. This check runs first, before any module guard or path access. | T-0040 |
| REQ-CFG-005 | After the TTY check and before the target path is touched: a missing `curses` or `tomlkit` module prints an error naming the module and pointing at `-C`, exits 1, changes no file; `TERM` unset or `dumb` prints an error containing `terminal` and `-C`, exits 1, changes no file. If `curses` initialisation fails later (`curses.error` from `initscr` and similar), the error is printed to stderr after any partial initialisation is ended best-effort (`endwin` guarded), and `--tui` exits 1. | T-0041 |
| REQ-CFG-006 | If the target file does not exist it is copied from the bundled `config.example.toml` (same lookup order as `-C`) after REQ-CFG-004/005 pass and before the editor opens. If no example is bundled (or the copy leaves no file), the editor opens on `Config()` defaults with no file on disk, and the first successful save creates the file. A copy failure prints `config error: cannot create <path>: <reason>` plus the `-C` hint line and exits 1. | T-0042 |
| REQ-CFG-007 | An existing file is read as raw bytes, decoded as UTF-8 (no BOM allowed), parsed with `tomllib` and constructed with `Config.from_toml`; then a typed-load check requires every catalog data field to have the Python type (and finiteness, for floats) of its widget kind: `PICKER`/`TEXT` `str`; `BOOL` `bool`; `INT` `int` (not `bool`); `FLOAT` `int|float` finite; `OPT_INT` `None|int`; `TRI_STATE` `None|bool`. Read `OSError`, UTF-8 BOM, decode error, TOML syntax error, unknown key in a typed table (`[audio]`, `[inject]`, `[transcribe]`, `[recovery]`), or a field failing the typed-load check prints `config error: <msg>` plus the `-C` hint line to stderr, exits 1, leaves the file untouched and never enters curses. Unknown keys inside `[profile.primary]`/`[profile.secondary]` and unknown top-level keys/tables are ignored on load and preserved on save (existing `from_dict` behaviour). A file that passes the typed-load check but fails `Config.validate()` opens the editor on the parsed values with the validation message visible, the mapped field selected, and status `! invalid config - fix the highlighted field, then save`. | T-0043, T-0044 |
| REQ-CFG-008 | During a `--tui` session the process acquires no single-instance or busy lock; imports none of `pywhispercpp`, `sherpa_onnx`, `faster_whisper`, `sounddevice`, `pynput`, `evdev`, `pyperclip`, `opencc`, `numpy`, `speakinput.app`, `speakinput.transcriber`, `speakinput.audio`, `speakinput.injector`, `speakinput.silence`, `speakinput.hotkey`, `speakinput.media`; opens no socket or URL; starts no subprocess; reads or writes no model-cache path or audio device; and writes no file other than the target config and one temp file in its directory. `cli.py` therefore imports `App`, `list_input_devices`, `analyse_speech`, `trim_trailing_silence` lazily (MOD-0005 delta), so `speakinput --tui` never pays the app/audio import cost. | T-0040, T-0045 |
| REQ-CFG-009 | Every leaf field of `Profile` (primary; secondary while enabled), `AudioConfig`, `InjectConfig`, `TranscribeConfig`, `RecoveryConfig` has exactly one editable row in the editor with the widget from `ui/config-tui.md` §4; the only non-dataclass row is `profile.secondary.enabled`. No row names a non-existent field. Adding a dataclass field without a catalog row fails T-0046. | T-0046 |
| REQ-CFG-010 | Pickers offer exactly: `engine` = `VALID_ENGINES`; `model` = `models_for(engine)` in catalog order (with `engine = apple`: not editable, displays `ignored (apple)`, and Enter/Left/Right set the info status `model is ignored while engine is apple`); `language` = `VALID_LANGUAGES`; `key` = `VALID_HOTKEYS`; `zh_conversion` = `VALID_ZH_CONVERSION`; `backend` = `VALID_INJECT_BACKENDS`. `Left`/`Right` cycle with wrap-around (an out-of-list loaded value enters the list at first/last); `Enter` opens the popup (`Up`/`Down`, `PgUp`/`PgDn`, `Home`/`End`, `Enter` accepts the marked option, `Esc` cancels without change). A picker never stores a value outside its list. | T-0047 |
| REQ-CFG-011 | Bool rows (`pause_media`, `trailing_space`, `mic_failover_scan`, `injector_fallback`, and `enabled`) toggle on `Enter`/`Space`, are set true by `Right`/`l` and false by `Left`/`h`, and display `[x]` / `[ ]`. | T-0048 |
| REQ-CFG-012 | `transcribe.use_gpu` is a three-option picker `auto`, `true`, `false` mapped to `None`, `True`, `False`. On save `None` is written as the TOML string `"auto"`, `True`/`False` as booleans. Loaded string spellings normalised by `Config.from_dict` (`"yes"`, `"0"`, `""`, …) display as the normalised tri-state and are rewritten only if changed. | T-0048 |
| REQ-CFG-013 | Int rows accept decimal digits within the widget bound in `ui/config-tui.md` §4; float rows accept a finite decimal float within bound (`nan`/`inf` rejected; a loaded non-finite float is rejected at load by the typed-load check). A float row always stores a `float`; a loaded integer literal such as `vad_min_speech_ms = 80` is normalised to `80.0` in the draft and baseline, so it displays as `80`, is not dirty unless edited, and is left as the literal `80` in the file unless edited; once edited it is written with a decimal point (`80.0`). On commit, invalid syntax or an out-of-bound value is rejected: the stored value is unchanged, editing stays open with the entered text, and the desc-pane error block shows the exact refusal from `ui/config-tui.md` §5.4. `Esc` reverts to the pre-edit value. A committed identical value does not mark the editor dirty. | T-0046, T-0049 |
| REQ-CFG-014 | `audio.device` is an optional int within the widget bound 0..64: an empty editor buffer commits `None` (displayed `(system default)`, key removed on save); a non-empty value must parse as an int in 0..64. Its help text names `speakinput --list-devices`; `sounddevice` is never imported. | T-0046, T-0049 |
| REQ-CFG-015 | `profile.*.initial_prompt` is a single-line text row accepting printable ASCII, with `Left`/`Right`/`Home`/`End`/`Backspace`/`Delete`/`Ctrl-U` as in `ui/config-tui.md` §5.6; `Enter` commits, `Esc` reverts, an empty value is accepted and written `""`, and no length limit truncates a value. A loaded value containing `\n`, `\r` or `\t` is displayed with those escaped (`\n`, `\r`, `\t`) and is preserved unchanged if not edited; an edited value contains only printable ASCII. | T-0049 |
| REQ-CFG-016 | The layout, regions, column grid, row budget, section tabs, scroll markers and focus rules are those of `ui/config-tui.md` §2, §3 and `ui/guidelines.md` §6. `Tab`/`Shift-Tab` and digits `1`–`6` switch sections (wrap; each section remembers its focused row; the first visit focuses the section's first enabled row); `Up`/`Down` move within the active section's row list, stop at the first/last enabled row and skip disabled rows; the focused row is always visible; the desc pane shows the focused field's help, facts line and active error; the footer shows the mode's exact hint string. Validation mapping may move focus across sections (switching the tab). | T-0050, T-0053 |
| REQ-CFG-017 | Changing `transcribe.engine` to a known engine other than `apple` sets each enabled profile's `model` to `default_model_for(new_engine)` when the current model is not in `models_for(new_engine)`, in the same step; a model already valid is kept; `language` is never changed. Changing to `apple` leaves models untouched. An unknown loaded engine (not in `ENGINES`) never triggers a remap (`models_for` is only called with known engines). Status shows `engine set to <engine>` with `; reset primary.model, secondary.model to <model>` naming only the profiles that changed (singular forms per `ui/config-tui.md` §5.7), computed by `describe_engine_change(before, after)`. Only changed profiles become dirty. | T-0051 |
| REQ-CFG-018 | While `engine = apple`, both `model` rows are non-editable, display `ignored (apple)`, and the stored model value is preserved on save unless changed by REQ-CFG-017 after leaving `apple`. | T-0047 |
| REQ-CFG-019 | With `[profile.secondary]` absent the editor starts with `enabled` off and the six Secondary data rows disabled (`-` gutter, skipped, inert); the `enabled` row itself stays enabled and focusable. Turning `enabled` on fills the profile from `secondary_profile()` defaults and applies the REQ-CFG-017 engine rule against the current engine (skipped when the engine is `apple` or unknown); all six data rows become editable and the editor is dirty. | T-0052 |
| REQ-CFG-020 | Turning `enabled` off hides the six rows as disabled draft values, clears any error mapped to a Secondary field, and makes the draft config's `secondary` `None` for validation and save. Re-enabling in the same session restores the retained draft values (re-applying the engine rule). A successful save with `enabled` off removes the live `[profile.secondary]` table from the file (comments inside that table are removed with it; comments above the table remain as comments); after such a save, re-enabling starts from defaults again. A file containing an empty `[profile.secondary]` table loads as enabled. | T-0052 |
| REQ-CFG-021 | `s` in normal mode builds a complete `Config` from the draft (`secondary = None` while disabled) and runs `Config.validate()` before any write. On `ValueError` the save is refused, nothing is written, the first mapped field is selected and marked invalid, the desc-pane error block shows the message verbatim and the status row shows `! not saved: validation failed`. Only the first `ValueError` is reported. Validation also runs silently on load and after every edit (error clears when valid; selection and tab never move). | T-0044, T-0053 |
| REQ-CFG-022 | Validation messages map to fields per `ui/config-tui.md` §7.2: a message whose prefix is a catalog path (longest match first) selects that field; `profile.<label>: model ... is English-only` selects `profile.<label>.language`; `primary and secondary profiles share the same key` selects `profile.secondary.key`; anything else selects nothing. The mapping is tested against messages generated by `Config.validate()`, not against copied strings. | T-0053 |
| REQ-CFG-023 | A save writes through `config.save_config_preserving` so that: every comment, blank line, commented-out key, section order and inline comment in untouched text is preserved (except inside a `[profile.secondary]` table that is removed, and except trailing blank lines at end of file); a key is rewritten (by tomlkit mapping assignment `table[key] = value`, which on the pinned tomlkit keeps position, indentation and trailing comment) only when its draft value differs from the loaded value (floats compared after normalisation); an unchanged key absent from the file stays absent, and a changed absent key is appended at the end of its table container (after any comments that trail that table's last key, before the next table header); a missing table is created with all its fields in catalog order — the profile tables (`profile.primary`, `profile.secondary`) are attached to the `profile` container and render together in the profile region (a missing `[profile.secondary]` renders before the next table of the file, after the comment lines that follow `[profile.primary]`; a missing `[profile.primary]` next to an existing `[profile.secondary]` renders after it; when no `[profile.*]` table exists at all, the new profile container is appended at the end of the document), other missing tables (`audio`, `inject`, `transcribe`, `recovery`) are appended at the end of the document in canonical order; `audio.device = None` deletes the key; `use_gpu = None` writes `"auto"`; a changed float writes with a decimal point; an empty original text produces all present sections. Strings are serialized by tomlkit from the Python value. Before writing, the new text is re-parsed with `tomllib` + `Config.from_dict` and must equal the validated `Config`; a mismatch raises `ValueError` and nothing is written. Output ends with exactly one line terminator (`\n`, or `\r\n` when the original file used CRLF throughout). | T-0054, T-0055 |
| REQ-CFG-024 | Every save writes atomically: read the target's raw bytes and refuse when they differ from the snapshot captured at load or the last successful save (missing file = `b""`; see REQ-CFG-025), write the new text to a temp file in the target's directory, copy the existing target's permission bits onto it, resolve a symlink target so the link is preserved, `os.replace` into place, and remove the temp file on success and failure. No backup file is created. Line endings: a file whose original bytes use CRLF on every line ending is written with CRLF; otherwise LF. A UTF-8 BOM is rejected at load. | T-0043, T-0056 |
| REQ-CFG-025 | An `OSError` during a save, a writer `ValueError`, or a target whose raw bytes changed on disk since load/last save leaves the file untouched, keeps the editor open and dirty with the draft intact, and shows the status `! save failed: <reason>` (`config file changed on disk; reopen with --tui to reload` for the conflict case). It is non-fatal, does not change the exit code, and a later save after the cause is removed succeeds. | T-0056, T-0057 |
| REQ-CFG-026 | `s` always validates first, even when the config is clean. When validation passes and the draft is not dirty and the target file exists, nothing is written (file bytes and mtime unchanged) and the status is `no changes`. When the target file does not exist (no example was bundled), the first save writes the document even though the draft equals `Config()` defaults. | T-0042, T-0057 |
| REQ-CFG-027 | After a successful write the status is `+ saved <path>` with the right-aligned `changes take effect on the next start` reminder when W ≥ 76, the dirty flag and header `*` clear, and the baseline and on-disk snapshot update; a following clean `q` exits 0 without a prompt. The editor stays open. | T-0057 |
| REQ-CFG-028 | `q` or `Esc` in normal mode with no unsaved changes exits 0 immediately and restores the terminal. | T-0058 |
| REQ-CFG-029 | `q` or `Esc` in normal mode with unsaved changes opens the confirm-discard dialog (`ui/config-tui.md` §6.2): `y`/`Y` discards and exits 0 leaving the file untouched; `n`/`N`/`Esc`/`Enter` closes the dialog and keeps editing; any other key is ignored. Not opened while a popup or editor is open (`Esc` there cancels that mode first). | T-0058 |
| REQ-CFG-030 | `Ctrl-C` in any mode (normal, popup, editor, dialog, too-small) restores the terminal and exits 130 immediately without a dialog and without writing. The view enters curses raw mode (`curses.raw()` + `noecho()` + `keypad(True)`) so Ctrl-C arrives as key `\x03` rather than `SIGINT`; raw/chback is undone before the wrapper ends, and a `KeyboardInterrupt` delivered anyway (signal before raw mode) is mapped to 130. In the too-small state `q` and `Esc` also exit immediately (code 0, no dialog even when dirty). | T-0058 |
| REQ-CFG-031 | The terminal is restored on every exit path, including startup failures after initialisation and an unexpected exception in the event loop; in the exception case the error text is printed to stderr after restore and the process exits 1. If `curses` initialisation itself fails, any partial state is ended best-effort (`endwin` guarded) and `error: cannot initialise terminal: <detail>; use -C ...` is printed. | T-0041, T-0058 |
| REQ-CFG-032 | Minimum usable terminal size is 60 columns × 10 rows. Below that the screen shows the two-line message from `ui/config-tui.md` §8, accepts only resize, `q`, `Esc` and `Ctrl-C`, keeps all in-memory state, and restores the editable view with the same focus, section, draft and open popup/edit when resized back. `KEY_RESIZE` redraws without data loss. | T-0050 |
| REQ-CFG-033 | All screen output is ASCII (0x20–0x7E): every dynamic string (path, values, validation text, status, notes) passes through one sanitizer in the view that maps `\n`, `\r`, `\t` in `initial_prompt` values to the two-character escapes and every other character outside 0x20–0x7E to `?` (stored values are never altered; editing such a value commits the sanitized ASCII buffer as shown). Colours and attributes are only the roles in `ui/guidelines.md` §3 on the terminal's default colours; no meaning is carried by colour alone; with colour unavailable the output is identical except red/green tint is dropped; the hardware cursor is shown only while editing. | T-0058 |
| REQ-CFG-034 | Exit codes: 0 = clean quit, confirmed discard, `q`/`Esc` from too-small, or a session that quit after a successful save; 1 = non-TTY, missing `curses`/`tomlkit`, terminal init failure, seed failure, unreadable/unparseable config, unexpected exception; 130 = `Ctrl-C`; 2 only from unrelated argparse errors; 3 is never returned. A failed in-editor save does not make a later clean quit exit 1. | T-0039, T-0058 |

## Assumptions

- **A1** Widget bounds (`ui/config-tui.md` §4) are deliberately tighter than `Config.validate()` for some fields (e.g. `n_threads` 0..256, `audio.device` 0..64). Every bound value is accepted by `Config.validate()`; a loaded value outside a widget bound is displayed as invalid (`! ` marker) but is only rewritten if the user edits that field, and saving still depends only on `Config.validate()`. T-0046 verifies the bounds against `validate()`.
- **A2** `tomlkit` (`>=0.13,<1`) is a required runtime dependency of the package; if its import fails, `--tui` fails like the no-curses path (REQ-CFG-005).
- **A3** No backup file is kept; atomic replace is the recovery mechanism.
- **A4** Comments above a removed `[profile.secondary]` table stay in the file (they are comments, not part of the table); comment lines inside the table body (including comment-only continuation lines under a key) are removed with the table.
- **A5** When `config.example.toml` cannot be found for seeding (the normal case for a plain `pip install -e .` without package data and for the frozen spec's `datas=[]`), the editor starts from `Config()` defaults with no file on disk, and the first save creates the file.
- **A6** External edits to the file while the TUI is open are detected at save time by raw-byte comparison and refuse the save; there is no in-TUI reload.
- **A7** `audio.device` indices are the non-negative integers printed by `speakinput --list-devices`.
- **A8** Python's `curses` is unavailable on Windows; Windows takes the REQ-CFG-005 error path and `-C` (`docs/platforms.md` lists Windows as partial/untested).
- **A9** Typed load (REQ-CFG-007) is stricter than `Config.from_dict`: a hand-edited file with a wrong scalar type (e.g. `beam_size = "x"`) is refused with `config error:` and pointed at `-C` instead of crashing `Config.validate()` with `TypeError`; `Config.validate()` itself is unchanged.
- **A10** Line-ending style and trailing newline: CRLF files stay CRLF; the file is normalised to exactly one final line terminator on a write (trailing blank lines at EOF are dropped whenever a write occurs). No-op saves write nothing.

## Flows

Module names in brackets. Detailed screen steps are in `docs/ui/config-tui.md`.

### F1 — Launch, edit, save

1. [cli] parse args; `-l`/`-L`, `-C` keep precedence; `--tui` is handled before the single-instance lock, `load_config`, overrides and `App`. Other flags are ignored.
2. [cli] stdin/stdout TTY check → failure message, exit 1, no filesystem change (REQ-CFG-004).
3. [tui] import `curses` and `tomlkit` (lazy) → missing module message, exit 1, path untouched; `TERM` unset/`dumb` → terminal error, exit 1, path untouched (REQ-CFG-005).
4. [tui] resolve target (expand `~`), create parent directory, seed from `config.example.toml` when missing (REQ-CFG-006).
5. [tui] `ConfigEditor.load(path)`: read raw bytes (missing after seeding = no file, defaults, snapshot `b""`), decode UTF-8 (BOM rejected), `tomllib` + `from_dict`, typed-load check; no `validate()`. Errors → `config error:` + `-C` hint, exit 1 (REQ-CFG-007).
6. [tui] initialise curses in raw mode; build catalog rows from the loaded `Config`; if `validate()` fails, show the error with the mapped field selected (F2).
7. [tui] user navigates and edits; every accepted change updates the draft and dirty flag; validation re-runs silently.
8. [tui] `s`: build `Config`, `validate()` → on `ValueError` refuse (status `! not saved: validation failed`, mapped field selected), stop. If valid, not dirty and the file exists → status `no changes`, stop.
9. [tui] compare disk raw bytes with the snapshot → differ: status `! save failed: config file changed on disk; reopen with --tui to reload`, stop.
10. [config] `save_config_preserving(config, path, original_text)`: `tomlkit` parse, diff-apply, round-trip self-check, atomic write (REQ-CFG-023, 024). `OSError`/`ValueError` → returned to the editor as a write failure (editor stays dirty).
11. [tui] status `+ saved <path>` + reminder, dirty cleared, baseline and snapshot updated; editor stays open.
12. [tui] `q`, not dirty → restore terminal, exit 0.

### F2 — Fix an invalid config

1. Launch as F1 steps 1–5; the file parses (e.g. `engine = "sherpa_onnx"`, `profile.primary.model = "small"`) but `validate()` fails.
2. [tui] editor opens with the parsed values; `ConfigEditor.initialize_view()` maps the loaded validation error and focuses that field (switching tab), marked `!`; desc pane shows the message; status `! invalid config - fix the highlighted field, then save`.
3. `s` without editing: refused with the same mapping; nothing written.
4. User opens the model picker; choices are `models_for("sherpa_onnx")` = `qwen3-asr-0.6b`; selects it. An enabled secondary with the same invalid model is not changed by this edit.
5. `s` again: if secondary is still invalid, the next refusal selects secondary `model`; after fixing it, validate passes and only the changed keys are written; comments unchanged; status `+ saved`.
6. `q` → exit 0.

### F3 — Enable or disable the secondary profile

1. Open a file without `[profile.secondary]`; Secondary tab shows `enabled` off and six disabled rows.
2. Turn `enabled` on: [tui] fills `secondary_profile()` defaults, applies the engine rule (so `sherpa_onnx` gives `model = "qwen3-asr-0.6b"`), rows become editable, editor dirty.
3. Edit `key`/`language`. A duplicate key with primary is not blocked at edit time; `s` refuses and selects secondary `key` (REQ-CFG-022).
4. `s` with valid values: [config] creates `[profile.secondary]` in the `profile` container (renders before the next table of the file, after any comments trailing `[profile.primary]`) with all six keys; status `+ saved`.
5. Alternative: turn `enabled` off → rows retain their draft as disabled, draft config has `secondary = None`; editing a Primary/Transcribe field and saving removes the live `[profile.secondary]` table; comments above it stay. Re-enabling within the same session restores the draft; after a save, re-enabling starts from defaults.

### F4 — Cancel, discard, hard exit

1. Editor dirty (any edit since load or last save).
2. `q`, `Esc` (normal mode) or the dialog path → confirm-discard dialog (REQ-CFG-029).
3. `n`/`Esc`/`Enter` → dialog closes, edits intact, no file access.
4. `q` again → `y` → terminal restored, exit 0, file bytes identical to before launch (a launch-seeded file remains on disk).
5. At any point `Ctrl-C` → terminal restored, exit 130, no dialog, no write.

### Failure branches

| Case | Where | Result |
|------|-------|--------|
| FB1 Unwritable file / disk full / failed replace | F1 step 10 | `! save failed: <reason>`; file untouched; draft stays dirty; editor usable; still exits 0 on clean/discard quit (REQ-CFG-025) |
| FB2 Unparseable or wrong-type file | F1 step 5 | `config error: <msg>` + `-C` hint on stderr, exit 1, curses not entered (REQ-CFG-007) |
| FB3 Terminal too small | launch or resize | two-line too-small message; only resize/`q`/`Esc`/`Ctrl-C`; state retained (REQ-CFG-032) |
| FB4 Non-TTY or missing module | F1 steps 2–3 | error naming the cause and `-C`, exit 1, no path access (REQ-CFG-004, 005) |
| FB5 External edit while open | F1 step 9 | `! save failed: config file changed on disk; reopen with --tui to reload`; file untouched (REQ-CFG-025) |
| FB6 Terminal init failure | F1 step 6 | terminal restored if partially initialised, error to stderr, exit 1, no file change (REQ-CFG-005, 031) |
| FB7 Unexpected exception in the loop | any time | terminal restored, error text on stderr, exit 1 (REQ-CFG-031) |

## Acceptance summary

- `speakinput --tui` on a default 80×24 terminal edits all 37 fields across six tabs, validates on save, and leaves `config.toml`'s comments and ordering intact.
- Every requirement above maps to a test in `docs/testing/cases.md` (T-0039..T-0058) and `docs/testing/trace.md`.
- Manual smoke: open the real seeded file in Terminal.app / a Linux TTY, edit one picker, one numeric field and `initial_prompt`, save, `diff` the result (only the changed value tokens differ), quit, start the app and confirm the banner reflects the change (T-0058 note, unverified until run).
