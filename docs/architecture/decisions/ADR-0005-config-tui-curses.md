# ADR-0005 — Config TUI: stdlib `curses`, one `tui.py` module, no lock

**Status:** accepted (design). **Feature:** `docs/requirements/features/config-tui.md`.

## Decision

1. `speakinput --tui` is a one-shot action next to `-C/--edit-config`: it
   runs before the single-instance lock, overrides and `App` startup, honours
   `-c PATH`, and lets `-C` keep precedence. It does not acquire any lock, so
   it works while the app is running; edits take effect on the next start.
2. The screen is built on Python's stdlib `curses` only. No new UI
   dependency. `curses` is imported inside `run_tui`, never at module load;
   on platforms without it (Windows) `--tui` prints an error and points at
   `-C`.
3. All edit semantics live in one new module, `src/speakinput/tui.py`
   (MOD-0006): a declarative `CATALOG` of `FieldSpec` (path, section, key,
   kind, label, help, choices, inclusive widget bounds), pure helpers
   (`field_choices`, `format_value`, `parse_input`, `map_validation_error`,
   `get_field`, `replace_field`), and a curses-independent `ConfigEditor`
   that owns draft state, the engine/model rule, the secondary toggle,
   validation and save. The curses view (`_run_view`) is a thin draw + key
   loop calling only those APIs.
4. The catalog is hand-written code, not derived from dataclass annotations:
   annotations carry no kind, picker list, bound, label, or help text.
   Completeness is enforced by a test that reflects over the five dataclasses
   (T-0046). Widget bounds live only in the catalog and in
   `ui/config-tui.md` §4; `Config.validate()` remains the save gate.
5. The view is ASCII-only on the terminal's default colours, uses only two
   ANSI colours (red/green) as reinforcement, and never carries meaning by
   colour alone (`docs/ui/guidelines.md`).

## Why

- The config file is heavily commented and has ~37 fields in six tables.
  Editing it by hand in `$EDITOR` (`-C`) is error-prone: engine/model
  mismatches, duplicate hotkeys, `.en` + `zh`, out-of-range numbers are only
  caught at the next `speakinput` start. A form with pickers filtered by
  `models_for(engine)` and a validate-before-save gate removes that class of
  mistake without changing the file format.
- `curses` is in the stdlib on macOS and Linux, ships inside the PyInstaller
  build without new wheels, works over SSH, and matches the project's
  minimal-dependency style. `textual`/`rich` would add a dependency tree
  (and its own event loop and styling model) for one screen; the project has
  no TUI framework to reuse.
- A headless `ConfigEditor` is required to test the rules that matter
  (engine rule, secondary toggle, validation mapping, save outcomes) without
  a pseudo-terminal, and keeps the curses layer small enough that manual
  smoke plus a few startup/exit driver tests cover it.
- Not taking the single-instance lock matches `-C` and `--save-config`: the
  editor is a file action, not a second app instance. Refusing to open while
  the app runs would make the common "tweak a setting and restart" flow
  worse for no data-safety benefit (the app reads the file only at startup
  and save detects concurrent edits).

## Alternatives rejected

- **`textual` / `rich` / `prompt_toolkit` UI:** new runtime dependency and a
  styling layer that would need its own design guideline; no second screen
  to amortise it. Rejected.
- **Reuse `-C` and spawn `$EDITOR` with validation on save:** no pickers, no
  field help, still lets invalid combinations be written; `-C` stays as the
  free-form path and fallback.
- **Regenerate the file from `Config.to_toml()`:** drops every comment and
  reorders tables; rejected in ADR-0006.
- **Separate modules for catalog, editor, writer, and view:** the catalog is
  data with no caller but `tui.py`; the writer belongs in `config.py`
  (ADR-0006); splitting the view from the core would move the same
  `FieldSpec` type across a module boundary for one screen.
- **A `speakinput config` subcommand:** the CLI is flat argparse today; a
  new long flag (`--tui`, short `-T` is taken by `--no-trailing-space`) fits
  the existing one-shot flags (`-C`, `-L`, `-D`).

## Consequences

- New module `tui.py`; `cli.py` gains `--tui` and `_tui_config`;
  `pyproject.toml` gains a `tomlkit` dependency (ADR-0006); `speakinput.spec`
  needs the `curses`/`tomlkit` hidden imports.
- Widget bounds are deliberately stricter than `Config.validate()` for some
  fields (e.g. `n_threads` 0..256, `audio.device` 0..64). A loaded value
  outside a bound is shown invalid (`! `); saving still depends only on
  `Config.validate()`. Documented in `requirements/features/config-tui.md`
  A1.
- `Ctrl-C` exits 130 immediately without a confirmation dialog; `q`/`Esc`
  with unsaved changes opens the confirm dialog. Exit codes are 0, 1, 130
  (and 2 only from argparse); 3 is never returned by `--tui`.
- Windows has no TUI path; it falls back to `-C`.
