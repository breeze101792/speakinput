# MOD-0005 — `cli.py` (argument parsing and exit codes)

**Purpose:** parse CLI arguments, apply overrides, run one-shot actions
(`-L`, `-D`, `-C`, `-l`), and map config/model/startup errors to exit codes.

**Must not:** implement model logic or engine selection rules.

## Changes

### `-m/--model` and `--engine`

- `-m`: `argparse` `choices=models.all_model_names()` (union across engines;
  includes `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0`,
  `qwen3-asr-0.6b`). Unknown names remain an argparse error (exit 2) before
  config load (REQ-STT-036). If the chosen name is not valid for the
  current engine, the CLI switches to `models.engine_for_model(name)` and
  remaps profile models invalid for that engine to
  `models.default_model_for(engine)` before applying the primary override.
- `--engine NAME` (choices = `VALID_ENGINES`): overrides
  `[transcribe].engine`; when not `apple`, each profile whose model is not
  in `models_for(engine)` gets `default_model_for(engine)` (languages kept).
- Both then go through post-override `config.validate()` as today.

### Post-override validation

After all `Config.with_overrides(...)` calls and before `App(...)` /
`_diagnose`:

```python
try:
    config.validate()
except ValueError as exc:
    print(f"config error: {exc}", file=sys.stderr)
    return 1
```

Serves `-m`, `-g`, `--gpu-device`, `--threads`, etc. (REQ-STT-038). Model
vs engine mismatch therefore exits 1 before any download (REQ-STT-036).

### `-L/--list-models` (`_list_models`)

- No config load, no package import, no download; exit 0 (REQ-STT-035).
- Output format (exact layout in `docs/ui/cli.md`) groups by engine from
  `models.ENGINES`; `apple` prints a line stating the model is ignored;
  sherpa lists `qwen3-asr-0.6b` with size note.

### `_diagnose(config)`

- `_build_transcribers(profiles, engine=config.transcribe.engine,
  use_gpu=config.transcribe.use_gpu, gpu_device=config.transcribe.gpu_device,
  n_threads=config.transcribe.n_threads)`.
- Warmup `transcriber.transcribe(np.zeros(1600, dtype=np.float32), 16000,
  language=config.primary.language)`.
- Existing `ModelNotFoundError` / `ModelDownloadError` handling stays
  (exit 2).

## Exit codes (unchanged)

| Code | Meaning |
|---|---|
| 0 | success / one-shot action |
| 1 | config error (parse or validation, including model/engine mismatch) |
| 2 | argparse error; model error (not found / download failed) |
| 3 | another instance holds the single-instance lock |

## VERIFICATION

T-0030, T-0031, T-0032, T-0033.

## Config TUI additions (`--tui`, MOD-0005 delta)

Feature: `docs/requirements/features/config-tui.md`; ADR-0005.

- New long-only argument, added after `-C`:
  `parser.add_argument("--tui", action="store_true", help=...)` with the
  help text in `docs/ui/config-tui.md` §1.1. `-T` stays `--no-trailing-space`.
- `main()` order:

  ```
  parse_args → logging
  if args.list_devices: return _list_devices()
  if args.list_models:  return _list_models()
  if args.edit_config:  return _edit_config(args.config)   # -C wins over --tui
  if args.tui:          return _tui_config(args.config)    # no lock, no load_config, no overrides
  if not args.save_config: acquire_instance_lock()
  load_config → overrides → validate → save-config / diagnose / App
  ```

  Other flags (`--engine`, `-m`, `-g`, `--save-config`, …) are ignored with
  `--tui`, exactly as with `-C`. No mutual-exclusion error is introduced.
- `_tui_config(target: Path | None) -> int`:
  1. `if not (sys.stdin.isatty() and sys.stdout.isatty())`: stderr
     `error: --tui needs an interactive terminal; use -C/--edit-config to edit the file in $EDITOR`,
     return 1. This runs before importing `tui` and before touching any path.
  2. `from speakinput.tui import run_tui` (lazy import).
  3. `return run_tui(target, _seed_example)` — `_seed_example` is the existing
     `cli` helper (uses `_example_config_path`, copies only when the target is
     missing). `run_tui` does the module guards, path resolve/mkdir, seeding,
     load, curses session and returns the exit code (MOD-0006).
- `_resolve_config_target`, `_seed_example`, `_example_config_path`,
  `_edit_config` are unchanged and remain the `-C` path.
- Exit codes with `--tui`: 0 clean quit / confirmed discard / quit after a
  successful save; 1 non-TTY, missing `curses`/`tomlkit`, `TERM` unset/dumb,
  terminal setup failure, seed failure, unreadable/unparseable config,
  unexpected exception; 130 `Ctrl-C`; 2 only from argparse; 3 never.
- **Lazy imports (required by REQ-CFG-008):** the module top-level must not
  import `speakinput.app`, `speakinput.audio`, or `speakinput.silence` (they
  pull `transcriber`, `injector`, `hotkey`/`pynput`, `silence`/`numpy`,
  `sounddevice`). Replace with shims that import on call:
  - `def App(*args, **kwargs):` imports `speakinput.app.App` and returns
    `App(*args, **kwargs)` (existing `monkeypatch.setattr(cli, "App", ...)`
    keeps working);
  - `def list_input_devices():` imports
    `speakinput.audio.list_input_devices` and calls it (existing patch point
    `cli.list_input_devices` keeps working);
  - `analyse_speech` and `trim_trailing_silence` are imported inside
    `_diagnose` only.
  `acquire_instance_lock` (`singleinstance` → `os`, `sys`, `pathlib`,
  `platformdirs`) stays a normal top-level import. `speakinput.config`,
  `models`, `languages` stay top-level (stdlib + platformdirs only).
  No other behaviour of `main()` changes.

## VERIFICATION (TUI additions)

T-0039, T-0040, T-0041, T-0042, T-0043, T-0044, T-0045, T-0058. Existing
`test_cli.py` patch points (`cli.App`, `cli.list_input_devices`,
`cli._example_config_path`, `cli._seed_example`, `cli.acquire_instance_lock`,
`cli.load_config`, `cli.subprocess`) must keep working.
