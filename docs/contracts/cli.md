# Contracts — CLI Arguments and Exit Codes

**IF-0004** CLI grammar. Exact user-facing strings live in
`docs/ui/cli.md`.

## Changed/added arguments

| Arg | Values | Behaviour |
|---|---|---|
| `--engine NAME` | `whispercpp`, `faster_whisper`, `apple`, `sherpa_onnx` | overrides `[transcribe].engine` for this run; profile models invalid for the new engine are remapped to its default (`small` for Whisper engines, `qwen3-asr-0.6b` for sherpa_onnx) |
| `-m`, `--model NAME` | any `models.all_model_names()` (union of all engines) | overrides primary profile; if the name is invalid for the current engine it switches to the first engine that accepts it and remaps the other profile to that engine's default; re-validated after load |
| `-L`, `--list-models` | — | lists models grouped by engine; exits 0; no config/package/download needed |
| `-D`, `--diagnose` | — | uses configured engine, model, gpu, threads for bootstrap and warmup |
| `--check-deps` | — | runs the runtime dependency preflight (`preflight.run_preflight`): core modules, configured engine, opencc when any profile has `zh_conversion != "off"`; prints one `[deps]` line per check to stdout; exits 0 when every required check passed (non-default engine failure is `warn`), 1 when a required check failed, 2 on a config error; applies `--engine`/`-m` like app startup; no single-instance lock, no model load |
| `--save-config` | — | writes the effective config (after all overrides, validated) as TOML to the config path and exits 0; does not take the single-instance lock; failure to write exits 1 |
| `--tui` | — | opens the terminal config editor on the config path (`-c` or default), seeds a missing file from `config.example.toml`, validates on save and writes comment-preserving; one-shot, no single-instance lock, works while the app runs, changes take effect on next start; requires stdin and stdout to be TTYs and `curses`+`tomlkit` importable; does not start the app or apply overrides; exits 0 clean quit/discard, 1 startup failure, 130 `Ctrl-C`; text and behaviour in `docs/ui/config-tui.md` |

One-shot precedence: `-l`/`-L`, then `--check-deps`, then `-C/--edit-config`,
then `--tui`, then `--save-config` and app startup. `--tui` combined with other flags is
not an error; the other flags are ignored, as with `-C`. `--tui` has no
short form (`-T` is `--no-trailing-space`).

Unchanged: `-c/--config`, `-C/--edit-config`, `-l/--list-devices`,
`-g/--language`, `-P/--initial-prompt`, `-S/--silence-threshold`,
`-A/--auto-stop-seconds`, `--gpu/--no-gpu`, `--gpu-device`, `--threads`,
`--no-inject`, `--verbose`, `--debug`.

## Validation timing

1. argparse: unknown `-m` value → usage error, exit 2 (before config load).
2. `load_config` → `Config.validate()` → `ValueError` → print
   `config error: <msg>`, exit 1.
3. Apply overrides (`with_overrides`) → `config.validate()` again → same
   error path, exit 1, before any package import or download.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success / one-shot action (`-L`, `-l`, `-C`, `--tui` clean quit or discard, `--check-deps` all required checks passed) |
| 1 | config error (TOML parse or validation, including engine/model mismatch); `--check-deps` required check failed; `--tui` startup failure (non-TTY, missing `curses`/`tomlkit`, terminal init, seed, parse, unexpected exception) |
| 2 | argparse error; command-line config error under `--check-deps`; dependency preflight required failure at app startup; model error (`ModelNotFoundError`, `ModelDownloadError`) from startup or `--diagnose` |
| 3 | another speakinput instance holds the lock (`--tui` never returns 3) |
| 130 | `--tui` only: `Ctrl-C`, immediate, no dialog, terminal restored |

## Output streams

- `-L` list: stdout (format in `docs/ui/cli.md`).
- `--check-deps` lines: stdout, `[deps] ` prefix per line. At app startup
  the same result appears inside the startup banner on `deps       :` lines
  (stderr).
- Startup banner: stderr, `[startup] ` prefix per line.
- Model bootstrap lines (`checking model`, `downloading ...`, progress,
  `model ready`, `[info] ...`, `[transcribe] ...`): stderr.
- Errors: `config error: ...` or `model error: ...` on stderr.
- `--tui`: the screen is drawn on stdout only (curses); every startup error
  (`error: ...`, `config error: ...`, the `use -C/--edit-config ...` hint) and
  an unexpected-exception message go to stderr. Exact strings in
  `docs/ui/config-tui.md` §1.2 and §10.
