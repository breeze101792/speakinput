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
