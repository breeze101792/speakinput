# Build and Packaging

## Dependencies

- Base dependency bump: `pywhispercpp>=1.5.2` (guarantees the
  `large-v3-turbo*` names in `AVAILABLE_MODELS` and the CJK tokenization
  fix in 1.5.2; see ADR-0003 and `docs/research/local-stt-runtimes-2026-12.md:200,206`).
- New optional extra:
  ```toml
  [project.optional-dependencies]
  sherpa = ["sherpa-onnx>=2.0.4"]
  ```
- Install for Qwen3 engine: `pip install -e ".[sherpa]"` (or
  `pip install sherpa-onnx>=2.0.4` in the active venv). `start.sh` and
  `setup.sh` do not install extras and need no change.
- `sherpa-onnx` is imported lazily in `SherpaOnnxTranscriber.__init__` and
  in `engine_available` (caught ImportError); the app and tests run without
  it.
- Runtime wheels: Linux x86_64/aarch64 and macOS x86_64/arm64 from PyPI
  (CPU-only ONNX Runtime); CUDA builds are separate tarballs, out of scope.

## Model artifacts

- Downloaded at first run, not packaged: `qwen3-asr-0.6b` → see
  `docs/contracts/schemas.md` IF-0002/IF-0003.
- Whisper `large-v3-turbo*` download via pywhispercpp at first use into its
  existing cache.
- No checksum needs to be generated at build time for Qwen; the pinned
  size/sha256 are constants in `models.py` and verified by T-0011.

## Frozen build (`speakinput.spec`)

If the PyInstaller binary is shipped with the sherpa extra:

- Add `sherpa_onnx` (and its native libs/data: `sherpa_onnx/lib/_sherpa_onnx*`,
  bundled `libonnxruntime*`, tokenizer resources) to `hiddenimports` /
  `binaries` / `datas`, and exclude it from the base build (the base spec
  currently excludes/omits optional engines; keep the binary working without
  sherpa by lazy import).
- The model files are never bundled; the runtime cache path is unchanged.

## Known unrelated risk

`faster-whisper` fresh installs can break with PyAV 19 (`av` dependency;
`docs/research/local-stt-runtimes-2026-12.md:138,146`). This feature does
not change faster-whisper packaging; document the workaround (`av<19` or a
fixed faster-whisper release) in README instead of pinning here.

## Checks after implementation

- `pytest tests/test_models.py tests/test_config.py tests/test_transcriber.py tests/test_app.py tests/test_cli.py tests/test_recovery.py tests/test_sherpa_transcriber.py tests/test_stt_app.py tests/test_stt_cli.py`
- `ruff check src tests` (project style, line length 100).
- Manual T-0036 on a machine with the sherpa extra installed.

## Config TUI (`--tui`) additions

- New required runtime dependency in `pyproject.toml`:
  `tomlkit>=0.13,<1` (pure Python; comment-preserving TOML write, ADR-0006).
  Re-run `pip install -e .` after adding it. Imported lazily inside
  `config.save_config_preserving`; `import speakinput` and normal dictation
  startup do not import it.
- No new optional extra. `curses` is stdlib on macOS/Linux; Windows has no
  `curses` and `--tui` reports the missing module and points at `-C`
  (the dictation app itself is unaffected).
- Frozen build (`speakinput.spec`): add `"curses"`, `"_curses"`, and
  `"tomlkit"` to `HIDDEN_IMPORTS` so the PyInstaller binary keeps `--tui`.
  `tomlkit` is pure Python and collects automatically, but listing it keeps
  the intent explicit. Do not exclude `curses` on macOS/Linux builds.
- User-facing docs to update outside `docs/`: `README.md` (mention
  `speakinput --tui` next to `-C`), `config.example.toml` (header comment),
  `DESIGN.md` (CLI/config section).
- Packaging note (existing gap, not introduced here): `config.example.toml`
  is not listed as package data in `pyproject.toml` and `speakinput.spec`
  has `datas=[]`, so pip/frozen installs usually have no example to seed
  from. `--tui` (like `-C`) still opens: on defaults, and the first save
  creates a complete `config.toml` (T-0042). If a future change bundles the
  example, update `datas` and the T-0042 seeding expectation.

## Checks after implementation (Config TUI)

- `pytest tests/test_tui.py tests/test_config.py tests/test_cli.py tests/test_stt_cli.py`
- `ruff check src tests`
- Manual smoke T-0050 / T-0058: real 80×24 terminal, resize to 60×10 and below
  and back, `NO_COLOR`-equivalent (TERM without colour) run, `Ctrl-C` leaves
  the shell sane, `git diff --stat` shows only the target `config.toml` with
  comments intact.
