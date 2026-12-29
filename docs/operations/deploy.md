# Deploy / Release

- No new service or deployment step. Release flow is unchanged
  (`release.sh`, pip editable install, or PyInstaller binary).
- `config.example.toml` (build agent updates it): document
  `engine = "sherpa_onnx"`, `model = "qwen3-asr-0.6b"`, the turbo names,
  and the `pip install -e ".[sherpa]"` install line.
- README (build agent updates it): engine table, model table, `-m`/`-L`
  reference, first-download size and cache path, Qwen ignored knobs
  (`initial_prompt`/`beam_size`/`use_gpu`).
- `DESIGN.md` engine section: update the three-engine table/fallback text
  and remove the false "ensure_model handles faster_whisper / apple no-op"
  claim (it becomes true with this change).
- Existing user configs need no migration: default engine stays
  `whispercpp`, default model stays `small`.
