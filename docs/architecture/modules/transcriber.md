# MOD-0002 — `transcriber.py` (STT engine registry and engines)

**Purpose:** define the transcription contract, the four engine adapters, the
engine registry/factory, availability probing, and engine-specific summary
text.

**Must not:** parse config, build prompts, apply `zh_conversion`, or touch
injection. Model downloading belongs to `models`; the factory only calls
`models.ensure_model` for its documented fallback path.

**Dependencies:** `numpy`; `models.whisper_fallback_model`,
`models.resolve_for_language`, `models.ensure_model` (factory fallback),
`models.QWEN3_ASR_REQUIRED_FILES`; lazy imports of `pywhispercpp`,
`faster_whisper`, `sherpa_onnx`, `Speech`/`Foundation`. GPU probing stays whisper.cpp-specific
(`_probe_gpu_backend`, `_resolve_context_params`, `_gpu_summary` unchanged).

**State owned:** engine objects inside each transcriber instance. Instance
`language` is the default; per-call overrides never mutate it.

## PROVIDES

### `Transcriber` protocol

    class Transcriber(Protocol):
        def transcribe(self, audio: np.ndarray, sample_rate: int,
                       initial_prompt: str | None = None,
                       language: str | None = None) -> str: ...

- `audio`: 1-D float32 mono, `sample_rate` Hz.
- `initial_prompt`: `None` = instance default; `""` = no prompt.
- `language`: `None` = **use the instance's constructor language**.
  Otherwise a value `"auto" | "en" | "zh"` overrides for this call only.
  Engines normalize `"auto"` to their own auto sentinel themselves
  (whispercpp/faster_whisper → `None` passed to the library;
  sherpa → no `set_option`; apple → system locale). The app always passes
  the string `profile.language`.
- Empty `audio` returns `""` without calling the model.
- Instances are shared across calls; `transcribe` must reset/override
  per-call language/prompt on every call (pywhispercpp mutates persistent
  model params per call, so the value must be passed explicitly each time).

### `engine_available(engine)`

    engine_available(engine: str) -> tuple[bool, str | None]

Catches **all `Exception`** (not just `ImportError`; a broken native wheel
raises `OSError`/`RuntimeError`), returning `(False, reason)`; never raises.

| engine | Check | False reason |
|---|---|---|
| `whispercpp` | `pywhispercpp.model.Model` importable | `"pywhispercpp is not installed"` |
| `faster_whisper` | `faster_whisper.WhisperModel` importable | `"faster_whisper is not installed"` |
| `apple` | `sys.platform == "darwin"` and `from Speech import SFSpeechRecognizer` | `"only available on macOS"` / package missing / import error |
| `sherpa_onnx` | `sherpa_onnx.OfflineRecognizer.from_qwen3_asr` importable/usable | `"sherpa_onnx is not installed"` / `"installed sherpa_onnx has no Qwen3-ASR support (need >=2.0.4)"` / import error |

Used by `app` before `ensure_model` so a missing/broken package never
triggers a model download (REQ-STT-011).

### `SherpaOnnxTranscriber`

    class SherpaOnnxTranscriber:
        ENGINE_NAME = "sherpa_onnx"

        def __init__(self, model: str | Path, language: str = "auto",
                     beam_size: int = 1,
                     translate: bool = False, initial_prompt: str = "",
                     *, use_gpu: bool | None = None,
                     gpu_device: int = 0, n_threads: int = 0) -> None

- `model` is the model directory from
  `ensure_model(..., engine="sherpa_onnx")`. Constructor checks the dir and
  six required files exist; else `TranscriberError` (normally
  `ensure_model` raised `ModelDownloadError` first). `n_threads < 0` →
  `TranscriberError`.
- Lazy `import sherpa_onnx` wrapped: any `Exception` →
  `TranscriberError` (install hint; version hint when `from_qwen3_asr` is
  missing).
- Recognizer construction:
  `OfflineRecognizer.from_qwen3_asr(conv_frontend=<dir>/conv_frontend.onnx,
  encoder=<dir>/encoder.int8.onnx, decoder=<dir>/decoder.int8.onnx,
  tokenizer=<dir>/tokenizer, num_threads=<threads>, sample_rate=16000,
  feature_dim=128, decoding_method="greedy_search", provider="cpu",
  max_total_len=512, max_new_tokens=_SHERPA_MAX_NEW_TOKENS, temperature=1e-6,
  top_p=0.8, seed=42)` — no `hotwords`.
  `_SHERPA_MAX_NEW_TOKENS = 128` (sherpa default; enough for a ≤15 s slice).
- `threads = n_threads` if > 0 else `min(4, os.cpu_count() or 1)`.
- `use_gpu is True`: print once to stderr `[transcribe] warning:
  sherpa_onnx runs CPU-only (PyPI wheel is CPU-only); ignoring use_gpu`.
  `None`/`False`: no warning. `gpu_device`, `beam_size`, `translate`,
  `initial_prompt` ignored; constructor language normalized to
  `_SHERPA_LANGUAGE_NAMES` mapping or None.
- `_SHERPA_LANGUAGE_NAMES = {"en": "English", "zh": "Chinese"}`;
  `"auto"`/`""`/`None` → no language option.
- `_SHERPA_SLICE_SECONDS = 15` (see transcribe step 3).
- `transcribe(audio, sample_rate, initial_prompt=None, language=None) -> str`:
  1. `audio.size == 0` → `""`. Ignore `initial_prompt`.
  2. Effective language: `language` if not None else constructor language;
     if `"auto"`/`""`/`None` → no option; else map `en`/`zh` via
     `_SHERPA_LANGUAGE_NAMES` (unknown code → no option, no crash).
  3. Split `audio` into consecutive non-overlapping slices of at most
     `_SHERPA_SLICE_SECONDS * sample_rate` samples (one slice for the
     common short press). This keeps prompt + audio tokens + generated
     tokens inside `max_total_len=512` so long holds are never silently
     truncated by sherpa (≈13 audio tokens/s; 15 s ≈ 195 tokens; 195 + 128
     + prompt overhead < 512). A boundary may split a word — accepted
     limitation.
  4. For each slice: `stream = recognizer.create_stream()`; if mapped
     language: `stream.set_option("language", mapped)`;
     `stream.accept_waveform(sample_rate, np.ascontiguousarray(slice,
     dtype=np.float32))`; `recognizer.decode_stream(stream)`; collect
     `stream.result.text.strip()` if non-empty.
  5. Join collected texts with `" "` and return.
- Any exception from the sherpa library during construction or decode
  propagates as-is (app recovery catches it and reloads); constructor
  wraps package/import failures as `TranscriberError`.
- Engine GPU summary text: `"cpu (sherpa-onnx wheel)"`.

### Other engines — interface changes

- `WhisperCppTranscriber`: `ENGINE_NAME = "whispercpp"`; per-call
  `language`: effective = per-call override if not None else constructor
  value; normalize `"auto"`/`""` to `None`; pass to
  `self._model.transcribe(language=...)` every call.
- `FasterWhisperTranscriber`: `ENGINE_NAME = "faster_whisper"`; same
  normalization; pass `language=` on each `transcribe`.
- `AppleSpeechTranscriber`: `ENGINE_NAME = "apple"`; per-call language maps
  through `_LOCALE_MAP` (`en`→`en-US`, `zh`→`zh-CN`, `auto`→system locale)
  to the request locale; constructor language remains the default. Model
  argument ignored.
- All engines accept the four-argument `transcribe` call; `language`
  defaults to `None` so existing positional calls keep working.
- Model label for the banner is owned by `app` (see MOD-0004); transcribers
  expose only `ENGINE_NAME`.

### `create_transcriber`

Signature unchanged:

    create_transcriber(engine, model="small", language="auto", beam_size=1,
                       translate=False, initial_prompt="", *, use_gpu=None,
                       gpu_device=0, n_threads=0) -> Transcriber

- Unknown engine warn + choose `whispercpp`.
- On `TranscriberError` for engine != `"whispercpp"`:
  1. `fb = models.whisper_fallback_model(model)`
  2. `fb = models.resolve_for_language("whispercpp", fb, language)[0]`
     (so an Apple/`.en` fallback with `zh`/`auto` upgrades to multilingual)
  3. warn `[transcribe] engine '<engine>' unavailable (<exc>); falling
     back to whispercpp with model '<fb>'`
  4. `fb_ref = models.ensure_model(fb, engine="whispercpp")` — a download
     failure here propagates as `ModelDownloadError` (app prints
     `model error: ...`, exit 2; REQ-STT-027)
  5. `return WhisperCppTranscriber(model=fb_ref, language=language,
     beam_size=beam_size, translate=translate, initial_prompt=initial_prompt,
     use_gpu=use_gpu, gpu_device=gpu_device, n_threads=n_threads)`
  - If that `WhisperCppTranscriber` construction raises `TranscriberError`
    (whispercpp itself broken), let it propagate (REQ-STT-015).
- `whispercpp` failure re-raises unchanged.
- Registry: `"whispercpp"`, `"faster_whisper"`, `"apple"`,
  `"sherpa_onnx"`.

### `engine_gpu_summary(engine, use_gpu, gpu_device)`

    engine_gpu_summary(engine: str, use_gpu: bool | None, gpu_device: int) -> str

- `whispercpp` → `_gpu_summary(use_gpu, gpu_device)` (unchanged text).
- `faster_whisper` → `"cpu (forced off)"` when `use_gpu is False`;
  else `"cuda (GPU N)"` only when `_probe_gpu_backend()=="cuda"`; else
  `"cpu"`.
- `apple` → `"system (SFSpeechRecognizer)"`.
- `sherpa_onnx` → `"cpu (sherpa-onnx wheel)"`.

## ERRORS

`TranscriberError` only for engine availability/init failures (import,
model dir/files missing in constructor, recognizer/model init failure, bad
thread count). `ModelDownloadError` from the factory's fallback `ensure_model`
propagates to `app`/`cli` (exit 2).

## INVARIANTS

- `transcribe` never mutates instance language/prompt defaults.
- Empty audio returns `""` for every engine.
- `SherpaOnnxTranscriber` never sends hotwords or `initial_prompt`.
- Qwen clips ≤ 15 s produce one decode; longer clips produce
  `ceil(duration / 15 s)` decodes and concatenated text.
- Provider is `"cpu"` for sherpa in v1.
- Shared instance safe for concurrent calls (callers serialize via the
  event worker; no internal mutable state added).

## VERIFICATION

| Clause | Test |
|---|---|
| sherpa init args, threads, ignored knobs, cpu warning, engine_available | T-0018 |
| sherpa missing package / old package / broken import / missing files | T-0019 |
| sherpa language mapping, auto unset, empty audio, strip, no hotwords | T-0020, T-0021 |
| sherpa slicing >15 s, concatenation, per-slice language | T-0037 |
| per-call language whispercpp/faster_whisper/apple; `None` default | T-0022 |
| factory fallback model rule + ensure_model + errors; whisper re-raises | T-0023, T-0024, T-0025 |
| engine_gpu_summary per engine | T-0029 |
