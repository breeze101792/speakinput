# Local STT runtimes for speakinput — December 2026

**Date:** 2026-12-29 (date the report was written and the date the evidence below was read)
**Question:** Which Python-callable inference runtimes are the best fit for running current open speech-to-text models locally in speakinput on Linux and macOS, CPU and optional GPU?
**Scope:** short utterances (2–10 s), 16 kHz mono `numpy` input, greedy decode, optional `initial_prompt`-style vocabulary/context biasing, English and Chinese profiles, per-profile model choice.

Method: I read the local app first, then checked PyPI metadata, GitHub releases and source, and official docs/model cards. Every URL below was accessed on 2026-12-29 unless stated otherwise. Claims marked **Observed** are read directly from a source; **Inferred** are my conclusions; **Assumed** is noted where present.

---

## Bottom line

**Ranking is a fit judgment for this app, not a measured speed ranking.** No single cross-runtime short-utterance benchmark on this app's hardware was found; the per-model latency/accuracy numbers must be measured locally (see the evaluation plan at the end).

| Rank | Runtime + model candidate | Why it fits | Main tradeoff |
|---|---|---|---|
| **1** | **sherpa-onnx 2.0.4** with **Qwen3-ASR-0.6B int8**; also Cohere Transcribe 2 Nano, Parakeet TDT 0.6B v3, SenseVoiceSmall | Runs current EN/ZH models; accepts NumPy; supports greedy; has prompt/context biasing for Qwen3-ASR; tiny wheels on both OS; CPU-first; optional CUDA builds; one engine can host different models per profile | PyPI wheel is CPU-only; model-specific factories/config; Qwen3-ASR is 0.6B only; hotword docs conflict with Qwen3 API; no streaming in sherpa for Qwen3; no word timestamps documented for Qwen3 |
| **2** | **faster-whisper 1.2.1 on CTranslate2 4.9.5** with Whisper `large-v3-turbo` (or `small`) | Preserves the app's existing `initial_prompt`, greedy/beam and Word-timestamp behaviour; mature, well-documented; good CPU int8 and CUDA; easy fallback | Whisper only; 30 s encoder padding on short clips; no partial transcripts; pinned old release and PyAV 19 breakage on fresh installs; Apple Metal path is experimental and undocumented in faster-whisper itself |
| **3** | **mlx-audio 0.6.13** (Apple Silicon only) with Qwen3-ASR 1.7B/0.6B, Parakeet v3, Cohere 2 Nano, Whisper | Best fit for the newest models on Mac; Metal; accepts NumPy for Qwen3; context/hotwords; Qwen3-ASR streaming; 1.7B available | macOS/Apple Silicon only in its docs; larger Python dependency stack; model APIs are less uniform; fast-moving project; no Linux support |
| **4** | **onnx-asr 0.13.0** over ONNX Runtime 1.32.0, with Qwen3-ASR-0.6B / Parakeet / Cohere / SenseVoice | Lean (0.34 MB wrapper + ONNX Runtime), pure-Python model-specific preprocessing; accepts NumPy; many current models; timestamps; broad hardware providers | No vocabulary-prompt/context-biasing API; no streaming; 1.32 ONNX Runtime has no Intel-Mac wheel; it duplicates sherpa-onnx's role without matching its hotword support |

**Recommendation:** add **sherpa-onnx** as the second engine and target **Qwen3-ASR-0.6B int8** for both English and Chinese first. Evaluate **Cohere Transcribe 2 Nano** (latest, clean/verbatim) and **Parakeet TDT 0.6B v3** (English-only, likely fastest) under the same runtime. Keep **faster-whisper + Whisper large-v3-turbo** as the fallback that preserves Whisper prompt semantics and as the regression baseline. Add **mlx-audio** only as an optional macOS engine for 1.7B/higher-accuracy use. Do not put PyTorch/Transformers, vLLM, TensorRT-LLM or llama-server in the desktop process.

**Assumed:** the product still wants the existing layered prompt (profile vocabulary + previous clip + within-press chunk; `app.py:1235–1291`) to influence decoding. If prompt biasing is truly optional, Qwen3-ASR without prompt and Cohere 2 Nano become closer contenders; if it is mandatory, Qwen3-ASR and Whisper are the only shortlisted models that clearly support it.

---

## 1. What the app actually needs (observed in local code)

| Requirement | Local evidence |
|---|---|
| `transcribe(audio: np.ndarray, sample_rate: int, initial_prompt: str \| None) -> str` is the engine boundary | `src/speakinput/transcriber.py:165–171`, `src/speakinput/transcriber.py:253–300` |
| Audio is already mono float32 at the model rate (16 kHz for Whisper); `sample_rate` is currently ignored | `src/speakinput/transcriber.py:259–264` |
| Default decode is greedy (`beam_size=1` maps to sampling strategy 0) | `src/speakinput/transcriber.py:230–235`, `src/speakinput/transcriber.py:388–393` |
| Prompt is a layered string, capped at 400 characters because Whisper has ~224 prompt tokens | `src/speakinput/app.py:1235–1291` |
| Engines are a global config choice, not per-profile; models are per-profile | `src/speakinput/config.py:267`, `src/speakinput/config.py:276`, `src/speakinput/config.py:147` |
| The model names are a Whisper-only allowlist; downloads go through `pywhispercpp` | `src/speakinput/config.py:36–45`, `src/speakinput/config.py:55`, `src/speakinput/models.py:74–117` |
| GPU detection is coupled to strings in the loaded `libwhisper` build | `src/speakinput/transcriber.py:50–109`, `src/speakinput/transcriber.py:112–145` |

Two integration consequences (inferred):

1. A new runtime cannot be added by adding a name to `VALID_MODELS`; the runtime needs its own model registry, download locations and validation. `model` is per profile, but `engine` is global — mixing a `sherpa-onnx` model with a `faster-whisper` model in the two profiles requires either a schema change or a single engine that can host both.
2. **sherpa-onnx is attractive for this schema** because one engine can host a Qwen3-ASR model for the Chinese profile and a Parakeet or SenseVoice model for the English profile, while keeping one global `engine` value.
3. The batch `transcribe()` interface means streaming/partial transcripts are not required. Lack of streaming is not a blocker; only latency matters.

All runtimes below already have a path from the NumPy array the app holds (or can receive a temporary WAV), so "takes only a file path" is not a blocker for the top choices; the exception is Apple Speech (already handled with a temp WAV) and the external-server options (llama.cpp, vLLM).

---

## 2. Models that matter for English + Chinese

| Model family | Languages relevant here | Prompt/context biasing | Word timestamps | Weights / license | Runtime coverage observed |
|---|---|---|---|---|---|
| **Whisper large-v3 / large-v3-turbo** | 99–100 languages incl. en, zh | Yes: `initial_prompt` / `prompt_ids` | Yes (token/word/segment) | MIT; CT2 `large-v3` 3.09 GB, turbo 1.62 GB; GGML turbo q5_0 574 MB | whisper.cpp, faster-whisper, sherpa-onnx, onnx-asr, mlx-audio, Transformers, vLLM |
| **Qwen3-ASR-0.6B / 1.7B** (released 2026-01-29) | 30 languages + 22 Chinese dialects; en, zh both | Yes: free-form context in the system prompt (sherpa calls it `hotwords`; Transformers calls it `prompt`; mlx-audio exposes `hotwords`) | Forced aligner is a separate model; 0.6B model card says optional word timestamps via aligner | Apache-2.0; 0.6B 1.88 GB safetensors (sherpa int8 download 879 MB); 1.7B 4.70 GB | sherpa-onnx (0.6B), onnx-asr (0.6B), mlx-audio (0.6B + 1.7B), Transformers (0.6B + 1.7B), llama.cpp (0.6B/1.7B GGUF), vLLM |
| **Cohere Transcribe 2 / 2 Nano** (released 2026-12-04) | 14 languages incl. Mandarin, English | No prompt/hotword option found in model card or sherpa factory | Yes, word-level; also a standalone aligner | Apache-2.0; Nano 450M, 912 MB weight file, sherpa int8 files ~720 MB encoder + 191 MB decoder; 2.0 4.3 GB weight file | sherpa-onnx, onnx-asr, mlx-audio, Transformers, vLLM (via its model repo) |
| **SenseVoiceSmall** | zh, en, ja, ko, yue | No prompt option | Optional timestamp head in FunASR | FunASR Model License v1.1 (commercial use permitted with attribution per model card); 163–166 MB int8 | sherpa-onnx, onnx-asr, FunASR |
| **Parakeet TDT 0.6B v3** | 25 European languages; **no Chinese** | No prompt; sherpa transducer hotwords require `modified_beam_search` | No word timestamps in this model | CC-BY-4.0; 488 MB sherpa int8; 2.2 GB total of ONNX variants in the onnx-asr repo | sherpa-onnx, onnx-asr, mlx-audio, Transformers |
| **Voxtral / Nemotron / Moonshine / Canary / FunASR Nano** | Varies; not selected as the EN/ZH pair here | Varies by model | Varies | Varies | Supported in some of the runtimes above; see runtime sections |

Notes and citations:

- **Whisper 30 s padding:** OpenAI Whisper defines `CHUNK_LENGTH = 30`, `N_SAMPLES = 480000`, and `pad_or_trim()`; the encoder sees a 30 s window even for a 2 s press (https://github.com/openai/whisper/blob/main/whisper/audio.py, lines 16–18 and 65–67). This is a fixed-cost penalty for short dictation and is the main reason to test non-Whisper models.
- **Qwen3-ASR:** official README (https://github.com/QwenLM/Qwen3-ASR) lists 30 languages + 22 dialects, streaming/offline support, 0.6B/1.7B sizes and the 2026-06-26 native Transformers support. The Transformers model card documents the `prompt` context argument (https://huggingface.co/docs/transformers/en/model_doc/qwen3_asr, “Context / hotwords”).
- **Cohere Transcribe 2 Nano:** model card (https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) documents 14 languages including Chinese, word timestamps, verbatim and clean transcript modes, Apache-2.0, 450M parameters. I found no prompt/hotword parameter in the card or in sherpa's `from_cohere_transcribe` signature.
- **SenseVoiceSmall:** model card (https://huggingface.co/FunAudioLLM/SenseVoiceSmall) lists zh/en/ja/ko/yue and the commercial-use clarification under the FunASR Model License.
- **Parakeet v3:** model card (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) lists 25 European languages and CC-BY-4.0; Chinese is not in the list.
- **Qwen3-ASR 0.6B / 1.7B sizes and license:** Hugging Face API metadata for `Qwen/Qwen3-ASR-0.6B` and `Qwen/Qwen3-ASR-1.7B`, read 2026-12-29.
- **Cohere / Parakeet / SenseVoice / Whisper model sizes:** Hugging Face API file metadata, read 2026-12-29; sherpa-onnx release asset sizes, read 2026-12-29.

**Inferred:** Qwen3-ASR-0.6B and Cohere 2 Nano are the two strongest cross-runtime EN+ZH candidates as of this date; Parakeet v3 is an English-only speed candidate; Whisper remains the only model whose prompt semantics are already proven in this app.

---

## 3. Runtime-by-runtime findings

### 3.1 sherpa-onnx 2.0.4 (k2-fsa)

**Observed**

- Latest PyPI release **2.0.4, 2026-12-09**; repo pushed 2026-12-29; license Apache-2.0 (PyPI metadata; https://pypi.org/project/sherpa-onnx/2.0.4/; https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4).
- Wheels: CPython 3.7–3.15 (3.11+ is covered), Linux x86_64/aarch64 (`manylinux2014`), macOS universal2/x86_64/10.15 and arm64/11.0. Direct wheel cache: `sherpa-onnx` 5.2 MB + `sherpa-onnx-core` 11.8 MB on Linux x86_64; arm64 mac `sherpa-onnx` 2.8 MB + core 10.6 MB (PyPI JSON file sizes, 2026-12-29).
- Model families in the current Python API (`OfflineRecognizer` factories): Zipformer/icefall transducer and CTC, NeMo transducer/CTC/Canary, Paraformer, SenseVoice, Whisper, Moonshine, Dolphin, FireRedASR, TeleSpeech, Qwen3-ASR, FunASR Nano, Cohere Transcribe, Omnilingual ASR, w2v-BERT, MedASR (https://github.com/k2-fsa/sherpa-onnx/blob/c0ee2dee33d3b7c3dec6098db705e1c933943bac/sherpa-onnx/python/sherpa_onnx/offline_recognizer.py).
- Qwen3-ASR support is documented for the **0.6B** model (https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/index.html). The same page claims real-time/streaming examples, but the Qwen3-ASR pre-trained entry is `sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`; no 1.7B Qwen3 export is listed. A third-party project entry in the main repo's README describes running the larger Qwen3-ASR model outside sherpa-onnx on `llama-server`.
- NumPy input is the normal path: `stream.accept_waveform(sample_rate, audio)`, then `decode_stream` (offline_recognizer.py docstring/examples; https://k2-fsa.github.io/sherpa/onnx/python/index.html).
- Qwen3-ASR factory signature (source, offline_recognizer.py:480–560) accepts `conv_frontend`, `encoder`, `decoder`, `tokenizer`, `decoding_method="greedy_search"`, `provider` (`cpu` or `cuda`), `hotwords`, sampling parameters. `hotwords` is a comma-separated string. The C++ implementation turns it into the Qwen3 system prompt (https://github.com/k2-fsa/sherpa-onnx/blob/c0ee2dee33d3b7c3dec6098db705e1c933943bac/sherpa-onnx/csrc/offline-recognizer-qwen3-asr-impl.cc, `BuildQwen3SystemPromptText`, ~line 129 and ~487).
- Language for Qwen3-ASR is selected per stream with `stream.set_option("language", ...)` in the implementation (`offline-recognizer-qwen3-asr-impl.cc` ~line 848); the Python factory itself has no `language` parameter.
- Cohere Transcribe v2 Nano is documented as a 450M non-streaming model with 14 languages, auto language detection, per-stream `verbatim`/`clean` mode, and int8 encoder/decoder sizes about 720 MB + 191 MB (https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html). The Python `from_cohere_transcribe()` factory exposes `language`, `use_punct`, `use_itn`, but I did not find a `transcript_mode` keyword in that signature.
- Parakeet v3 int8 is released as `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2`, 488.1 MB, 2026-12-25 (GitHub release asset `asr-models`). SenseVoice int8 is 163–166 MB; Qwen3-ASR int8 is 878.7 MB (same release assets).
- GPU: the PyPI Linux wheel ships `libonnxruntime.so` without a CUDA provider library; CUDA builds are separate release assets, e.g. `sherpa-onnx-v2.0.4-cuda-12.x-cudnn-9.x-onnxruntime1.28.2-linux-x64-gpu.tar.bz2` (410.7 MB) and a CUDA 13 build. The install docs also list CUDA build instructions and macOS/Windows paths (https://k2-fsa.github.io/sherpa/onnx/install/index.html; release assets page for v2.0.4). The arm64 macOS wheel's bundled `libonnxruntime.dylib` contains CoreML provider strings (wheel inspection, 2026-12-29), and the API documents `provider="coreml"` for some model families; Qwen3-ASR's Python docstring lists only `cpu`/`cuda`.
- Hotword support conflict: the general Hotwords page states that **only transducer models** support hotwords and that `greedy_search` does not; it requires `modified_beam_search` (https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html). The current Qwen3-ASR and FunASR Nano factories do expose `hotwords`, and the Qwen3 C++ code feeds it into the system prompt. The general page is therefore stale for those model families; treat Qwen3 hotwords as prompt-based context, not as the transducer hotword decoder.
- Streaming: sherpa-onnx supports both streaming (`OnlineRecognizer`) and non-streaming (`OfflineRecognizer`); the Qwen3-ASR page's “real-time/streaming” entries are microphone/VAD examples, not documented incremental partial decoding in the offline API (https://github.com/k2-fsa/sherpa-onnx; Qwen3 page).
- Maintenance: latest release 2026-12-09, repo commit 2026-12-29 (GitHub API, read 2026-12-29).

**Inferred**

- This is the smallest cross-platform runtime that covers both current EN/ZH candidates and accepts NumPy in-process. The CPU-only PyPI wheel is a real GPU limitation; Linux NVIDIA users must either use the separate CUDA tarballs/build or use faster-whisper. On macOS, Qwen3-ASR in sherpa is not documented as CoreML-accelerated, so expect CPU for that model; mlx-audio is the Metal path.
- The Python factory API is clear but model-family-specific. An adapter needs a small model registry (family + file paths + optional factory), not just a changed model string.
- Whether Qwen3-ASR-0.6B int8 is fast enough for 2–10 s utterance on the target CPUs is not established by any primary benchmark I found. Measure it.

**Gaps:** no 1.7B Qwen3 in sherpa; no model auto-download from the Python API (docs distribute tar.bz2 files; the app must download, unpack, and verify them); the hotwords documentation is inconsistent; Word timestamps for Qwen3-ASR are not documented on its sherpa page.

---

### 3.2 ONNX Runtime 1.32.0 + onnx-asr 0.13.0

**Observed**

- `onnxruntime` **1.32.0, 2026-11-13**, MIT; Python >=3.11; wheels for Linux x86_64/aarch64 (`manylinux_2_28`) and macOS 14 arm64 only; no macOS x86_64 wheel in the 1.32.0 release. Linux wheel 27.8 MB, macOS arm64 22.5 MB. `onnxruntime-gpu` is a separate 251 MB Linux wheel (PyPI JSON, 2026-12-29).
- ONNX Runtime itself is a tensor executor; the ASR front end (mel spectrogram, tokenizer, model-specific pre/post-processing) must come from the model exporter or a wrapper. The `onnx-asr` project describes itself as that wrapper with “model-specific audio preprocessing” (https://github.com/istupakov/onnx-asr).
- `onnx-asr` **0.13.0, 2026-12-11**, MIT, pure-Python wheel 0.34 MB; Python >=3.11 and stated support Python 3.11–3.14; dependencies are NumPy and ONNX Runtime (CPU extra) or `onnxruntime-gpu` (GPU extra), optional Hugging Face Hub (https://pypi.org/project/onnx-asr/; README).
- API: `model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")`; `model.recognize(audio_np, sample_rate=16000)`; accepts PCM WAV paths or NumPy arrays; batch and streaming-iterator input; VAD helpers; token-level timestamps/log-probs on request (README; https://istupakov.github.io/onnx-asr/usage/).
- Models supported (README and https://istupakov.github.io/onnx-asr/supported-models/): NeMo Parakeet v2/v3, Canary, GigaAM v2–v4/multilingual, Whisper (including large-v3-turbo), Cohere Transcribe 2, Qwen3-ASR-0.6B, SenseVoiceSmall, TinyASR, Vosk/T-one, wav2vec2 CTC. Qwen3-ASR and Cohere are int8/fp16; Whisper has int8/q4 etc. Qwen3-ASR has an optional word-timestamp variant using Qwen3-ForcedAligner.
- Hardware: README says CUDA/TensorRT, CoreML/MLX, ROCm/MIGraphX, OpenVINO, DirectML and WebGPU; the docs' provider configuration uses `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`, etc. (https://istupakov.github.io/onnx-asr/inference-configuration/).
- CPU benchmark (onnx-asr README): Parakeet v2/v3 achieves 36x real-time on a Ryzen 7 9800X3D, 57x on a T4 CUDA, 320x on an RTX 5070 Ti TensorRT. This is long-form throughput, not 2–10 s latency.
- No streaming ASR: `onnx-asr` supports long-form recognition using VAD, and explicitly notes T-one streaming is not yet supported (README). I found no prompt/hotword/context parameter in the usage docs (https://istupakov.github.io/onnx-asr/usage/).
- No Intel-Mac wheel in ONNX Runtime 1.32.0, so `onnx-asr` cannot be installed from wheels on x86_64 macOS with this runtime version.

**Inferred**

- `onnx-asr` is the cleanest pure-Python ONNX wrapper and a good fallback if sherpa-onnx's C++ factories become awkward. It is not a drop-in replacement for the prompt feature: it has no documented vocabulary/context biasing. For English-only profiles, Parakeet via onnx-asr is an attractive speed candidate; for Chinese, Qwen3-ASR-0.6B works but without prompt biasing.
- Using ONNX Runtime directly (without `onnx-asr`) is only reasonable if the app owns model-specific preprocessing for each family; that is exactly the work `onnx-asr` and sherpa-onnx already provide.

**Gaps:** no prompt biasing, no streaming, no Intel-macOS wheel at 1.32, and the RTFx numbers do not answer single-short-clip latency.

---

### 3.3 CTranslate2 4.9.5 / faster-whisper 1.2.1 (Whisper)

**Observed**

- `ctranslate2` **4.9.5, 2026-12-24**, MIT; Python >=3.9; wheels for Linux x86_64/aarch64, macOS arm64 and x86_64, Windows; Linux wheel 30.7 MB, macOS arm64 1.8 MB, macOS x86_64 12.8 MB (PyPI JSON, 2026-12-29).
- `faster-whisper` **1.2.1, 2025-10-31**, MIT; pure wheel 1.1 MB; repo was pushed 2026-12-21 but has had no newer tagged release (PyPI; GitHub API, 2026-12-29). The package depends on `ctranslate2>=4,<5`, `onnxruntime>=1.14,<2`, `av>=11`, `tokenizers`, `huggingface-hub`.
- `faster-whisper` implements Whisper in CTranslate2: CPU int8 and GPU fp16/int8; word timestamps; initial prompt; language detection; Silero VAD; turbo and distil-whisper support (https://github.com/SYSTRAN/faster-whisper). It accepts a NumPy array and **skips `decode_audio()` when the input is already a NumPy array** (`faster_whisper/transcribe.py`, `if not isinstance(audio, np.ndarray): audio = decode_audio(...)`, around lines 908–911).
- CPU/GPU: CTranslate2 supports x86-64 and ARM64 CPU with MKL/oneDNN/OpenBLAS/Ruy/Apple Accelerate; NVIDIA CUDA (large-v3 benchmark); ROCm wheels on the releases page; and, new in **4.9.0 (2026-11-10)**, an **experimental Apple Metal (MPS)** backend, selected with `device="mps"` and included in Apple Silicon wheels (https://github.com/OpenNMT/CTranslate2; https://github.com/OpenNMT/CTranslate2/blob/master/docs/hardware_support.md). `device="auto"` still chooses CPU on Apple Silicon.
- `faster-whisper`'s `WhisperModel` docstring lists only `cpu`, `cuda`, `auto` for `device` (source, `transcribe.py:624–660`); MPS is not documented there. It passes the device string through to CTranslate2, so `device="mps"` may work, but that is **unverified** in this report.
- Benchmark in the faster-whisper README: small model on an i7-12700K, 13 minutes audio, 8 threads, beam 5 — fp32 2m37s / 2257 MB, int8 1m42s / 1477 MB; GPU large-v2 fp16 1m03s / 4525 MB vs int8 59s / 2926 MB. This shows int8 is useful on CPU and memory drops with int8, but it is not a 2–10 s greedy benchmark.
- Python-API-level features: `transcribe(..., beam_size=1)` (greedy), `initial_prompt`, `word_timestamps`, `vad_filter`, `language`, `compute_type` (https://github.com/SYSTRAN/faster-whisper).
- Install break: GitHub issue #1738 (opened 2026-11-29) reports that `faster-whisper 1.2.1` passes `metadata_errors=` to `av.open()`; PyAV 19 removed that argument, so a fresh install that resolves `av 19.x` fails in `decode_audio()` before any transcription (https://github.com/SYSTRAN/faster-whisper/issues/1738). The fix is on `main` but not in a PyPI release as of 2026-12-29. Passing NumPy arrays avoids `decode_audio()` (source above), but file-path callers and the app's current `ensure_model` flow's test/probe paths could hit it. Pin `av<19` or install the `main` fix until a release.
- CT2 also runs other Transformers models (e.g. LLMs, TTS), but faster-whisper only exposes Whisper.

**Inferred**

- This is the lowest-risk path for preserving the existing prompt/beam behaviour and Whisper model ecosystem, and the GPU path on NVIDIA Linux is straightforward. It does not run Qwen/Cohere/Parakeet/SenseVoice.
- Five-second utterances still pay the 30 s Whisper encoder window (Section 2), so a non-Whisper model should be tested for latency even if Whisper's quality is acceptable.
- CTranslate2's MPS backend is new and faster-whisper has not documented it; treat it as a spike, not a supported path. Also, the lack of a newer faster-whisper release despite an active repo is a maintenance risk; pin versions deliberately.

**Gaps:** no streaming/partials, no non-Whisper models, no PyPI fix for PyAV 19, MPS not documented by faster-whisper.

---

### 3.4 MLX / mlx-audio 0.6.13 (Apple Silicon)

**Observed**

- `mlx` **0.33.0, 2026-12-18**, MIT, Python >=3.11. macOS wheels are arm64 only and target macOS 15/26/27 (PyPI file tags). The MLX install docs also provide Linux CPU (`pip install mlx[cpu]`, glibc >=2.39) and Linux CUDA (`mlx[cuda12]`/`mlx[cuda13]`) packages (https://ml-explore.github.io/mlx/build/html/install.html).
- `mlx-audio` **0.6.13, 2026-12-21**, MIT, Python >=3.11; pure wheel 3.3 MB. Its README says **macOS / Apple Silicon**, requires ffmpeg for non-WAV audio, and lists STT models including Whisper, Qwen3-ASR, Parakeet TDT v3, Cohere Transcribe 2/Nano, Voxtral, Nemotron 3.5, Moonshine, Canary, MMS, Granite Speech, VibeVoice and others (https://github.com/Blaizzy/mlx-audio; https://pypi.org/project/mlx-audio/0.6.13/).
- Dependencies include `mlx>=0.32.4` (which on macOS pulls `mlx-metal` ~46.7 MB), `transformers>=5.14`, `sentencepiece`, `scipy`, `huggingface_hub`, `miniaudio`, `sounddevice` (PyPI metadata, 2026-12-29).
- Qwen3-ASR API: `from mlx_audio.stt import load; model = load("mlx-community/Qwen3-ASR-0.6B-8bit"); model.generate(audio, language=..., hotwords=...)` (README). Source shows `audio` accepts `str`, `mx.array`, or `np.ndarray`; it resamples to 16 kHz internally and supports `stream=True`, `language`, `system_prompt` and `hotwords` (https://github.com/Blaizzy/mlx-audio/blob/d31cb984a18cc29a7fe061d7a31e09208d887607/mlx_audio/stt/models/qwen3_asr/qwen3_asr.py#L1326–1360; audio preprocessing around L968–985).
- MLX-community weights: Qwen3-ASR-0.6B-8bit 1.006 GB, Qwen3-ASR-1.7B-8bit 2.463 GB, Parakeet v3 2.508 GB, Whisper large-v3-turbo fp16 1.614 GB, Cohere 2.0-nano 8-bit 0.565 GB (HF API metadata, 2026-12-29).
- `mlx-audio`'s Whisper and Parakeet classes do not all accept `np.ndarray` directly: Parakeet `generate()` is typed `Union[str, Path, mx.array]` (source), while Qwen3-ASR and Whisper do accept NumPy. This is a model-API inconsistency, not a hard blocker (convert with `mx.array`).

**Inferred**

- On Apple Silicon this is the best path to the larger Qwen3-ASR-1.7B model and to Metal-accelerated Parakeet/Cohere. It is the only shortlisted runtime that gives a desktop Mac user access to 1.7B without a server or PyTorch.
- It is not a Linux engine in practice: the README's platform line and requirements are macOS/Apple Silicon, and `mlx-audio`'s test/support story for Linux MLX is not documented. Do not plan on `mlx-audio` for Linux just because the MLX array library now builds on Linux.
- The model-specific API differences and rapid release cadence mean the adapter must pin a version and wrap each model type separately.

**Gaps:** macOS-only in practice, no CPU/CUDA story in `mlx-audio`, some classes require `mx.array` rather than NumPy, and the dependency stack is much bigger than pywhispercpp.

---

### 3.5 PyTorch 2.16.0 + Transformers 5.27.1

**Observed**

- `transformers` **5.27.1, 2026-12-11**, Apache-2.0, Python >=3.11; pure wheel 14.0 MB. `torch` **2.16.0, 2026-12-17**, Python >=3.11; Linux x86_64 wheel 547 MB (and aarch64), macOS 14 arm64 wheel 125 MB. The Linux wheel declares CUDA toolkit and NVIDIA library dependencies in its metadata, so a normal Linux install pulls a large CUDA stack (PyPI JSON, 2026-12-29).
- Transformers supports Whisper, Wav2Vec2, MMS, Parakeet, Nemotron, Cohere ASR, Voxtral, Qwen3-ASR and Moonshine model docs in the current tree (files exist under `docs/source/en/model_doc/`: `parakeet.md`, `nemotron.md`, `cohere_asr.md`, `voxtral.md`, `qwen3_asr.md`, `moonshine.md`, checked 2026-12-29).
- Qwen3-ASR native support arrived 2026-06-26; it uses `AutoProcessor` + `AutoModelForMultimodalLM` and `processor.apply_transcription_request(audio=..., language=..., prompt=...)`. `prompt` is the context/hotwords string (https://huggingface.co/docs/transformers/en/model_doc/qwen3_asr).
- The ASR pipeline accepts NumPy arrays (`np.ndarray`), `bytes`, file paths or `{"raw": array, "sampling_rate": sr}`; it has `return_timestamps` (`"word"`, `"char"`, `True`), `chunk_length_s`, `stride_length_s`, and Whisper `prompt_ids` via generation (`src/transformers/pipelines/automatic_speech_recognition.py`; Whisper generation docs). It also supports `pipeline("any-to-any")` for Qwen3-ASR per the model docs.
- The official `qwen-asr` PyPI helper is **0.0.6 (2026-01-30)** and pins `transformers==4.57.6` and (in the `vllm` extra) `vllm==0.14.0` (PyPI metadata, 2026-12-29). That is stale relative to Transformers 5.27.1; native Transformers support is the current path.
- Hardware: PyTorch supports CPU, CUDA, ROCm and Apple MPS; on macOS the arm64 wheel is 125 MB and the MPS backend is built in. CPU inference of 1.7B Qwen or large Whisper is much slower than INT8 runtimes; no primary short-utterance benchmark was found.

**Inferred**

- Transformers is the reference implementation with the broadest model and prompt coverage, and it now supports Qwen3-ASR-1.7B natively. It is a poor fit for the shipped desktop app because of wheel size, CUDA dependency load, and Python import/model load overhead. Use it offline to validate the exported ONNX/MLX/GGUF results, not as a default runtime.
- If the app ever needs an arbitrary new speech model immediately, Transformers is the escape hatch, but it should remain an optional/dev dependency.

**Gaps:** footprint is roughly two to ten times the other runtimes before models; Linux `pip install torch` pulls CUDA packages by default; `qwen-asr` pins old versions.

---

### 3.6 whisper.cpp 1.9.6 / pywhispercpp 1.5.3 (status quo)

**Observed**

- `whisper.cpp` **v1.9.6, 2026-11-23**, MIT; repo pushed 2026-12-11 (GitHub API, 2026-12-29). It is a C/C++ port of OpenAI Whisper; model targets include `large-v3` and `large-v3-turbo` (README). It supports CPU, CUDA, Vulkan, Metal/CoreML, OpenVINO and other ggml backends via build flags (README).
- `pywhispercpp` **1.5.3, 2026-12-26**, MIT; Python >=3.8 metadata but no cp38 wheel in the 1.5.3 file list; wheels for cp39–cp315, Linux x86_64/aarch64 and musl, **macOS arm64 only** (no Intel-Mac wheel); Linux wheel 4.7 MB, macOS arm64 4.1 MB (PyPI JSON, 2026-12-29).
- PyPI prebuilt wheels are **CPU-only**; GPU builds require installing from source with `GGML_CUDA=1`, `GGML_VULKAN=1`, `WHISPER_COREML=1`, etc. (README).
- API: `Model(...).transcribe(audio_np, language=..., translate=..., initial_prompt=...)`; accepts 1-D float32 NumPy arrays already at 16 kHz. The app uses this path today. 1.5.0 added VAD support; 1.5.2 fixed a CJK `UnicodeDecodeError` in token text (`whisper_full_get_token_text` returning raw bytes), relevant to the Chinese profile (https://github.com/absadiki/pywhispercpp/releases).
- Model files: Whisper large-v3-turbo GGML q5_0 574 MB / q8_0 874 MB; large-v3 q5_0 1.08 GB; small q5_1 190 MB (HF `ggerganov/whisper.cpp` file metadata, 2026-12-29).

**Inferred**

- The status quo remains the simplest/smallest packaging for Whisper and is the only shortlisted path whose GPU backend is selected at build time by the app's existing `_probe_gpu_backend` logic. It cannot run any of the new non-Whisper models. For a "modern local STT" upgrade, it is a baseline, not a destination.
- If staying with pywhispercpp, require >=1.5.2 for the Chinese tokenization fix and note the lack of a current Intel-Mac wheel.

**Gaps:** Whisper only; no incremental streaming API; CPU-only wheels; 30 s encoder padding; no model other than Whisper.

---

### 3.7 llama.cpp / ggml audio (Qwen3-ASR and other speech LLMs)

**Observed**

- llama.cpp is a separate ggml runtime from whisper.cpp. Its `docs/multimodal.md` lists **Qwen3-ASR-0.6B and Qwen3-ASR-1.7B** GGUF models along with Voxtral Mini 3B, Ultravox, Qwen2.5/Qwen3-Omni, Gemma 3/4 audio and others. The audio models are run through `libmtmd` / `llama-server` (https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md).
- The server side supports `/v1/audio/transcriptions` for Qwen3-ASR in current upstream (issues #33075 and #34309 reference it); Qwen3-ASR does **not** support `/v1/realtime` transcription, unlike Voxtral Realtime/live ASR models (issue #32760; server README “Realtime transcription” section).
- Current known prompt defect: `/v1/audio/transcriptions` puts the `prompt` into the user turn and Qwen3-ASR echoes it back verbatim in some versions (issue #33075, 2026). Language handling for Qwen3-ASR was also fixed only on 2026-12-21/PR #34309. This means prompt/context biasing via the OpenAI-compatible endpoint is not reliable for Qwen3-ASR yet.
- There is no high-level Python ASR API in the docs list (tools are `llama-cli`, `llama-server`, `llama-mtmd-cli`); a Python app would launch a server or subprocess and speak HTTP.
- **CrispASR** is a newer ggml-based multi-model C++ runtime (MIT, repo created 2026-03-29, 913 stars on 2026-12-29) that supports Whisper, Parakeet, Canary, Cohere, Voxtral, Qwen3-ASR and others, with CLI, HTTP server, C ABI and claimed Python bindings. It is not on PyPI and its Python binding maturity is unverified; watch it, do not rely on it for this release (https://github.com/CrispStrobe/CrispASR).

**Inferred**

- llama.cpp is the only easy way to run the larger **Qwen3-ASR-1.7B** on Linux with GGUF quantization and CUDA/Vulkan, but it is a separate server process, it has open prompt-echo and language bugs, and it adds another binary/runtime to package. If 1.7B on Linux becomes a requirement, it is a reasonable spike; it is not a drop-in for `speakinput` today. On macOS, mlx-audio is a better 1.7B path.

**Gaps:** external server, no in-process Python API, prompt semantics broken/echoing, no realtime for Qwen3-ASR, packaging extra binary.

---

### 3.8 vLLM 0.36.0 and TensorRT-LLM 1.3.0 (server/GPU only)

**Observed — vLLM**

- `vllm` **0.36.0, 2026-12-25**, Apache-2.0, Python >=3.11,<3.15; wheels are Linux x86_64/aarch64 (`manylinux_2_28`) only, 217 MB before dependencies (PyPI JSON, 2026-12-29). Its official install docs describe Linux as the supported GPU OS; macOS is experimental CPU-only and must be built from source with no prebuilt Apple wheels (https://docs.vllm.ai/en/latest/getting_started/installation/).
- Audio/transcription coverage in the v0.36.0 supported-models doc: Qwen3-ASR (1.7B), Whisper (small/large-v3-turbo, etc.), Voxtral, FunASR, Omnilingual ASR, Voxtral Realtime, plus Parakeet via a plugin. It has an OpenAI-compatible `/v1/audio/transcriptions` endpoint and a realtime transcription endpoint for streaming-capable models (https://github.com/vllm-project/vllm/blob/v0.36.0/docs/models/supported_models.md; docs).
- The official `qwen-asr` package's vLLM backend supports streaming inference for Qwen3-ASR; that is the main reason to use vLLM for this model (https://github.com/QwenLM/Qwen3-ASR, “Streaming Inference”).

**Observed — TensorRT-LLM**

- `tensorrt_llm` **1.3.0, 2026-11-20**, license is a mix of NVIDIA Software License Agreement and Apache-2.0 (PyPI metadata); Python 3.10–3.14 package metadata, README badges Python 3.12/3.14 and CUDA 13.5. It requires Linux x86_64/aarch64 and NVIDIA GPUs; installation is via NVIDIA containers, the NVIDIA wheel index or source build; the PyPI 1.3.0 artifact is an sdist, not a wheel (https://github.com/NVIDIA/TensorRT-LLM; https://docs.nvidia.com/deeplearning/tensorrt-llm/).
- Its support matrix lists **Whisper** and audio-language models; I did not verify Qwen3-ASR in the core TensorRT-LLM support matrix. I found no desktop-oriented Python API or macOS/CPU support (https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html).

**Inferred**

- Both are server/batch technologies: huge dependency graphs, GPU-only, Linux-only (TRT-LLM) or source-built on Mac (vLLM). They are not appropriate for a push-to-talk desktop app's in-process transcription. They are useful on a GPU box for offline accuracy comparisons or if 1.7B streaming at high concurrency becomes a goal.
- TensorRT-LLM's licensing and NVIDIA-only build are additional reasons not to ship it in a general Linux/macOS desktop app.

---

## 4. Cross-runtime matrix

Legend: “Yes” = documented in a primary source I read; “No” = not documented / absent; “Partial” = only some models; “Unverified” = code suggests it but no doc/test.

| Runtime | Model families | Accepts NumPy in-process | Prompt/context biasing | Streaming/partials | Quantization | CPU | GPU | Python wheel footprint (Linux x86_64 unless noted) | License |
|---|---|---|---|---|---|---|---|---|---|
| **sherpa-onnx 2.0.4** | Zipformer, NeMo/Parakeet/Canary, Paraformer, SenseVoice, Whisper, Moonshine, Dolphin, FireRed, TeleSpeech, Qwen3-ASR-0.6B, FunASR Nano, Cohere, Omnilingual, w2v-BERT, MedASR | Yes | Qwen3/FunASR Nano via context/hotwords; transducer hotwords require modified beam; Whisper no `initial_prompt` factory | Online models yes; Qwen3 offline/VAD only | Pre-quantized ONNX int8/fp16 variants | Yes, small | CUDA builds (separate tarballs); CoreML provider on macOS | ~17 MB runtime | Apache-2.0 |
| **ONNX Runtime 1.32 + onnx-asr 0.13** | NeMo Parakeet/Canary, GigaAM, Whisper, Cohere, Qwen3-ASR-0.6B, SenseVoice, TinyASR, Vosk/T-one, Wav2Vec2 | Yes | No | No (VAD long-form) | int8/fp16/fp4/uint8 variants per model | Yes | CUDA/TensorRT, CoreML, ROCm, OpenVINO, DirectML, WebGPU | 27.8 MB ORT + 0.34 MB wrapper | MIT (ORT and wrapper) |
| **CTranslate2 4.9.5 / faster-whisper 1.2.1** | Whisper only in faster-whisper (CT2 itself also serves other Transformer models) | Yes | Yes (`initial_prompt`) | No | int8, fp16, int8_float16 on CPU/GPU | Yes, MKL/oneDNN/Accelerate | CUDA 12/cuDNN 9; ROCm wheels; experimental MPS | 30.7 MB CT2 + 27.8 MB ORT + 29.6 MB PyAV + deps | MIT |
| **mlx 0.33 / mlx-audio 0.6.13** | Whisper, Qwen3-ASR 0.6/1.7, Parakeet, Cohere, Voxtral, Nemotron 3.5, Moonshine, Canary, MMS, Granite, VibeVoice, others | Yes for Qwen3/Whisper; some classes require mx.array | Qwen3 `hotwords`/`system_prompt`; others vary | Qwen3 `stream=True`; dedicated streaming models | 3/4/6/8-bit MLX conversions | Not in mlx-audio docs | Apple Metal | mlx-metal 46.7 MB + wheel 3.3 MB + deps (macOS) | MIT |
| **PyTorch 2.16 + Transformers 5.27** | Whisper, Wav2Vec2, MMS, Parakeet, Nemotron, Cohere, Voxtral, Qwen3-ASR, Moonshine, others | Yes | Whisper `prompt_ids`; Qwen3 `prompt`; model-specific | No general streaming ASR | fp16/bf16, quantization via extras | Yes, slow | CUDA, ROCm, Apple MPS | 547 MB Linux / 125 MB macOS arm64 (torch) + 14 MB Transformers | Apache-2.0 (Transformers); PyTorch BSD-3-Clause |
| **whisper.cpp 1.9.6 / pywhispercpp 1.5.3** | Whisper only | Yes | Yes (`initial_prompt`) | No real partial API | GGML q4/q5/q8/fp16 files | Yes | CUDA/Vulkan/Metal/CoreML via source build only | 4.7 MB Linux / 4.1 MB macOS arm64 | MIT |
| **llama.cpp (libmtmd)** | Qwen3-ASR 0.6/1.7, Voxtral, Ultravox, Qwen Omni, Gemma audio | No high-level Python ASR API | Prompt endpoint exists but Qwen3-ASR echo bug | `/v1/realtime` for supported live models; not Qwen3-ASR | GGUF q2–q8/fp16 | Yes | CUDA/Vulkan/Metal/HIP | Separate server binary | MIT |
| **vLLM 0.36.0** | Qwen3-ASR 1.7, Whisper, Voxtral, FunASR, Omnilingual, Voxtral Realtime, Parakeet plugin | Server/API; not desktop in-process | OpenAI transcription `prompt`; model-dependent | Yes for streaming-capable models (Qwen3 via vLLM backend) | GPU quantization methods, FP8/NVFP4 | Experimental CPU; Apple source build | NVIDIA CUDA, AMD ROCm, Intel XPU | 217 MB wheel + torch/CUDA deps | Apache-2.0 |
| **TensorRT-LLM 1.3.0** | Whisper, audio-language models (NVIDIA support matrix) | No (server/engine) | Model-dependent | Server streaming | FP8/FP4/INT4 etc. | No | NVIDIA only | sdist; containers/wheels via NVIDIA | NVIDIA Software License + Apache-2.0 |
| **CrispASR** (watch) | Whisper, Parakeet, Canary, Cohere, Voxtral, Qwen3-ASR, many | Claimed Python bindings; unverified | Model-dependent | Some streaming backends | GGUF q2–q8 | Yes | CUDA/Vulkan/Metal/HIP builds | No PyPI package | MIT |

---

## 5. Packaging and desktop concerns

### 5.1 Wheel availability and direct size

All sizes below are from PyPI JSON metadata or wheel inspection on 2026-12-29, not an installed environment.

| Package / version | Linux x86_64 | Linux aarch64 | macOS arm64 | macOS x86_64 | Python | Direct native wheel |
|---|---|---|---|---|---|---|
| `sherpa-onnx` 2.0.4 + core | Yes (`manylinux2014`) | Yes (`manylinux2014`) | Yes (11.0) | Yes (10.15) | cp37–cp315 | 5.2 + 11.8 MB |
| `onnxruntime` 1.32.0 | Yes (`manylinux_2_28`) | Yes | Yes (macOS 14) | **No** | >=3.11 | 27.8 MB Linux; 22.5 MB macOS arm64 |
| `onnxruntime-gpu` 1.32.0 | Yes (`manylinux_2_28`) | Yes (`manylinux_2_34`) | No | No | >=3.11 | 251 MB |
| `onnx-asr` 0.13.0 | Pure Python | Pure Python | Pure Python | Pure Python | >=3.11 | 0.34 MB + ORT |
| `ctranslate2` 4.9.5 | Yes (`manylinux_2_27/2_28`) | Yes | Yes (11.0) | Yes (11.0) | cp39–cp315 | 30.7 MB Linux; 1.8 MB macOS arm64; 12.8 MB macOS x86 |
| `faster-whisper` 1.2.1 | Pure Python | Pure Python | Pure Python | Pure Python | >=3.9 | 1.1 MB + CT2/ORT/PyAV |
| `mlx` 0.33.0 | Linux CPU/CUDA packages (`mlx[cpu]`, `mlx[cuda12]`, glibc>=2.39) | Yes | Yes (macOS 15+) | No | >=3.11 | 0.7 MB + `mlx-metal` 46.7 MB |
| `mlx-audio` 0.6.13 | Pure wheel, but docs require Apple Silicon macOS | — | Yes | — | >=3.11 | 3.3 MB + mlx/transformers/scipy |
| `torch` 2.16.0 | Yes (`manylinux_2_28`) | Yes | Yes (macOS 14) | **No** | >=3.11 | 547 MB Linux; 125 MB macOS arm64; plus CUDA deps Linux |
| `transformers` 5.27.1 | Pure Python | Pure Python | Pure Python | Pure Python | >=3.11 | 14.0 MB |
| `pywhispercpp` 1.5.3 | Yes (`manylinux_2_27/2_28`) + musl | Yes | Yes (11.0) | **No** | cp39–cp315 | 4.7 MB Linux; 4.1 MB macOS arm64 |
| `vllm` 0.36.0 | Yes (`manylinux_2_28`) | Yes | No wheel (source build) | No | >=3.11,<3.15 | 217 MB + torch/CUDA |
| `tensorrt-llm` 1.3.0 | sdist / NVIDIA index | aarch64 supported per docs | No | No | >=3.10,<4 (docs highlight 3.12/3.14) | sdist |

**Observed gaps that matter for a desktop app:**

- Intel Macs are becoming second-class: `onnxruntime` 1.32, `torch` 2.16, and `pywhispercpp` 1.5.3 publish no x86_64 macOS wheel; `sherpa-onnx` and `ctranslate2` still do. If Intel Mac is still supported, this constrains engine choice.
- `sherpa-onnx` and `onnxruntime` wheels target old-enough Linux glibc (`manylinux2014` / `manylinux_2_28`); `mlx` Linux requires glibc >= 2.39 and mlx-audio does not target Linux. `ctranslate2` needs glibc 2.27/2.28.
- The mac arm64 `mlx` wheel requires macOS >= 15 for pip; the `onnxruntime` 1.32 wheel is tagged macOS 14; `sherpa-onnx`/`ctranslate2` support macOS 11+.
- Built-in model download: `sherpa-onnx` Python does not download models; `onnx-asr`, `faster-whisper`, `mlx-audio`, Transformers and `pywhispercpp` do (Hugging Face Hub or the pywhispercpp downloader). `llama.cpp` has `-hf`; `vLLM` downloads from Hugging Face; TensorRT-LLM requires engine build/export steps.

### 5.2 Model sizes and memory

| Model | On-disk size (observed) |
|---|---|
| Whisper large-v3 (CT2) | 3.09 GB |
| Whisper large-v3-turbo (CT2 fp16) | 1.62 GB |
| Whisper large-v3-turbo (GGML q5_0) | 574 MB |
| Whisper small (GGML q5_1) | 190 MB |
| Qwen3-ASR-0.6B (sherpa int8 download) | 879 MB |
| Qwen3-ASR-0.6B (MLX 8-bit) | 1.01 GB |
| Qwen3-ASR-1.7B (MLX 8-bit) | 2.46 GB |
| Cohere Transcribe 2 Nano (sherpa int8, encoder + decoder) | ~0.91 GB |
| Cohere Transcribe 2 Nano (MLX 8-bit) | 0.565 GB |
| Parakeet TDT 0.6B v3 (sherpa int8 download) | 488 MB |
| SenseVoiceSmall (sherpa int8 download) | 166 MB |

Memory is dominated by weights plus runtime buffers. The only primary memory numbers I found are faster-whisper's 13-minute benchmark: small int8 1477 MB vs fp32 2257 MB; large-v2 GPU int8 2926 MB vs fp16 4525 MB (README). These are not short-utterance peak RSS and should not be quoted as such.

### 5.3 Startup/model-load time

No primary cross-runtime measurement of cold import + model load + first 2–10 s transcription was found. Do not infer a winner from wheel size alone. The practical expectations (inferred, to be measured):

- `sherpa-onnx` and `onnxruntime` load one or a few ONNX graphs from local files; no Python model-building. Expect model-size-bound loading, but session initialization and graph optimization can add time on first use.
- `faster-whisper` loads a CT2 model; model files are already converted; no PyTorch import required.
- `mlx-audio` imports MLX and Transformers and compiles/loads Metal kernels; first-call Metal compilation may add latency.
- `Transformers` imports PyTorch and constructs the model; slowest cold start and largest RSS.
- `vLLM`/TensorRT-LLM/llama.cpp add a server process and engine build/load; not comparable to in-process runtimes.

What would settle it: a local harness that records import time, model load, first-call and warm-call p50/p95, and peak RSS for the same 2–10 s WAV/NumPy clips on the target machines.

### 5.4 Integration with the current app

Observed code facts that will shape the work:

- `VALID_MODELS` (`config.py:36–45`) and `ensure_model()` (`models.py:74–117`) are Whisper-specific. Adding a runtime requires a runtime-aware model definition: engine, model family/factory, file paths or Hugging Face repo, download URL, size/hash, and language coverage. A bare model string cannot describe “Qwen3-ASR 0.6B int8 under sherpa-onnx”.
- `transcribe.engine` is global (`config.py:276`), while `profile.model` is per profile. A single engine that can host both English and Chinese models (sherpa-onnx, mlx-audio, faster-whisper) avoids a schema change; mixing engines per profile would require work.
- The prompt is capped at 400 characters (`app.py:1235–1291`). Whisper's `initial_prompt` and Qwen3's context prompt both accept free text at that length; sherpa's `hotwords` parameter is documented as comma-separated hotwords but is inserted directly into the Qwen3 system prompt (`BuildQwen3SystemPromptText`), so the layered prompt text should carry through. **Inferred:** test whether Qwen3 treats the layered previous-clip text as context rather than as a list of hotwords; the model card says `prompt` is free-form context, so it should.
- Qwen3-ASR in sherpa needs `stream.set_option("language", ...)`; the factory has no language parameter. The app's `language="auto"` should map to leaving it unset for auto-detection; fixed profiles should set `en`/`zh`.
- For `use_gpu`: sherpa's GPU is a build/provider choice, not the current `libwhisper` string probe (`transcriber.py:50–145`). The app should decide whether a GPU-capable sherpa build is installed and pass `provider="cuda"`; otherwise CPU. On macOS, CoreML is documented for some model families but not Qwen3-ASR.
- `beam_size` maps cleanly to `decoding_method="greedy_search"` / `"modified_beam_search"` for sherpa transducers; Qwen3-ASR's factory documents only greedy (`offline_recognizer.py:480–560`). Hotwords on transducers require modified beam, so **prompt biasing and greedy conflict for Parakeet/transducer models**. Qwen3-ASR's hotwords do not have that conflict; its factory is greedy-only.
- `translate` is present in the interface but not exposed as a user feature in the current code; most non-Whisper models do not support translation, so this is not a blocker unless translation is added later.

---

## 6. Observed vs inferred vs open

### Directly observed

- Versions, dates, licenses, Python requirements and wheel platform/size data in Section 5 come from PyPI JSON metadata read on 2026-12-29.
- sherpa-onnx's Qwen3-ASR factory, Args, greedy-only decoding, provider values and hotword wiring were read in the tagged-source files linked above.
- Qwen3-ASR's context/prompt support is documented in the Transformers Qwen3-ASR model doc; Qwen3-ASR's 30 languages + 22 dialects and 0.6/1.7B sizes are in its official README and model metadata.
- Cohere 2 Nano's 14 languages, Chinese inclusion, word timestamps, clean/verbatim modes and Apache-2.0 are in its model card; sherpa's Cohere docs confirm the int8 file sizes and v2-specific auto language/clean mode.
- Parakeet v3's 25 languages and CC-BY-4.0 are in its model card; its lack of Chinese is visible in the language list.
- faster-whisper's NumPy bypass of `decode_audio()` is in `faster_whisper/transcribe.py`; the PyAV 19 break is documented in issue #1738.
- CTranslate2's experimental MPS backend is documented in its hardware-support page and release notes.
- mlx-audio's Qwen3-ASR signature accepts NumPy, language and hotwords; its README requires Apple Silicon/macOS.
- llama.cpp's multimodal docs list Qwen3-ASR 0.6/1.7 and the server has `/v1/audio/transcriptions`; the Qwen3-ASR prompt echo and realtime limitations are in linked issues.
- vLLM's supported-models doc lists the audio/transcription models; its install docs state Linux GPU support and experimental macOS CPU source builds.
- TensorRT-LLM requires Linux/NVIDIA and has mixed NVIDIA/Apache licensing.

### Inferred

- sherpa-onnx is the best single cross-platform runtime for the current EN/ZH model set because it combines the two strongest new EN/ZH model families with tiny wheels and glue code that already accepts NumPy.
- Qwen3-ASR-0.6B is the best current model candidate under that runtime for both profiles because it supports context biasing and Chinese dialects, while Parakeet/Cohere/SenseVoice either lack Chinese or lack prompt biasing.
- Whisper large-v3-turbo remains useful as a baseline because it preserves prompt semantics; its 30 s fixed encoder window is a real cost on short clips.
- mlx-audio is the best macOS accelerator path; it should be optional so Linux and Intel-Mac users still have a working engine.
- onnx-asr is the cleanest lightweight ONNX wrapper but cannot replace the prompt feature and lacks a 1.32 Intel-Mac wheel.
- Transformers, vLLM, TensorRT-LLM and llama.cpp are reference/server technologies for this app, not desktop runtime choices.

### Open / conflicting / not established

1. **sherpa-onnx hotword documentation conflict.** The general Hotwords page says only transducer models and `modified_beam_search` support hotwords; the current Qwen3-ASR and FunASR Nano factory signatures expose `hotwords` and Qwen3 feeds them into the system prompt. The code is the more current source, but the docs should be fixed or verified. What settles it: a small test with Qwen3-ASR int8, a hotword/context string, and greedy decoding.
2. **Qwen3-ASR context quality in actual dictation.** The official docs and Transformers model card document prompt/context biasing, but I found no measurement of how the app's 400-character layered prompt (previous transcript plus vocabulary) affects 2–10 s EN/ZH clips under sherpa's int8 export. What settles it: paired clips with and without the layered prompt, measuring term recall and WER.
3. **Short-utterance latency and CPU cost.** No primary cross-runtime p50/p95 for 2–10 s clips was found. onnx-asr's RTFx numbers are long-form throughput; faster-whisper's benchmark uses 13-minute audio and beam 5. What settles it: the local benchmark in Section 7.
4. **CTranslate2 MPS under faster-whisper.** CTranslate2 4.9.0 documents `device="mps"`; faster-whisper's docstring does not list it. What settles it: an Apple Silicon test with `WhisperModel(..., device="mps", compute_type="float16")` on a short clip, checking output and latency.
5. **mlx-audio on Linux.** MLX 0.33 provides Linux CPU/CUDA packages, but mlx-audio's README requires Apple Silicon macOS. What settles it: an actual Linux install of mlx-audio; until then, treat Linux as unsupported.
6. **ONNX Runtime 1.32 on Intel Mac.** There is no x86_64 macOS wheel; whether an older ONNX Runtime + onnx-asr combination is supportable is untested.
7. **Cohere 2 Nano prompt biasing.** No prompt/hotword option is documented, but I did not test whether the model has hidden prompt support in any runtime. Treat “no prompt biasing” as the current documented behavior.
8. **Exact model load/startup times and peak RSS.** Not measured. Model file sizes and package sizes are not substitutes.
9. **sherpa-onnx Qwen3 word timestamps.** Not documented on the Qwen3 page; verify only if the app later needs timestamps.

---

## 7. Recommendation and concrete evaluation plan

### Recommendation

1. **Add `sherpa_onnx` as the primary new engine.** Start with **Qwen3-ASR-0.6B int8** (`sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`) and pass the existing layered prompt as the Qwen3 context/hotwords string. This covers English and Chinese, accepts the app's NumPy array, uses greedy decoding, and keeps the runtime ~17 MB on Linux beyond the model.
2. **Evaluate these sherpa models on the same clips before locking the profile defaults:**
   - English profile: **Parakeet TDT 0.6B v3 int8** (488 MB, no Chinese, no prompt without modified beam), **Cohere Transcribe 2 Nano int8** (≈0.9 GB, clean mode, no prompt), and **Qwen3-ASR-0.6B int8** (prompt/context).
   - Chinese profile: **Qwen3-ASR-0.6B int8**, **Cohere Transcribe 2 Nano int8**, **SenseVoiceSmall int8** (166 MB, no prompt), and Whisper large-v3-turbo as the existing-quality baseline.
3. **Keep faster-whisper / Whisper large-v3-turbo as the compatibility path.** Pin `ctranslate2>=4.9.5` and guard the PyAV 19 issue (`av<19` or the main-branch fix); pass NumPy so the file decoder is not in the hot path. Do not rely on MPS until it is tested.
4. **Add mlx-audio as an optional macOS-only engine** once the cross-platform engine is stable. It is the practical way to test Qwen3-ASR-1.7B and Metal Parakeet/Cohere on Apple Silicon.
5. **Do not ship Transformers, vLLM, TensorRT-LLM or llama-server** in the desktop process. Use Transformers (Qwen3-ASR / Whisper) offline as the accuracy reference for exported models; consider llama.cpp only if 1.7B on Linux CUDA becomes a hard requirement and the prompt-echo bug is fixed.
6. **Make the model registry runtime-aware before adding any engine.** The current `VALID_MODELS` and `ensure_model` are Whisper-only and the engine is global; that is the main code-level work item behind this research. Each model descriptor needs: engine, family, files/URL, size/hash, languages, prompt support, greedy/beam behaviour, and whether it can use GPU.

### Evaluation plan (what would settle the remaining unknowns)

Use the same 20–40 real 2–10 s clips: English and Chinese, embedded jargon from the existing prompt, a few clips with previous-clip context, and a few silent/noise clips. Run each on the target Linux CPU, the RTX 4060 Ti CUDA path, and an Apple Silicon Mac where applicable.

Measure per configuration:

- **Quality:** WER/CER on reference transcripts; term-hit rate for prompt vocabulary with and without the prompt; empty/hallucinated output on noise.
- **Latency:** model load (cold/warm), first transcription, warm p50/p95 for 2, 5 and 10 s clips; audio-to-text time only, not injection.
- **Memory:** peak RSS after model load and after 10 consecutive transcriptions; GPU VRAM if applicable.
- **Packaging:** clean-venv install size; Android? no — Linux/macOS wheel install, missing shared libraries, Python 3.11 vs 3.12/3.13; `pip install` resolution time; whether model files can be fetched and verified on demand.
- **Behavioural fit:** greedy decode works; language `auto` and fixed `en`/`zh`; prompt context does not echo; repeated/blank segments are handled like the existing post-filter.

Candidate matrix to run first:

| Candidate | Engine / model | Why test it |
|---|---|---|
| A | sherpa-onnx, Qwen3-ASR-0.6B int8 | New EN/ZH model with context + greedy |
| B | sherpa-onnx, Cohere Transcribe 2 Nano int8 | Newest model, clean mode, word timestamps, no prompt |
| C | sherpa-onnx, Parakeet TDT 0.6B v3 int8 | English-only speed candidate |
| D | sherpa-onnx, SenseVoiceSmall int8 | Smallest Chinese-capable model |
| E | faster-whisper, Whisper large-v3-turbo | Existing prompt semantics / quality baseline |
| F | mlx-audio, Qwen3-ASR-1.7B 8-bit (Mac only) | Best Mac accuracy candidate |
| G | onnx-asr, Parakeet/Qwen3 | Lean ONNX alternative; no prompt |

---

## 8. Source index (all accessed 2026-12-29 unless noted)

**Local code**

- `/mnt/projects/speakinput/src/speakinput/transcriber.py` (interface, engine registry, GPU probe, current engines)
- `/mnt/projects/speakinput/src/speakinput/config.py` (engine/model schema, defaults)
- `/mnt/projects/speakinput/src/speakinput/models.py` (Whisper-only download path)
- `/mnt/projects/speakinput/src/speakinput/app.py:1235–1291` (layered prompt and caps)

**Runtime sources**

- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx ; https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.4 ; https://pypi.org/project/sherpa-onnx/2.0.4/ ; Python API source at commit `c0ee2dee33d3b7c3dec6098db705e1c933943bac`; Qwen3-ASR docs https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/index.html ; Cohere docs https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/index.html ; Hotwords docs https://k2-fsa.github.io/sherpa/onnx/hotwords/index.html ; install docs https://k2-fsa.github.io/sherpa/onnx/install/index.html
- ONNX Runtime: https://pypi.org/project/onnxruntime/1.32.0/ ; https://pypi.org/project/onnxruntime-gpu/1.32.0/
- onnx-asr: https://github.com/istupakov/onnx-asr ; https://pypi.org/project/onnx-asr/0.13.0/ ; https://istupakov.github.io/onnx-asr/usage/ ; https://istupakov.github.io/onnx-asr/supported-models/ ; https://istupakov.github.io/onnx-asr/inference-configuration/
- CTranslate2: https://github.com/OpenNMT/CTranslate2 ; https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.5 ; https://github.com/OpenNMT/CTranslate2/blob/master/docs/hardware_support.md
- faster-whisper: https://github.com/SYSTRAN/faster-whisper ; https://pypi.org/project/faster-whisper/1.2.1/ ; https://github.com/SYSTRAN/faster-whisper/issues/1738
- MLX / mlx-audio: https://github.com/Blaizzy/mlx-audio ; https://pypi.org/project/mlx-audio/0.6.13/ ; https://ml-explore.github.io/mlx/build/html/install.html ; source commit `d31cb984a18cc29a7fe061d7a31e09208d887607`
- Transformers / PyTorch: https://pypi.org/project/transformers/5.27.1/ ; https://pypi.org/project/torch/2.16.0/ ; https://huggingface.co/docs/transformers/en/tasks/asr ; https://huggingface.co/docs/transformers/en/model_doc/qwen3_asr
- whisper.cpp / pywhispercpp: https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6 ; https://github.com/absadiki/pywhispercpp ; https://pypi.org/project/pywhispercpp/1.5.3/
- llama.cpp: https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md ; https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md ; issues #32760, #33075, #34309
- CrispASR: https://github.com/CrispStrobe/CrispASR
- vLLM: https://pypi.org/project/vllm/0.36.0/ ; https://github.com/vllm-project/vllm/blob/v0.36.0/docs/models/supported_models.md ; https://docs.vllm.ai/en/latest/getting_started/installation/
- TensorRT-LLM: https://pypi.org/project/tensorrt-llm/1.3.0/ ; https://github.com/NVIDIA/TensorRT-LLM ; https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html

**Models**

- Whisper audio constants: https://github.com/openai/whisper/blob/main/whisper/audio.py
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR ; https://huggingface.co/Qwen/Qwen3-ASR-0.6B ; https://huggingface.co/Qwen/Qwen3-ASR-1.7B
- Cohere Transcribe 2: https://huggingface.co/CohereLabs/cohere-transcribe-2.0 ; https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- Parakeet v3: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- SenseVoiceSmall: https://huggingface.co/FunAudioLLM/SenseVoiceSmall
- Whisper GGML/CT2/MLX sizes: Hugging Face API file metadata for `ggerganov/whisper.cpp`, `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, `Systran/faster-whisper-large-v3`, `Systran/faster-whisper-large-v3-turbo` (401 for the last one; the 1.62 GB turbo figure is from `mobiuslabsgmbh`), `mlx-community/Qwen3-ASR-0.6B-8bit`, `mlx-community/Qwen3-ASR-1.7B-8bit`, `mlx-community/parakeet-tdt-0.6b-v3`, `mlx-community/cohere-transcribe-2.0-nano-8bit`

**Dates and versions are as of 2026-12-29.** Anything newer must be re-checked before implementation.
