# Open-weight and hosted STT models for local EN+ZH dictation — state of the art, late 2026

Research note. Read-only; no code changed. Survey date: **2026-12-29**.

## Question

What are the best open-weight speech-to-text (STT) models and hosted APIs usable as of late 2026 for a local, offline, push-to-talk dictation app on Linux and macOS (Python), transcribing short English and Mandarin utterances (16 kHz mono) with optional vocabulary biasing?

Decision it feeds: whether to stay on Whisper via whisper.cpp/pywhispercpp, or move a profile (or both) to a newer model and runtime.

## Local grounding (what is in play today)

- Project at `/mnt/projects/speakinput`; pywhispercpp is the hard dependency (`pyproject.toml:10-19`), Python >= 3.11.
- Engines present: `whispercpp` (default), `faster_whisper` (CTranslate2), `apple` (macOS SFSpeechRecognizer) — `src/speakinput/config.py:267-276`, `src/speakinput/transcriber.py:530-541`. Engine is selected in `[transcribe] engine`.
- One or two profiles, each bound to (model, language, initial_prompt) — `config.example.toml:11-74`, `src/speakinput/app.py:548-613`. `language` is pin-able per profile (`en`, `zh`, or `auto`); `beam_size = 1` (greedy) is the default; `initial_prompt` is a Whisper lexical prior (`config.example.toml:41-53`, `src/speakinput/transcriber.py:221-234, 257-283`).
- Audio path is 16 kHz mono; GPU is a rebuild-time choice for pywhispercpp (`src/speakinput/transcriber.py:1-35`). User hardware noted in code: NVIDIA RTX 4060 Ti on Linux; macOS also targeted.
- Whisper pads every input to a 30 s window (encoder fixed 1500 frames), which makes short utterances cost close to a long one on CPU. This matters for push-to-talk.

Everything below is external evidence dated at the read date unless marked as inference.

---

## How to read this note

Tags used per claim:

- **[L]** leaderboard result (read from the cited leaderboard snapshot / a dated article quoting a version)
- **[V]** vendor-reported (model card, vendor blog, paper by the maker)
- **[T]** independent third-party measurement or reproduction
- **[I]** my inference from the cited facts

Caveats that apply throughout:

1. **The Open ASR Leaderboard changed methodology on 2 Nov 2026** (dropped LibriSpeech from the average, added harder sets) and has had several dataset versions since. Scores from different versions are not comparable. Micdrop (updated 2026-12-08) states the 2 Nov change; FluidVox reads v1.19.1 (2026-12-15) on 2026-12-17 (`https://www.fluidvox.com/blog/best-speech-to-text-model`).
2. **English leaderboard ≠ Mandarin accuracy.** FLEURS-zh CER and Chinese-dictation CER / WER (WenetSpeech, AISHELL-1/2) are separate measurements. Cross-vendor Chinese numbers use different normalizers (simplified/traditional, punctuation, digits) and can differ by 2–5 points on the same benchmark family.
3. Vendor "X% fewer errors" and self-run benchmarks are labelled **[V]**; independent dictation harnesses (Handy, aiview.tw, Vocco, speakmore) are labelled **[T]**.
4. Model sizes are parameter count at BF16 unless stated; disk sizes are quantized artifacts as measured by the cited source.

---

## Finding (short version)

- **Genuinely SOTA open models as of late Dec 2026:** Cohere Transcribe 2 (2B) and Transcribe 2 Nano (450M) — released 2026-12-07; Qwen3-ASR 1.7B/0.6B (2026-01-29); TheWhisper large-v3-turbo (TheStage AI, CC-BY-4.0); NVIDIA Nemotron 3.5 Transcribe 30B-A3B (Oct 2026, dataset-scale); MiMo-V2.5-ASR 8B (May 2026, Chinese/English); TheStage Whisper fine-tune. Whisper large-v3-turbo (Oct 2024) is now mid-pack on accuracy but still the most universally supported.
- **For this app's exact use case (local EN+ZH, short utterances, Linux + macOS, Python), the two strongest candidates are Qwen3-ASR-1.7B (or 0.6B) and Cohere Transcribe 2 / Nano.** They lead the independent dictation benchmarks in English and Mandarin respectively and have broad 2026 runtime support (llama.cpp, sherpa-onnx, MLX, transformers, vLLM). Each has one material gap relative to speakinput: Qwen's prompt-based vocabulary biasing is unreliable (can inject prompt words into the transcript), and Cohere 2 has **no** vocabulary/prompt control at all and no native streaming.
- **Whisper large-v3-turbo is the zero-code-change upgrade** (already supported by whisper.cpp/pywhispercpp and faster-whisper) but improves accuracy only modestly and remains behind on Chinese; it is not the "smarter" answer.
- **TheWhisper large-v3-turbo is the best accuracy jump that keeps the Whisper architecture and prompt-style biasing**, but whisper.cpp does not support it yet (open issue, 2026-12-20); it needs transformers/PyTorch or its own SDK.
- **For an English-only profile** Parakeet Unified EN 0.6B is the best speed/accuracy pick (3.99% in Handy's English dictation eval; 5.91% OAL offline; 160 ms streaming). It cannot do Mandarin.

### Ranked top 5 for local EN+ZH dictation (evidence and caveats below)

| # | Model | Why it ranks here | Principal catch |
|---|-------|-------------------|-----------------|
| 1 | **Qwen3-ASR-1.7B** (0.6B as CPU/light fallback) | Best independent Mandarin dictation numbers (Handy: zh CER 7.14% FLEURS, 4.9% CER on 617 real zh-TW dictation clips; en 3.23%), Apache 2.0, prompt context, streaming via vLLM, llama.cpp/MLX/sherpa-onnx (0.6B int8) | Prompt/hotword leakage on silence/short clips (GitHub #186); 1.7B slower on CPU; no whisper.cpp support |
| 2 | **Cohere Transcribe 2 (2B)** and **2 Nano (450M)** | Best open English WER (4.97%), FLEURS 14-language 2.99%, zh FLEURS CER 6.83%, HushBench 0.00% non-speech output, word timestamps, verbatim/clean modes, Apache 2.0, llama.cpp/MLX/sherpa-onnx (Nano), very fast | **No vocabulary prompt**, no native streaming; auto language detect degrades on <3 s clips (pass language explicitly); independent zh dictation evidence is for v1, not v2 |
| 3 | **TheWhisper large-v3-turbo** (TheStage AI) | Whisper-architecture accuracy jump: OAL 5.65% vs 8.75% turbo; AISHELL-1 zh CER 4.00% vs 6.15%; 39 languages; 10–30 s windows; keyword prompting; CC-BY-4.0 | Not in whisper.cpp (issue open 2026-12-20); CC-BY-4.0; less third-party dictation evidence; needs PyTorch/ONNX/SDK path |
| 4 | **Whisper large-v3-turbo** (OpenAI) | Zero integration risk: supported by current pywhispercpp/whisper.cpp (q5_0 547 MiB, q8_0 834 MiB), MIT, 99 languages, keeps `initial_prompt` | Accuracy only mid-pack (OAL 8.75%, Handy en 4.38%, zh 8.50%); hallucination on silence still present (8 flagged tails in 617 zh clips) |
| 5 | **Fun-ASR-Nano-2512** (800M) | Lightweight Chinese specialist: 2nd-best zh-TW dictation (5.4% CER), 7 dialects/26 accents, **true hotword support**, 0.83 GB Q8, 10.7× GPU / 7.9× CPU on Handy's laptop target; runs in sherpa-onnx, llama.cpp, transcribe.cpp | Weights licence is FunASR Model License (Apache-2.0 tag disputed; commercial OK with attribution per maintainer); long audio >60–90 s collapses; no punctuation/digits in some outputs; English weaker (Handy en 5.49%) |

**Honorable mentions:** Parakeet Unified EN 0.6B; Parakeet TDT 0.6B v3; Breeze-ASR-25 (zh-TW); Whisper large-v3; Distil-Whisper large-v3.5; GLM-ASR-Nano-2512; MiMo-V2.5-ASR (8B); SenseVoiceSmall (fast, older); Moonshine v2 streaming (English edge); Voxtral Realtime 4B / Voxtral Mini 3B (open); Granite Speech 5.0 / 5.0-TurboCTC (no zh ASR); Canary-Qwen 2.5B; Nemotron 3.5 Transcribe / Nemotron Speech Streaming / Nemotron 3.5 ASR Streaming; Kyutai STT; Meta Omnilingual ASR; VibeVoice-ASR-Streaming; Gemma 4 (audio input, not dedicated ASR); TranscribePsy2.

---

## 1. Benchmark landscape

### 1.1 English Open ASR Leaderboard (OAL) snapshot, v1.19.1 (updated 2026-12-15, read 2026-12-17)

Source: FluidVox article quoting OAL v1.19.1 (2026-12-15), read 2026-12-17, `https://www.fluidvox.com/blog/best-speech-to-text-model` **[L]**. Averages are over 9 English sets (7 public + 2 private).

| Model | Type | Avg WER % | AMI WER % | RTFx (OAL) |
|---|---|---:|---:|---:|
| yoob ASR Pro v1 | cloud | 4.47 | 4.93 | — |
| **Cohere Transcribe 2 (2B)** | open | **4.97** | 6.52 | 8,718 |
| AssemblyAI-STT-3.7 | cloud | 5.41 | 6.65 | — |
| azure-speech-09-2026 | cloud | 5.50 | 6.70 | — |
| ElevenLabs Scribe v2 | cloud | 5.93 | 8.20 | — |
| **Qwen3-ASR-1.7B** | open | 6.15 | 8.31 | 836 |
| gemini-transcribe-1 | cloud | 6.59 | 9.19 | — |
| gpt-transcribe | cloud | 6.80 | 8.95 | — |
| Parakeet TDT 0.6B v2 | open | 6.93 | 9.09 | 6,148 |
| Parakeet TDT 0.6B v3 | open | 7.04 | 9.42 | 6,322 |
| Whisper large-v3 | open | 8.24 | 13.63 | 471 |
| Whisper large-v3-turbo | open | 8.75 | 13.88 | 809 |

Also on the board in earlier/related snapshots: TheWhisper large-v3-turbo 5.65% (v1.18.2, 2026-12-09, `https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo`), Granite Speech 5.0 2B 6.59% and Granite 4.1 2B 5.33% (card/Nov snapshot; Micdrop 2026-12-08), Nemotron 3.5 Transcribe 6.10% and multilingual 4.69% (Micdrop, Nov 2026 board), Canary-Qwen 2.5B 6.83% (Nov board), Parakeet Unified EN offline 5.91% on the older 8-set evaluation (`https://huggingface.co/nvidia/parakeet-unified-en-0.6b`).

Notes:
- **Cohere Transcribe 2 is the top open model on this board (4.97%), 5th overall.** Its card quotes the same 4.97% (all 9 sets) and 4.39% (7 public sets) **[V]** (`https://huggingface.co/CohereLabs/cohere-transcribe-2.0`, accessed 2026-12-29).
- The board is **English-only**. Chinese scores need separate sources.

### 1.2 Real dictation benchmarks (more relevant than OAL to speakinput)

Handy (open-source local dictation app; benchmark site `https://models.handy.computer`, read 2026-12-29) evaluates models through `transcribe.cpp` at Q8_0 on the FLEURS test split and reports accuracy + speed on a Ryzen 4750U laptop (CPU and Vulkan iGPU) **[T/L-vendor-adjacent]**. Their numbers are single-run harness results, not the OAL.

**English FLEURS (Handy, Q8_0, read 2026-12-29):** Qwen3-ASR-1.7B **3.23%**, Canary-Qwen 2.5B 3.58%, Voxtral-Mini-3B 3.89%, Parakeet Unified EN 3.99%, Whisper large-v3 4.03%, Parakeet TDT v2 4.11%, Granite 4.1 2B 4.14%, Qwen3-ASR-0.6B 4.23%, Parakeet TDT 1.1B 4.24%, Granite 5.0 TurboCTC (NC) 4.30%, Whisper large-v3-turbo 4.38%, Canary 1B v2 4.47%, Granite 5.0 TurboCTC 4.61%, Parakeet TDT v3 4.83%, Cohere Transcribe v1 5.08%, Fun-ASR-Nano 5.49%, Voxtral Realtime 6.27%, Nemotron Speech Streaming EN 6.43%, SenseVoiceSmall 7.14%, Moonshine streaming medium 7.87%, Nemotron 3.5 ASR Streaming 7.90%, Whisper medium 4.64%, Whisper small 6.51%.

**Mandarin FLEURS (Handy, CER %, Q8_0, read 2026-12-29):** Qwen3-ASR-1.7B **7.14**, Qwen3-ASR-0.6B 7.57, Whisper large-v3 7.98, Breeze-ASR-25 8.10, Whisper large-v3-turbo 8.50, Fun-ASR-Nano 8.59, Fun-ASR-MLT-Nano 8.64, MOSS-Transcribe-Diarize 9.23, SenseVoiceSmall 10.12, Voxtral Realtime 10.41, Cohere Transcribe v1 11.18, Whisper medium 13.13, Moonshine streaming tiny-zh 13.88, Nemotron 3.5 ASR Streaming 18.87.

**Recommendations for English + Mandarin (Handy, read 2026-12-29):** overall ≤5 s GPU wait: **Cohere Transcribe 2 7.63%** (worst-language error), 3.2 s GPU wait; fast ≤4 s CPU: **Cohere Transcribe 2 Nano 10.04%**, 1.6 s CPU wait; accurate ≤10 s GPU: **Qwen3-ASR-1.7B 7.14%**, 7.3 s GPU wait. English-only accurate pick: Qwen3-ASR-1.7B 3.23%; English overall/fast: Parakeet Unified EN 3.99% (1.2 s GPU / 2.1 s CPU). These "wait" times are for a 30 s utterance on the 4750U target (`https://models.handy.computer/recommendations`).

**Independent zh-TW dictation test (aiview.tw, 2026-11-02, Handy 0.9.8 / transcribe.cpp, Vulkan, RTX 3090; 617 clips @ ~27 s = 4.8 h, Common Voice 16.1 zh-TW; CER after punctuation/whitespace removal and traditional conversion)** — `https://aiview.tw/articles/handy-hex-dictation-zhtw-2026-11` **[T]**:

| Model (Handy default quant) | CER % (after trad. conv.) | Median | P90 | Hallucinated tails (/617) | Sec/clip | 248 s narration CER |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-ASR 1.7B (Q5_K_M) | **4.9** | 3.6 | 11.4 | 1 | 0.38 | 14.9% |
| Fun-ASR Nano (Q8_0) | 5.4 | 4.2 | 11.9 | 1 | 0.27 | 99% (repeat loop) |
| Qwen3-ASR 0.6B (Q8_0) | 6.3 | 5.0 | 14.0 | 1 | 0.27 | 23.2% |
| Fun-ASR Nano MLT (Q8_0) | 6.7 | 4.0 | 13.8 | 1 | 0.28 | 99% |
| Breeze-ASR-25 (Q5_K_M) | 7.0 | 5.7 | 15.7 | 1 | 0.47 | 10.3% |
| Whisper large-v3 (Q5_K_M) | 8.7 | 6.5 | 17.2 | 47 | 0.49 | 9.8% |
| Whisper large-v3-turbo (Q8_0) | 9.1 | 6.6 | 18.8 | 8 | 0.24 | 10.9% |
| Cohere Transcribe **v1** (Q5_K_M) | 9.6 | 7.8 | 19.6 | 1 | 0.29 | 96% (repeat) |
| Voxtral Mini 4B Realtime (Q5_K_M) | 10.6 | 6.7 | 23.4 | 1 | 1.63 | 10.4% |
| Whisper medium (Q8_0) | 11.9 | 6.8 | 20.7 | 1 | 0.43 | 11.7% |
| SenseVoiceSmall (Q8_0) | 13.5 | 8.0 | 30.2 | 1 | 0.21 | 59.0% |
| faster-whisper turbo (CPU control) | 12.3 | 9.4 | 25.9 | 155 | 5.2 | 37.3% |

Caveat: these clips are ~27 s concatenations of read sentences, not 2–5 s push-to-talk clips; the test used Q5_K_M/Q8_0 defaults and Handy's VAD/segmentation. Treat the ranking as indicative, not a direct measurement of speakinput.

**Other third-party dictation/ASR measurements:**
- speakmore (RTX 4060 Ti + i5-13400F, 2026-10-16/17; 97 real dictation clips, 42.5 min, mostly zh/zh-en): Qwen3-ASR 0.6B Q8 Vulkan **p50 240 ms** per clip (~73× realtime), CPU p50 2.65 s (6.1×); SenseVoice Q8 Vulkan 186×, CPU 19.6×; CPU peak RSS ~2.5–4.0 GB for Qwen. (`https://github.com/zephyr4123/speakmore/blob/main/bench/results/asr-windows-2026-10-17.md`, `.../asr-round1-2026-10-16.md`) **[T]**
- Vocco (Apple M5 Pro CPU, 4 threads, 615 s mixed zh/en): Qwen3-ASR 0.6B int8 RTF 0.088 (11.4×), zh CER 11.1%, en WER 28.7%; SenseVoice int8 RTF ~0.014; Apple on-device zh-CN CER 9.3% but en WER 52.6%. (`https://github.com/leemingynng-create/vocco-asr-benchmark`) **[T]**
- OpenCaptions (sherpa-onnx, CPU, seconds of audio per second): SenseVoice 35×; Moonshine base 28×; Parakeet v3 15.5×; Whisper distil-large-v3.5 5.4×; Whisper small 4.8×; Whisper large-v3-turbo 4.7× (CTranslate2 4.2×); Qwen3-ASR 0.6B int8 4×; Cohere Transcribe (v1 2B) 2×; Whisper large-v3 0.4×. Peak RAM 0.5–4.3 GB. (`https://docs.opencaptions.app/project/speech-model-benchmarks`) **[T]**
- Qwen3-ASR 0.6B int8 sherpa-onnx on Xeon 4 threads: RTF 0.12–0.15 (6.6–8×); 1.7B RTF 0.21–0.23 (`https://github.com/k2-fsa/sherpa-onnx/pull/3399`, 2026-03-24) **[T]**.
- whisper.cpp/Whisper timings on a MacBook Pro M2 (Transformers.js q8, 3 s sentence): tiny 320 ms, base 440 ms, small 1000 ms, turbo 3800 ms (`https://micdrop.dev/blog/top-open-source-speech-to-text-models`, 2026-12-08) **[T]**.

### 1.3 Chinese / multilingual benchmark caveat

Cohere reports FLEURS zh CER 6.83–6.84% for the 2B (vendor run); Qwen reports FLEURS-zh 2.41% for the 1.7B on its own card; Handy's independent FLEURS run gives 7.14% for Qwen 1.7B; an independent comparison quoted by XiaoHu.AI lists Cohere 2 at 6.84%, Qwen3-ASR-1.7B at 7.39% and Whisper large-v3 at 7.61% on the same FLEURS/Google setup (`https://xiaohu.ai/en/article/cohere-transcribe-2`, 2026-12-08). These spreads are mostly normalization/eval-harness differences (simplified/traditional, punctuation, digits, reference text), not necessarily model changes. **Do not compare Chinese numbers across vendors without checking the normalizer.**

---

## 2. Model families (late 2026)

### 2.1 New 2026 leaders

#### Cohere Transcribe 2 (2B) / Transcribe 2 Nano (450M)
- **Released 2026-12-07** (Cohere blog, `https://cohere.com/blog/transcribe-2`); weights `CohereLabs/cohere-transcribe-2.0` and `...-2.0-nano`; tech report dated 2026-12-07 (`https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07`). **[V]**
- **Architecture:** FastConformer encoder (RoPE, QK-norm, SwiGLU, RMSNorm) + lightweight Transformer decoder with GQA; two timing heads; trained from scratch. 2B / 0.45B params (`https://huggingface.co/CohereLabs/cohere-transcribe-2.0`, read 2026-12-29). **[V]**
- **Languages:** 14, including English and Mandarin Chinese, plus Arabic, Japanese, Korean, Vietnamese, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish. Language auto-detect or explicit; verbatim or clean transcript modes; word timestamps/forced alignment. **[V]**
- **Accuracy [V]:** OAL 9-set English 4.97% (2B) / 5.77% (Nano); FLEURS 14-lang avg 2.99% / 4.51% (CER for zh/ja/ko); FLEURS zh CER 6.83–6.84% (2B) / 8.83% (Nano, secondary source); Far-field 8.13% / 12.95%; long-form 7.77% / 8.20%; SwitchLingua code-switching 7.05% / 14.91%; HushBench "clips with any output" 0.00% / 0.61% (v1 was 48.71%). **[V/T]** (v1/2.0 numbers are vendor run; OAL is leaderboard-verified for 2B).
- **Limitations [V]:** no native streaming; **no free-form prompt or custom vocabulary list** (only language + verbatim/clean); no diarization; auto language detection on **clip durations under 4 s** is less accurate than explicit language (+0.90 pp 2B / +2.29 pp Nano error on Common Voice clips <3 s, mostly transcribing a word or two in another language). Long audio >35 s is auto-split at quiet points in Transformers. **[V]**
- **Speed [V]:** vLLM H100 long audio RTFx 4,310 (2B) / 8,120 (Nano); OAL RTFx 8,718 (2B) (v1.19.1). Independent: Handy's 30 s-utterance GPU wait 3.2 s (2B) / 1.0 s (Nano) on an AMD 4750U iGPU; CPU 1.6 s (Nano). Output on those runs: 3.27% (2B, EN+IT worst lang) / 4.05% (Nano). **[T]**
- **Quantized artifacts:** GGUF Q8_0: 2B ≈ 2.27 GB (161 MB decoder + 2,105 MB mmproj), Nano ≈ 473 MB (90 + 383 MB); MLX 8-bit: 2.4 GB / 553 MB (`https://github.com/tapresle/Earshot-Notes/blob/main/docs/benchmarks/20261213-cohere-transcribe.md`, 2026-12-13; `https://github.com/Neywa-Labs/mlx-audio/pull/1281`, 2026-12-07). **Sherpa-onnx Nano int8:** encoder ≈ 720 MB + decoder ≈ 191 MB on disk (911 MB unpacked; 492 MB archive), added 2026-12-11/12 (`https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/v2.html`, `https://github.com/k2-fsa/sherpa-onnx/pull/4481`). **[T]**
- **License:** Apache 2.0. **[V]**

#### Qwen3-ASR 1.7B / 0.6B
- **Released 2026-01-29**; weights Apache 2.0; tech report arXiv 2601.21337 (`https://huggingface.co/Qwen/Qwen3-ASR-1.7B`, `https://arxiv.org/html/2601.21337v2`). **[V]**
- **Architecture:** built on Qwen3-Omni foundation; LLM-style decoder with audio encoder; one model for offline + streaming (streaming only via vLLM backend); Qwen3-ForcedAligner-0.6B for timestamps (11 languages). **[V]**
- **Languages:** 30 languages + 22 Chinese dialects (Mandarin, Cantonese, Wu, Minnan, Sichuan etc.); singing voice support. **[V]**
- **Accuracy:** official card: LibriSpeech clean/other 1.63/3.38, GigaSpeech 8.45, CV-en 7.39, FLEURS-en 3.35, AISHELL-2 2.71, WenetSpeech net/meeting 4.97/5.88, SpeechIO 2.88, FLEURS-zh 2.41, CV-zh 5.35, KeSpeech 5.10, FLEURS-yue 3.98, CV-zh-tw 3.77 (1.7B) **[V]**. OAL v1.19.1 English 6.15% (`https://www.fluidvox.com/blog/best-speech-to-text-model`, 2026-12-17) **[L]**. Independent Handy FLEURS: en 3.23%, zh 7.14% (1.7B); zh-TW 617-clip dictation CER 4.9% (1.7B) / 6.3% (0.6B) **[T]**.
- **Streaming:** supported, vLLM backend only; no batching/timestamps in streaming; vendor reports streaming WER 3.33 avg vs 2.69 offline on its own test set. **[V]**
- **Context/hotwords:** supports free-form context in a system prompt (`prompt="Vocabulary: ..."`; HF Transformers docs `https://huggingface.co/docs/transformers/en/model_doc/qwen3_asr`); sherpa-onnx added hotwords + per-stream language hint (`CHANGELOG.md` v1.12.35/1.12.36, PRs #3434, #3468, #3472). **Known issue:** with short/silent audio the prompt can leak into the output or override the transcript (GitHub issue #186, June–September 2026: "近乎静音的音频 + system-hotwords → 输出 hotwords"; community recommendation is to attach a CTC hotword retriever or avoid hotwords). **[T]**
- **Sizes/quantization:** 0.6B Q8 ≈ 0.79–0.85 GB, int8 ONNX archive 838 MB (unpacked ~937 MiB); 1.7B Q8_0 ≈ 2.17–2.19 GB, Q6_K 1.67–1.69 GB, Q5_K_M 1.41–1.52 GB, Q4_K_M 1.28–1.32 GB; BF16 4.07 GB; mmproj encoder ≈ 0.36–0.64 GB (`https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF`, `https://huggingface.co/moonbox-dev/Qwen3-ASR-1.7B-GGUF`). **[T/L]**
- **Concurrency/throughput:** 0.6B reaches 2000× throughput at concurrency 128 (vendor claim) **[V]**; single-stream timings above.

#### TheWhisper large-v3-turbo (TheStage AI)
- Fine-tuned Whisper large-v3-turbo, **809M params, CC-BY-4.0**, 39 languages in HF metadata (28 per vendor blog). First release Jan 2026; v3 weights Dec 2026 (`https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo`, `https://app.thestage.ai/blog/TheWhisper:-%231-Open-Multilingual-Model-Open-ASR-Leaderboard?id=30`, 2026-12-03). **[V]**
- **Accuracy (OAL v1.18.2, 2026-12-09):** English 9-set **5.65%** (original turbo 8.75%); 7 public sets 4.96%; multilingual 8-language 4.31% (original 9.94%); AISHELL-1 zh CER 4.00% (original 6.15%); FLEURS zh 4.53% (original 4.84. Note: its own FLEURS table with original references gives zh CER 7.74% vs 4.53 on the leaderboard-normalized table — normalizer difference). **[V/L]**
- **Features:** 10/15/20/30 s input windows (vs Whisper fixed 30 s) via positional-embedding changes; keyword prompting `context_text` in SpeechKit SDK; streaming pipeline in SDK; ElasticModel S/M/L/XL compression sizes (S ≈ ≤2% degradation); Apple ANE/ CoreML path (16.7× realtime, 233 tok/s, ~96 MB for a 2.6 s clip on M2 Max, vendor) and NVIDIA engines. **[V]**
- **Runtime:** plain Hugging Face Transformers (`model.safetensors`, no token), ONNX/CoreML for SDK, TheStage Python SDK for engines. **Not supported by whisper.cpp as of 2026-12-20** (`https://github.com/ggml-org/whisper.cpp/issues/4263`). **[T]**

#### NVIDIA Nemotron 3.5 Transcribe (30B A4B)
- 30B-parameter MoE (~4B active), **released 2026-10-28**, OpenMDW-1.1, 40 languages, offline (no streaming), vLLM/SGLang/Transformers. OAL English 6.10%, multilingual 4.69%, long-form 10.52% (Nov 2026 board) (`https://micdrop.dev/blog/top-open-source-speech-to-text-models`, 2026-12-08; `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`). **[L/V]** Too large for local consumer dictation; relevant only as a datacenter/server option.

#### MiMo-V2.5-ASR (Xiaomi, 8B)
- Released May 2026 (blog 2026-05-28; API July 2026), MIT, 8B transformer decoder + 1.2B audio tokenizer; Mandarin + English + Cantonese + Wu/Hokkien/Sichuan dialects, code-switching, lyrics. Vendor claims AISHELL-2 CER 2.52%, FLEURS-zh 2.41%, FLEURS-yue 3.28%, LibriSpeech-clean 1.45%, 8-English-set avg 5.73% (`https://huggingface.co/XiaomiMiMo/MiMo-V2.5-ASR`, `https://mimo.xiaomi.com/mimo-v2-5-asr`). **[V]** 8B is heavy for a laptop dictation hotkey; MLX/Transformers listed, no sherpa/whisper.cpp. API $0.074/hr (`https://mimo.mi.com/models/en-US/mimo-v2.5-asr`).

#### VibeVoice-ASR-Streaming (Microsoft, 1.5B / 7B)
- Released 2026-09-02, MIT, 10 languages incl. Chinese/English; streaming with speaker attribution and customized hotwords; 22-frame (2.9 s) chunk + 0.5 s lookahead; ~2 s speaker-attribution latency; HF metadata reports 3B params for the "1.5B". No independent leaderboard results yet (`https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B`, arXiv 2609.02812). **[V]** Too new and speaker-attribution-oriented for short dictation.

### 2.2 NVIDIA Parakeet / Canary / Nemotron streaming

- **Parakeet TDT 0.6B v3** (2025-08-14): 600M FastConformer-TDT; 25 European languages (no Chinese); CC-BY-4.0; punctuation/caps, timestamps; OAL 6.32–7.04% (version-dependent); Handy en 4.83%, FLEURS avg 11.97% across 25 languages; 6,322 RTFx OAL; mmap ~0.68 GB Q8; runs NeMo, silero, sherpa-onnx int8, NeMo-Speech.cpp GGUF (`https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3`). **[V/L/T]**
- **Parakeet TDT 0.6B v2** (May 2025): English only; Handy en 4.11%, OAL 6.93%; ~0.68 GB; faster than v3 on English. **[L/T]**
- **Parakeet Unified EN 0.6B** (2026-04-07): 600M unified FastConformer-RNNT, offline + streaming 160 ms–2.08 s; NVIDIA Open Model License; English only; offline 5.91% on HF 8-set, streaming 6.52% @0.56 s, 8.44% @0.16 s; Handy en 3.99%, 25.3× GPU / 14.0× CPU on 4750U; 0.68 GB Q8; NeMo (reference), transcribe.cpp/Handy (GGUF), MLX conversions for the Parakeet family. (`https://huggingface.co/nvidia/parakeet-unified-en-0.6b`) **[V/T]**
- **Canary 1B v2 / Canary-Qwen 2.5B / Canary 180M Flash**: 25 European languages (transcribe+translate) / English (Qwen) / 4 languages; Canary-Qwen 2.5B English 5.63% (own) / 6.83% OAL Nov, CC-BY-4.0, Handy en 3.58%, 2.61 GB, 4.0× GPU/2.5× CPU; no Chinese. **[V/L/T]**
- **Nemotron Speech Streaming EN 0.6B**: English streaming, 80 ms–1.12 s chunks; 7.37% OAL / 6.43% Handy en; lowest measured end-of-speech latency in Pipecat's benchmark (median 221 ms, p95 238 ms — ahead of Deepgram Nova-3 247 ms and Soniox 249 ms); runs NeMo, NeMo-Speech.cpp (27 ms work per 160 ms chunk Q8_0 on CPU), sherpa-onnx int8; NVIDIA Open Model License. **[L/T/V]**
- **Nemotron 3.5 ASR Streaming 0.6B** (2026-06-04, OpenMDW-1.1): 40 locales, 19 transcription-ready + 13 broad-coverage + 8 adaptation-ready; **Mandarin is broad-coverage and scores 19.28% CER on FLEURS (1.12 s chunk), English 7.91% WER**, FLEURS avg 8.84%; streaming 80 ms–1.12 s; NeMo/NeMo-Speech.cpp/Transformers/sherpa-onnx (`https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b`). **[V]** Not competitive for zh accuracy.

### 2.3 Whisper family

- **OpenAI Whisper large-v3-turbo** (Oct 2024): 809M (decoder 32→4 layers), MIT (HF card; repo MIT; large-v3 HF card is Apache-2.0), 99 languages, not trained for translation; OpenAI warns of larger degradation on Thai and Cantonese; OAL 8.75%; Handy FLEURS en 4.38%, zh 8.50%; whisper.cpp q5_0 547 MiB, q8_0 834 MiB, fp16 1.5 GiB; faster-whisper supports turbo (1.3 s per minute audio, 1.9% WER on 120 LibriSpeech clips, RTX 4080 Laptop, 2026-12-23) (`https://huggingface.co/openai/whisper-large-v3-turbo`, `https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md`). **[L/T/V]**
- **Whisper large-v3** (2023): 1,550M; OAL 8.24%; Handy en 4.03%, zh 7.98%; q5_0 1.1 GiB; 99 languages; still strongest for broad language coverage, weakest of the "modern" set on accuracy/speed. **[L/T]**
- **Distil-Whisper large-v3.5**: 756M, English only, MIT; OAL ~7.55% (Nov board); faster-whisper/Transformers/ONNX; useful on CPU as an English-only small model. **[L/T]**
- **Breeze-ASR-25** (MediaTek): Whisper large-v3 fine-tune for Traditional Chinese (Taiwan) + code-switching; 1.5B, Apache-2.0; Handy en 4.14%, zh 8.10%; real zh-TW dictation 7.0% CER, best long-form (10.3% on 248 s) and good place names; outputs Arabic numerals, no punctuation; ~1.2 GB Q5_K_M (`https://models.handy.computer/languages/zh`, `https://aiview.tw/articles/handy-hex-dictation-zhtw-2026-11`). **[T/L]**
- **Whisper large-v3-turbo variants** (e.g. TheStage TheWhisper) are the only current Whisper successors; OpenAI has not released a new open checkpoint after turbo as of 2026-12-29 (search of OpenAI model releases found none; gpt-transcribe/gpt-live-transcribe are API-only). **[T/I]**

### 2.4 Mistral Voxtral

- **Open weights (Apache 2.0):** Voxtral Mini 3B / Small 24B (July 2025; 13 languages incl. Chinese; Handy en 3.89% Mini 3B at 1.1× GPU/0.6× CPU, 4.66 GB; Small 24B 3.55% en, 24 GB). Voxtral Mini 4B Realtime 2602 (2026-02-04; 13 languages; 80 ms–2.4 s delay; FLEURS avg 8.72% @480 ms, zh 10.45%, en 4.90%; OAL 9.59%; 16 GB GPU; vLLM/Transformers/realtime API; mlx-audio, C port). (`https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602`, Handy site). **[V/L/T]**
- **Voxtral 3 / 3.1** (2026-10-20 / 2026-12-21) are **API-only, no open weights** (model cards list "Premier", public preview). Mini Transcribe $0.0035/min, Small Transcribe $0.004/min, Realtime $0.008/min; 54 languages batch, 46 realtime; context-biasing supported; Realtime <500 ms (`https://docs.mistral.ai/resources/release-notes/2026-12-21-voxtral-3-1-audio-family`, `https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive`). **[V]**
- Verdict for local EN+ZH: open Voxtral is not competitive with Qwen3-ASR/Cohere 2 on zh (10.45% FLEURS) and heavy on CPU (0.6× realtime Mini 3B); API is a premium streaming option.

### 2.5 IBM Granite Speech

- **Granite Speech 4.1 2B** (2026-04-29, Apache 2.0): ASR for English, French, German, Spanish, Portuguese, Japanese; speech translation to/from English (incl. en→zh, but **not zh ASR**); dual-head CTC encoder + Granite LLM; keyword-list biasing; OAL 5.33% (Apr 2026); Handy en 4.14%, 2.38 GB (`https://huggingface.co/ibm-granite/granite-speech-4.1-2b`). **[V/T]**
- **Granite Speech 5.0 2B** (Oct 2026): ~2.3B, Apache 2.0, ASR same 6 languages (+ it/zh only as translation targets), OAL 6.59% (Nov board); **5.0 TurboCTC 470M** (English-only Aug 25, 2026; multilingual 7-language update Oct 21, 2026; English WER 5.51% vendor, Handy en 4.61% Apache / 4.30% non-commercial; 12,600 RTFx vendor H200; Handy 22.9× GPU/17.2× CPU; llama.cpp / mlx-audio / Transformers) (`https://huggingface.co/blog/ibm-granite/granite-speech-5-0-470m-turboctc`, `https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc`, `https://github.com/ibm-granite/granite-speech-models`). **[V/T]** Excluded from top 5 because Chinese is translation-only.

### 2.6 Moonshine (Moonshine AI / Useful Sensors)

- **Moonshine v2 streaming** (released Jan 2026; paper arXiv 2602.12241, 2026-02-12): tiny 34M / small 123M / medium 245M; sliding-window attention with ~80 ms lookahead, no 30 s padding; **MIT** (since 2026-08-24 all streaming models and English models; only legacy non-streaming non-English models remain under the non-commercial Moonshine Community License); English medium Handy FLEURS 7.87% (vendor 6.65% on older 8-set); **Mandarin tiny streaming 34M CER 16.1%** (vendor) / Handy tiny-zh 13.88%; CPU-fast (Handy 14.3× GPU/9.7× CPU medium; Raspberry Pi 5 802 ms medium/vendor). Runs via ONNX Runtime (own C++ library + Python/Swift/Android), sherpa-onnx (v1.12.28+). (`https://moonshine-voice.readthedocs.io/en/latest/models/available-models/`, `https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md`) **[V/T]** Good English edge/CPU option; Mandarin accuracy too low for dictation.

### 2.7 Chinese-first ecosystem

- **Fun-ASR-Nano-2512** (Alibaba Tongyi FunAudioLLM; Dec 2025): 800M; Chinese, English, Japanese; 7 Chinese dialect groups + 26 regional accents; native hotwords; lyrics/rap; Apache-2.0 tag on HF card, but maintainers state weights follow the **FunASR Model Open Source License v1.1** (commercial permitted with attribution; do not assume pure Apache-2.0) (`https://github.com/QwenAudio/Fun-ASR/issues/99`, 2026-04-24; `https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512`). Benchmarks (vendor): AISHELL-1 1.80, AISHELL-2 2.75, FLEURS-zh 2.56, WenetSpeech meeting/net 6.60/6.01, LibriSpeech clean/other 1.76/4.33, FLEURS-en 5.96; Handy FLEURS en 5.49, zh 8.59; real zh-TW 5.4% CER; collapses on long continuous audio (99% CER at 248 s; OK ≤60 s). Runs in sherpa-onnx, llama.cpp, transcribe.cpp (Handy). **[V/T]**
- **SenseVoiceSmall** (FunAudioLLM, July 2024): 234M, non-autoregressive, 5 languages (zh, yue, en, ja, ko) + emotion/event tags; vendor "70 ms for 10 s" (GPU); Handy FLEURS en 7.14%, zh 10.12%; real zh-TW 13.5%; sherpa-onnx int8/GGUF; **FunASR Model License v1.1** (commercial permitted with attribution per ModelScope card, but the model card was historically described as "reference/learning purposes"; get sign-off if redistributing) (`https://huggingface.co/FunAudioLLM/SenseVoiceSmall`, `https://modelscope.cn/models/iic/sensevoicesmall`). Older but very fast on CPU (35× OpenCaptions; 27.7×/19.7× Handy). **[V/T]**
- **GLM-ASR-Nano-2512** (Z.ai/Zhipu, 2025-12-09): 1.5B, MIT on HF (GitHub repo Apache-2.0), zh/en + strong Cantonese/dialects, low-volume robustness, 17 languages; vendor "avg error 4.10 vs Whisper 6.93" on Chinese benchmarks; no streaming; no sherpa/Handy support listed (Transformers/vLLM/MLX 4-bit community ~1.2 GB). (`https://github.com/zai-org/GLM-ASR`, `https://huggingface.co/zai-org/GLM-ASR-Nano-2512`) **[V]**
- **MiMo-V2.5-ASR** (Xiaomi, 8B, May 2026): see 2.1. **[V]**
- **Paraformer / SeACo-Paraformer** (2023/2024) and **FireRedASR** family: older/faster Chinese models still in sherpa-onnx/Handy; lower accuracy than Qwen/Fun-ASR-Nano on current dictation tests. Mentioned as legacy.

### 2.8 Others surveyed

- **Kyutai STT** (June 2025, CC-BY-4.0): `stt-1b-en_fr` (English/French, 0.5 s delay) and `stt-2.6b-en` (English, 2.5 s delay); no Chinese; not on current OAL; PyTorch/Rust/MLX; server-scale streaming (400 streams/H100 vendor). Not relevant to EN+ZH. **[V/T]**
- **Meta Omnilingual ASR** (2025-11-10, Apache 2.0): CTC 300M–7B (~96× realtime on GPU for 300M) and LLM 300M–7B (~1× realtime); 1,600+ languages; max 40 s; no streaming; strong breadth, not competitive for English/Mandarin precision (`https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition`, `https://github.com/facebookresearch/omnilingual-asr`). **[V]**
- **Gemma 4** (2026-04, Apache 2.0): E2B/E4B/12B accept audio natively; third-party OAL eval (2026-06-04) shows E4B mean 7.6% WER (LS clean 3.05%), AMI 18.95%, Earnings22 13.98%, 12B refusal rate 7.4% on audio; the author concludes "don't swap it in for a dedicated ASR model" (`https://twango.dev/writing/gemma4-asr-benchmark`). **[T]**
- **TranscribePsy2** (Tether/QVAC, 2026-12-10, Apache 2.0): 0.6B / 250M for 25 European languages, claims to beat Parakeet v3 on all 25 OAL tests; no Chinese; GGUF/NeMo (`https://huggingface.co/blog/qvac/transcribepsy2`). **[V]**
- **VoxNexus ASR en 24M / zh 28M** (2026-12-10): tiny on-device en/zh models, no published third-party benchmarks; not enough evidence to rank. **[V]**
- **Vosk, wav2vec2, SpeechBrain**: older; far higher error rates; excluded.

### 2.9 Model capability matrix (summary)

| Model (date) | Params / disk | EN | ZH | Streaming | Vocab bias | License | Local runtimes |
|---|---|---|---|---|---|---|---|
| Qwen3-ASR-1.7B (2026-01) | 2B / 2.2 GB Q8, 1.3 GB Q4 | 3.23% Handy, 6.15% OAL | FLEURS-zh 7.14% Handy, dictation 4.9% | vLLM only | prompt context (fragile) | Apache-2.0 | llama.cpp, transformers, vLLM, MLX, transcribe.cpp |
| Qwen3-ASR-0.6B (2026-01) | 0.78B / 0.79–0.85 GB Q8 | 4.23% Handy | 7.57% Handy, 6.3% dictation | vLLM only | prompt/hotwords (fragile) | Apache-2.0 | + sherpa-onnx int8 (hotwords, lang hint) |
| Cohere Transcribe 2 (2026-12) | 2B / 2.27 GB Q8, 2.4 GB MLX8, ~2.5 GB int8 ONNX | 4.97% OAL, 3.27% Handy rec | FLEURS-zh 6.83% vendor | No | **None** | Apache-2.0 | transformers≥5.27, vLLM, llama.cpp (GGUF), MLX, transcribe.cpp/CrispASR, ONNX Web |
| Cohere Transcribe 2 Nano (2026-12) | 0.45B / 473 MB Q8, 553 MB MLX8, 911 MB int8 ONNX | 5.77% OAL, 4.05% Handy rec | FLEURS-zh 8.83% vendor | No | **None** | Apache-2.0 | + sherpa-onnx (int8, from 2026-12-12) |
| TheWhisper large-v3-turbo (2026) | 0.8B / ~1.6 GB fp16 | OAL 5.65% | AISHELL-1 4.00% CER; FLEURS zh 4.53% | SDK streaming | keyword prompt (SDK) | CC-BY-4.0 | transformers, ONNX/CoreML/SDK; not whisper.cpp |
| Whisper large-v3-turbo (2024) | 0.8B / 547 MB q5, 834 MB q8 | 8.75% OAL, 4.38% Handy | 8.50% Handy | No | initial_prompt | MIT | whisper.cpp, faster-whisper, sherpa, MLX, ONNX, every runtime |
| Whisper large-v3 (2023) | 1.55B / 1.1 GB q5 | 8.24% OAL, 4.03% Handy | 7.98% Handy | No | initial_prompt | Apache-2.0 (HF) / MIT (repo) | same |
| Fun-ASR-Nano-2512 (2025-12) | 0.8B / 0.83 GB Q8 | 5.49% Handy, 5.96% Fleurs-en | 8.59% Handy, 5.4% dictation | tags list streaming; batch verified | **native hotwords** | FunASR Model License (Apache tag disputed) | sherpa-onnx, llama.cpp, transcribe.cpp |
| SenseVoiceSmall (2024-07) | 0.23B / 0.25 GB Q8 | 7.14% Handy | 10.12% Handy, 13.5% dictation | No | No | FunASR Model License | sherpa-onnx, GGUF/transcribe.cpp, ONNX |
| Breeze-ASR-25 | 1.5B / 1.2 GB Q5 | 4.14% Handy | 8.10% Handy, 7.0% zh-TW dictation | No | prompt (Whisper) | Apache-2.0 | Whisper-compatible runtimes |
| Parakeet Unified EN 0.6B (2026-04) | 0.6B / 0.68 GB Q8 | 3.99% Handy, 5.91% OAL (8-set) | — | 160 ms–2.08 s | No (sherpa hotwords possible) | NVIDIA Open Model License | NeMo, transcribe.cpp, sherpa-onnx, NeMo-Speech.cpp |
| Parakeet TDT 0.6B v3 (2025-08) | 0.6B / 0.68 GB Q8 | 4.83% Handy, 6.32–7.04% OAL | — | chunked (NeMo) | No | CC-BY-4.0 | NeMo, sherpa-onnx, NeMo-Speech.cpp, MLX |
| Granite Speech 4.1 / 5.0 (2026) | 2B / 2.4 GB | 4.14% Handy (4.1) | — (translation only) | No | keyword list | Apache-2.0 | transformers, vLLM, llama.cpp, MLX |
| Voxtral Mini 4B Realtime (2026-02) | 4.4B / 4.4 GB | 6.27% Handy | 10.41% Handy | 80 ms–2.4 s | context (API) / prompt | Apache-2.0 | vLLM, transformers, MLX, C port |
| Moonshine v2 streaming (2026-01) | 34/123/245M | 7.87% Handy medium | 13.88–17.79% Handy | 80 ms lookahead | No | MIT | ONNX/sherpa-onnx/transcribe.cpp |
| Nemotron 3.5 Transcribe (2026-10) | 30B A4B | 6.10% OAL | in 40-language set | No | prompt/adapt | OpenMDW-1.1 | vLLM/SGLang; datacenter |
| Nemotron 3.5 ASR Streaming (2026-06) | 0.6B / 0.70 GB | 7.90% Handy FLEURS / 7.91% vendor FLEURS | 18.87–19.28% CER | 80 ms–1.12 s | LangID prompt | OpenMDW-1.1 | NeMo, NeMo-Speech.cpp, sherpa-onnx |
| MiMo-V2.5-ASR (2026-05) | 8B | 5.73% vendor OAL subset | FLEURS-zh 2.41% vendor | — | — | MIT | transformers, MLX (community) |
| Gemma 4 E2B/E4B/12B (2026-04) | 2–31B | 7.6% mean third-party | not specialized | — | prompt | Apache-2.0 | transformers/vLLM/llama.cpp |

---

## 3. Local runtimes and quantization

| Runtime | Version/date read | What it runs for this use case | Notes |
|---|---|---|---|
| **whisper.cpp** | v1.9.6 (2026-11-23, ggml 1.0) | Whisper tiny–large-v3, large-v3-turbo, Distil-Whisper? (files listed: Whisper + turbo; distil via conversions) | Supports q5_0/q8_0: large-v3-turbo q5_0 547 MiB, q8_0 834 MiB, q5_1?; CPU/CUDA/Metal/Vulkan/OpenCL/HIP. **No Qwen3-ASR / Cohere / Parakeet / Fun-ASR**; TheWhisper not supported (issue #4263 open 2026-12-20). |
| **pywhispercpp** | project dep `>=1.2` | Whisper via whisper.cpp | Current speakinput wrapper; model list from pywhispercpp utils; auto-download. |
| **faster-whisper / CTranslate2** | faster-whisper 1.1.0+ / 1.2.1; CTranslate2 4.9.5 (2026-12-24) | Whisper incl. `large-v3-turbo`, Distil-Whisper v3.5; int8/float16, batched pipeline | CPU int8 strong; 1.9% WER, 1.3 s/min audio on RTX 4080 Laptop (2026-12-23, 120 LibriSpeech clips); batched 4× faster. CTranslate2 ≥4.6.3 no cuDNN needed. |
| **sherpa-onnx** | v2.0.4 (2026-12-09); CHANGELOG through 1.12.36 (pre-2.0 numbering?) | Qwen3-ASR 0.6B int8 (hotwords + language hint), Cohere Transcribe v1 2B int8, **Cohere 2 Nano int8 (merged 2026-12-11/12)**, Parakeet TDT v2/v3 int8, Nemotron streaming, Moonshine v2, Fun-ASR-Nano, SenseVoice, Whisper; VAD | Python API, CPU-first, int8 ONNX; C/C++/Rust/Go/Java/JS/Swift APIs. Cohere **2B** not exported yet (only Nano, script says larger model is different). |
| **llama.cpp** | b13151+; Cohere 2 support merged 2026-12-11 (#34034); b13560 sync 2026-12-21 | Qwen3-ASR 0.6B/1.7B GGUF (`ggml-org/Qwen3-ASR-*-GGUF`), Cohere Transcribe 2 and Nano GGUF (ggml-org), Voxtral Mini 3B GGUF, Granite Speech 5.0, Fun-ASR-Nano | `llama-server /v1/audio/transcriptions`; Cohere 2 in server handles one audio file at a time; 35 s/segment limits; community reports repetition loops on some speech for Cohere 2 in llama.cpp (Tomoru #276, 2026-12-25). Qwen3-ASR needs PR #32571 build; Qwen language field honored after PR #34309 (2026-12-10). |
| **MLX / mlx-audio** | mlx-audio 0.6.10 (2026-12-07) Cohere 2/Nano; 0.6.11 (2026-12-14) fixes; models page read 2026-12-29 | Cohere Transcribe 2/Nano (native, word alignment), Qwen3-ASR 0.6B/1.7B 8-bit, Parakeet, Whisper, Distil-Whisper, Voxtral, Granite Speech, MOSS-Transcribe, VibeVoice, MiMo-V2.5 | Apple Silicon; q-bits 4/8 local quantization; `mlx-audio` load/generate Python API. |
| **Transformers (PyTorch)** | transformers 5.x (Cohere 2 from 5.27.0; Voxtral Realtime 5.2.0; Nemotron 3.5 5.13.0; GraniteSpeech5 5.16.0) | Cohere 2/Nano, Qwen3-ASR, Granite, Parakeet, GLM-ASR, Voxtral Realtime/offline, Nemotron, VibeVoice, MiMo | Portable; not the fastest on CPU; needs Python 3.11+ for Cohere 2. |
| **vLLM** | supports Qwen3-ASR (streaming), Cohere 2, Voxtral Realtime (`/v1/realtime`), Granite, Nemotron | Throughput/serving; **required** for Qwen3-ASR streaming; Qwen streaming has no batching/timestamps | GPU servers only; not a desktop hotkey runtime. |
| **NeMo / NeMo-Speech.cpp** | NeMo; NeMo-Speech.cpp (C++ GGUF) | Parakeet TDT/Unified, Canary, Nemotron streaming | NeMo-Speech.cpp: Parakeet v3 Q8_0, Nemotron streaming Q8_0; CPU numbers vendor (27 ms work per 160 ms chunk Q8_0). |
| **transcribe.cpp / CrispASR** | Handy 0.9.8 (2026-10-03); transcribe.cpp catalog | Whisper, Parakeet, Cohere (v1 & 2), Qwen3-ASR, SenseVoice, Moonshine, Voxtral, Canary, Fun-ASR, Granite, GigaAM | GGUF/ggml; CPU/Metal/Vulkan/CUDA; behind Handy/Hex dictation apps; many model GGUFs hosted at `handy-computer`. |
| **ONNX Runtime / transformers.js** | — | Whisper, Parakeet, Moonshine v1, Granite, Cohere v1 + community Cohere 2 WebGPU, Voxtral Realtime | Browser/Node; Cohere 2 has community ONNX exports. |

Quantization observations:
- Whisper q5_0/q8_0 are mature; q5_0 halves disk vs fp16 with small degradation.
- Qwen3-ASR GGUF quantization loss is small on LibriSpeech-clean: Q8 1.62–1.65% vs BF16 1.62%; Q4_K_M 1.81% (`https://github.com/anomalyco/transcribe.cpp/blob/main/docs/models/qwen3-asr-1.7b.md`); Handy reports Q5_K_M is 69% of Q8 size with ~7% more errors overall (worst on Turkish). **[T]**
- Cohere 2 Nano has int8 ONNX (sherpa), Q8/Q4 GGUF, 8-bit MLX; 2B has Q8/Q4 GGUF and 8-bit MLX.
- int8 is the norm for Parakeet/Qwen/Cohere in sherpa-onnx; ARM NEON/x86 AVX2 speed varies with ONNX Runtime build.

---

## 4. Hosted STT APIs (late 2026, for an optional online mode)

All prices are list prices read from vendor pages or dated articles; check vendor page before budgeting. Vendor-reported accuracy vs leaderboard numbers differ.

| Provider / model | Released | Batch price | Live/stream price | Languages (EN/ZH) | Accuracy evidence | Latency evidence | Notes |
|---|---|---|---|---|---|---|---|
| **OpenAI gpt-transcribe** | current; replaces whisper-1/gpt-4o-* (shut down 2027-02-26) | $0.0045/min ≈ $0.27/hr | gpt-live-transcribe $0.017/min ≈ $1.02/hr | prompt + `keywords` + `languages`; en/zh supported | OAL 6.80% (FluidVox, Dec 17) | gpt-live: Pipecat/Cekura P50 final ~543 ms (Cekura Dec 1) | No free tier; 25 MB file cap; keywords can insert unspoken terms (AITamer) |
| **Google Gemini Transcribe 1 / Live 1** | 2026-12-10 | $1.25/1M audio in + $7.50/1M text out ≈ **$0.19/hr** (Google estimate) | Live 1: $2.50 + $15/1M ≈ $0.38/hr | 8-hour files; live 10-min sessions; en/zh | not on OAL at Dec 17; vendor FLEURS 6.5% (Gemini 3.5 Transcribe) | Google Chirp 3: 475 ms P50 final (Cekura) | free tier used to improve products; file & live separate models; 25 audio tok/s |
| **Deepgram Nova-3 / Flux** | Nova-3 current; Flux for turn detection | Nova-3 $0.0043–0.0048/min promo ≈ $0.26–0.29/hr (regular $0.0077); Flux EN $0.0065/min, multilingual $0.0078 | same streaming rates | Nova-3 55 langs; Flux multilingual 10; en/zh | not in OAL main table; Coval 30-day mean WER 5.3% (Nova 3), 6.6% (Flux) | Coval mean TTFS 80 ms (Nova 3), 103 ms (Flux); Flux end-of-turn ~260 ms p50 | add-ons keyterm/redaction/labels extra; $200 credit; $0.075/min voice-agent API |
| **AssemblyAI STT-3.7** | 2026-11-17 | $0.21/hr | realtime $0.30/hr; agent $0.45/hr; **Dictation API $0.62/hr** | 32 langs incl. en, Mandarin, Cantonese; Universal-2 99 langs $0.15/hr | OAL 5.41% (FluidVox Dec 17) | Cekura: Universal-3.6 Pro Realtime P50 final 91 ms | native code-switching; contextual prompting; dictation endpoint with LLM cleanup |
| **ElevenLabs Scribe v3 / Live** | 2026-11-10 | $0.20/hr | $0.22/hr | 90+ langs incl. en/zh | OAL Scribe v2 5.93% (Dec 17); v3 vendor "27% fewer errors than v2"; third-party AA-WER 1.95% batch | Cekura: v3 Live P50 final 57 ms, WER 1.89% | keyterm prompting add-on $0.05/hr batch/$0.08 realtime; up to 32 speakers; price cut 2026-11-17 |
| **Mistral Voxtral Transcribe 3.1** | 2026-12-21 | Mini $0.0035/min ≈ $0.21/hr; Small $0.004/min ≈ $0.24/hr | Realtime $0.008/min ≈ $0.48/hr | 54 langs batch, 46 realtime; en/zh | Small 4.1% FLEURS (45 langs, vendor); Realtime 6.4% @480 ms (vendor) | Realtime <500 ms (vendor); API median 525 ms final (Pipecat via Micdrop) | public preview; no open weights; context-biasing |
| **Microsoft MAI-Transcribe-2.5** | 2026-12-03 | $0.10/hr | MAI Realtime 1 preview $0.01/min + tokens (2026-11-17) | 65 langs; en/zh | FLEURS 64-lang 4.5% (vendor); DAI-21 7.45%; vendor says English 3.01% vs Scribe v2 2.75% | vendor: 1 hr audio < 6 s; model inference | 10,000-term keyword biasing; diarization; word timestamps |
| **Cohere Transcribe 2** | 2026-12-07 | OpenRouter $0.000025/s ≈ $0.09/hr (2B), $0.00000833/s ≈ $0.03/hr (Nano); Cohere API trial free/rate-limited (20 req/min, 1000/mo); Model Vault H100 $6.25/hr | no streaming API | 14 langs; en/zh | see §2.1 | not published | no prompt/keywords |
| **Alibaba Qwen3-ASR-Flash** | 2025-09 (snapshots through 2026-02) | $0.000032–0.000035/s ≈ $0.12/hr (intl); CNY ¥0.00022/s | streaming supported via DashScope | 30 langs + zh dialects | Qwen's own benchmarks | not published | DashScope; Qwen-Audio-3.1-ASR (2026-09-23) is newer API-only family (59 langs + 8 dialects as of 2026-11-26), $0.15/1M input tokens |
| **Xiaomi MiMo-V2.5-ASR API** | 2026-07 | $0.074/hr | streaming listed | zh/en/dialects | vendor only | — | open weights also exist (8B) |
| **Groq Whisper large-v3-turbo** | — | $0.04/hr (large-v3 $0.111/hr) | — | Whisper 99 | Whisper model only | — | secondary source (Poixe, 2026-12-26); useful as cheap Whisper endpoint |
| **Soniox STT-RT v5 / async** | — | async ~$0.10/hr | ~$0.12/hr | — | Cekura WER 3.02% | Cekura P50 final 38 ms | secondary sources |
| **Speechmatics Melia 1** | — | $0.24/hr | $0.40/hr | — | Cekura WER 2.97% | Cekura P50 final 147 ms | secondary; $100 credit |
| **AWS Transcribe / Azure standard / Google Chirp 3** | — | $0.36/hr / $0.18 batch / $0.96/hr | $0.60 / $1.00 / $0.96 | broad | Chirp 3 WER 2.76% (Cekura) | Chirp 3 P50 final 475 ms | legacy cloud options |

Caveats on latency: latency metrics differ by definition (first partial vs time to final segment vs end-of-turn vs end-of-speech). Cekura's table (2026-12-01, `https://www.cekura.ai/blogs/real-time-transcription-api`) measures its own benchmark; Pipecat's (via Micdrop 2026-12-08) times end-of-speech→final transcript. Neither is a dictation-specific benchmark for 2 s utterances. Vendor "under 500 ms" claims are not directly comparable.

For a privacy-first local dictation app, the online option only matters as an opt-in fallback. Evidence-wise, **MAI-Transcribe-2.5 ($0.10/hr, 65 langs, 10k keywords)** and **Gemini Transcribe 1 (~$0.19/hr)** are the cheapest credible high-accuracy options; **ElevenLabs Scribe v3** and **Deepgram Nova-3/Flux** lead on measured latency; **OpenAI gpt-transcribe** is the most expensive per hour of the major batch APIs ($0.27/hr) and ranks below several open models on OAL (6.80%).

---

## 5. Fit to speakinput (short, local, EN+ZH, Linux + macOS, Python)

### 5.1 Hard constraints and what each top model does to them

| Requirement (from project) | Qwen3-ASR | Cohere Transcribe 2/Nano | TheWhisper | Whisper turbo | Fun-ASR-Nano |
|---|---|---|---|---|---|
| English accuracy | Best in Handy dictation (3.23%); OAL 6.15% | Best OAL open (4.97%); Handy rec 3.27% | OAL 5.65% | 8.75% OAL | 5.49% Handy, weaker EN |
| Mandarin accuracy | Best independent dictation (4.9% CER); Handy FLEURS 7.14 | Vendor FLEURS zh 6.83% (2B); independent zh dictation only for v1 (9.6%) | AISHELL-1 4.00% CER; no independent dictation | 9.1% dictation; 8.50% FLEURS | 5.4% dictation; 8.59% FLEURS |
| Short-clip latency | LLM decode; 0.6B fast, 1.7B slower; 4060 Ti: 0.6B ~240 ms per 26 s clip (Vulkan) | Very fast (RTFx 8,718 2B / 20,472 Nano OAL); Handy 30 s wait 3.2 s/1.0 s on iGPU | ~Whisper turbo speed; 10–30 s windows reduce padding; needs PyTorch/ONNX | Fast with turbo, but 30 s padding on CPU | Very fast (0.27 s per 27 s clip RTX 3090); flops light |
| Vocabulary bias (current `initial_prompt`) | Prompt context works but can leak/hallucinate; sherpa hotwords workaround | **Not supported** | Keyword prompting in SDK; stock prompt conditioning | `initial_prompt` supported | **True hotwords** (weighted) |
| Silence/non-speech | Some hallucination risk with prompt; LLM may echo prompt | HushBench 0.00% non-speech output (2B) / 0.61% Nano — best in class | Unknown independently; Whisper-derived hallucination risk | Known hallucination on silence (8 flagged tails/617 in zh test) | Short clips fine; long audio loops |
| License for app distribution | Apache-2.0 | Apache-2.0 | CC-BY-4.0 (attribution) | MIT | FunASR Model License (commercial w/ attribution; tag disputed) |
| Python integration today | llama.cpp GGUF, MLX, transformers, vLLM, transcribe.cpp, sherpa-onnx (0.6B) | llama.cpp GGUF, MLX, transformers≥5.27, sherpa-onnx (Nano), ONNX Web | transformers/PyTorch only; no whisper.cpp | whisper.cpp (current engine), faster-whisper | sherpa-onnx, llama.cpp, transcribe.cpp |
| macOS Apple Silicon | MLX 8-bit; llama.cpp Metal; sherpa CPU | MLX 8-bit (native); llama.cpp Metal | CoreML/ANE via TheStage SDK; PyTorch MPS via transformers | whisper.cpp Metal / CoreML; faster-whisper CPU | transcribe.cpp Metal; sherpa CPU |
| Linux RTX 4060 Ti | llama.cpp/Vulkan/CUDA, vLLM, sherpa (CPU) | llama.cpp/Vulkan/CUDA, vLLM, sherpa (Nano) | transformers CUDA; TheStage engine | whisper.cpp CUDA/Vulkan (already) | transcribe.cpp Vulkan |
| Multi-profile use (EN model ≠ ZH model) | Same model handles both; 0.6B could be ZH profile while another model handles EN | Same model; Nano/2B | Same model | Same model | Could be ZH-only profile alongside EN model |

### 5.2 Ranked shortlist with reasoning

**1. Qwen3-ASR-1.7B (primary), Qwen3-ASR-0.6B (light/CPU)** — **[I]** ranks first because it is the only model that is top-tier in *both* independent English and Mandarin dictation measurements, is Apache-2.0, and has multiple mature 2026 Python-accessible runtimes.
- Evidence: Handy en 3.23% (best of 57), zh FLEURS 7.14% (best of 20), recommendations pick as the "accurate" EN+ZH model (`https://models.handy.computer/languages/en`, `/languages/zh`, `/recommendations`, read 2026-12-29) **[T]**. 617-clip zh-TW dictation 4.9% CER (1.7B) / 6.3% (0.6B), 0.38/0.27 s per ~27 s clip on RTX 3090 (`https://aiview.tw/articles/handy-hex-dictation-zhtw-2026-11`) **[T]**. OAL 6.15% **[L]**. Official zh/dialect benchmarks (AISHELL-2 2.71, WenetSpeech 4.97/5.88, FLEURS-zh 2.41, CV-zh 5.35, 22 dialects) **[V]**. 0.6B int8 on RTX 4060 Ti: ~240 ms per clip, 6–11× on CPU **[T]**.
- Fit: llama.cpp GGUF (0.6B/1.7B; Q4–Q8), MLX 8-bit, sherpa-onnx 0.6B int8 with hotwords + per-stream language hint, transformers, vLLM for streaming. Profiles can pin `en`/`zh`, avoiding language-ID cost.
- Risks to verify: prompt/hotword leakage on silence (issue #186) — test with speakinput's `initial_prompt` bank; long audio degrades past ~3 min (irrelevant for push-to-talk); 1.7B on CPU may be too slow for a snappy feel (use 0.6B on CPU or GPU).
- Migration note: requires a new engine path (e.g., llama.cpp/transcribe.cpp or sherpa-onnx); not whisper.cpp.

**2. Cohere Transcribe 2 (2B), with 2 Nano as the laptop/CPU variant** — **[I]** ranks second: best verified English accuracy and a credible Mandarin score, plus the best non-speech silence behaviour (important for PTT), but it cannot replace `initial_prompt` vocabulary bias and its short-clip language auto-detection is a known weak point.
- Evidence: OAL 4.97% (open #1, 5th overall), FLEURS 14-lang 2.99%, FLEURS zh 6.83% CER, HushBench 0.00% (2B) (`https://huggingface.co/CohereLabs/cohere-transcribe-2.0`, 2026-12-29) **[V/L]**. Handy EN+ZH pick (2B 7.63% worst-language, 3.2 s GPU wait; Nano 10.04% worst-language, 1.6 s CPU wait; 3.27%/4.05% English) **[T]**. No native streaming; no prompt/keywords; auto language detection under 4 s is less accurate — pass explicit language (`language="en"` / `"zh"`), which speakinput already does. **[V]**
- Fit: Apache 2.0; llama.cpp (GGUF), MLX, transformers 5.27+, sherpa-onnx Nano int8, transcribe.cpp/CrispASR. 2B Q8 2.27 GB, Nano Q8 473 MB; Nano int8 911 MB.
- Risks: independent Mandarin dictation evidence is for v1 only (v2 vendor claims improvements; v2 Nano beats v1 across 14 languages on FLEURS); llama.cpp port reported occasional repetition loops on some speech (third party, 2026-12-25); no vocabulary bias is a product regression unless handled externally (e.g., post-correction or a different model for the vocabulary-heavy profile).

**3. TheWhisper large-v3-turbo (TheStage AI)** — **[I]** ranks third: the largest accuracy improvement available while keeping Whisper's architecture, prompt-style biasing, and 99-language-style coverage (39 in metadata); cost is a new runtime path and a non-MIT licence.
- Evidence: OAL v1.18.2 (2026-12-09) English 5.65% (vs 8.75% turbo), 7 public sets 4.96%, multilingual 4.31%, AISHELL-1 zh CER 4.00% (vs 6.15%), FLEURS zh 4.53% on OAL normalizer (`https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo`) **[V/L]**. 809M, 10–30 s windows (cuts padding for short clips), keyword prompting via SDK, Apple ANE path (16.7× realtime, 96 MB) **[V]**.
- Fit: CC-BY-4.0; Transformers gives plain PyTorch/ONNX (CPU/GPU/MPS) without a token; TheStage engines/SDK for speed; **not in whisper.cpp** (`https://github.com/ggml-org/whisper.cpp/issues/4263`, 2026-12-20).
- Risks: no independent dictation benchmark; Chinese real-dictation numbers not independently measured (AISHELL/FLEURS suggest good, but below Qwen's measured zh dictation); CC-BY attribution; less mature tooling.

**4. Whisper large-v3-turbo (OpenAI) via existing whisper.cpp / pywhispercpp** — **[I]** ranks fourth: zero integration risk and keeps `initial_prompt` + 99-language breadth; but it is no longer near the accuracy frontier, particularly in Chinese.
- Evidence: whisper.cpp v1.9.6 supports `large-v3-turbo` (q5_0 547 MiB, q8_0 834 MiB) (`https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md`) **[V]**; OAL 8.75%, Handy en 4.38%, zh 8.50%; real zh-TW dictation 9.1% CER with 8 hallucinated tails; `faster-whisper` 1.9% WER on LibriSpeech, 1.3 s/min RTX 4080 Laptop (2026-12-23) **[T]**.
- Fit: literally a config change (`model = "large-v3-turbo"`, `language = "en"`/`"zh"`), and `faster-whisper` engine already exists for CPU int8. Good fallback if new engines are unacceptable.
- Note: much of the "Whisper turbo" gain over `small` in speakinput's current setup is still large; but if the goal is "smarter/more accurate", this alone is incremental.

**5. Fun-ASR-Nano-2512 (Chinese profile specialist)** — **[I]** ranks fifth: the best lightweight Chinese model with native hotword support and proven fast CPU/GPU behaviour; useful as the `zh` profile's model in a two-model setup.
- Evidence: Handy FLEURS zh 8.59% (en 5.49%); real zh-TW dictation 5.4% CER (2nd behind Qwen 1.7B), 0.27 s per 27 s clip on RTX 3090, 10.7× GPU / 7.9× CPU on 4750U, 0.83 GB Q8 (`https://models.handy.computer/languages/zh`, `https://aiview.tw/articles/handy-hex-dictation-zhtw-2026-11`) **[T]**; vendor AISHELL-1 1.80 / AISHELL-2 2.75 / FLEURS-zh 2.56 / WenetSpeech 6.60/6.01, 7 dialects + 26 accents, hotwords **[V]**.
- Fit: sherpa-onnx, llama.cpp, transcribe.cpp; hotwords are a real decoder feature, closer to `initial_prompt` than Qwen's system prompt.
- Risks: licence ambiguity (card says Apache-2.0; maintainers say FunASR Model License, commercial with attribution); long audio >60–90 s repetition; no punctuation/digits in some outputs; English weaker — pair with Qwen/Cohere/Parakeet for the English profile.

### 5.3 Honorable mentions (and why not top 5)

- **Parakeet Unified EN 0.6B** — best English-only pick: Handy en 3.99%, 25.3× GPU / 14.0× CPU (4750U), 5.91% OAL, 160 ms streaming, NVIDIA Open Model License, 0.68 GB. Not in top 5 only because it has **no Mandarin**. Strong candidate for the `en` profile in a two-model setup if speed matters more than Qwen's English 3.23%.
- **Parakeet TDT 0.6B v3** — fast, 25 European languages, no zh; 4.83% Handy en; CC-BY-4.0; sherpa-onnx/NeMo/MLX.
- **Breeze-ASR-25** — best long-form / Traditional Chinese / Taiwan place names (7.0% CER zh-TW, 10.3% on 248 s), Apache-2.0, 1.5B; no punctuation and digit formatting costs; niche.
- **Whisper large-v3** — 7.98% Handy zh, 4.03% en; still 99 languages; 1.1 GB q5; slower than turbo.
- **Distil-Whisper large-v3.5** — English-only 756M, ~7.55% OAL; efficient CPU English.
- **GLM-ASR-Nano-2512** — 1.5B MIT, strong zh/Cantonese/quiet speech; no streaming, thinner runtime support (Transformers/MLX, not Handy/sherpa).
- **MiMo-V2.5-ASR** — 8B MIT, best vendor Chinese benchmarks (AISHELL-2 2.52, FLEURS-zh 2.41) and code-switch; too large for a laptop hotkey app; API $0.074/hr is cheap.
- **SenseVoiceSmall** — 234M, 5 languages, extremely fast CPU (35×); older (2024), 10–13% CER, custom licence; good for low-power or as VAD/emotion sidecar.
- **Moonshine v2 streaming** — MIT, 34–245M, CPU/edge, English medium 7.87% Handy; Mandarin 13.9–17.8% CER; choose only for English edge/low-latency.
- **Voxtral Mini 3B / Realtime 4B** — Apache 2.0, 13 languages incl. zh; English good (3.89%/6.27% Handy), zh ~10.4%; Realtime needs 16 GB GPU; open Mini is 0.6× CPU on 4750U. Voxtral 3/3.1 is API-only.
- **Granite Speech 4.1 2B / 5.0 2B / 5.0-TurboCTC 470M** — strong English (4.14% Handy 4.1; 4.61% TurboCTC), keyword biasing, llama.cpp/MLX; **no Chinese ASR** (translation target only).
- **Canary-Qwen 2.5B / Canary 1B v2** — English/European, CC-BY-4.0; no zh.
- **Nemotron 3.5 Transcribe (30B A4B)** — open English/multilingual SOTA on the OAL (6.10%/4.69%) but 30B, offline, datacenter GPU; not local.
- **Nemotron Speech Streaming EN 0.6B** — lowest measured streaming latency for English (221 ms end-of-speech, Pipecat); no zh (Nemotron 3.5 ASR Streaming zh is 19% CER — too poor).
- **Kyutai STT** — 2025, en/fr only, streaming; CC-BY-4.0; no zh.
- **Meta Omnilingual ASR** — 1,600+ languages, Apache-2.0, no streaming, slow LLM variants, no en/zh advantage.
- **VibeVoice-ASR-Streaming 1.5B/7B** — MIT, 10 langs incl. zh, hotwords, streaming with speaker labels; Sep 2026, no independent results; speaker attribution adds latency; interesting for meeting capture, not PTT dictation.
- **Gemma 4 (E2B/E4B/12B)** — Apache 2.0, audio input, but third-party ASR benchmark shows 7.6% mean WER and poor performance on AMI/Earnings; not a dedicated ASR replacement.
- **TranscribePsy2 0.6B** — Dec 2026, Apache 2.0, 25 European languages; no Chinese; claims to beat Parakeet v3.
- **Whisper medium / small / base / tiny** — what speakinput has today; superseded for accuracy (Handy zh: medium 13.13%, small 23.06%, base 36.21%, tiny 41.91%; en: medium 4.64%, small 6.51%, base 7.60%, tiny 10.72%). Large-v3-turbo is the only Whisper size worth moving to for accuracy.

---

## 6. Observed vs inferred

**Observed (read directly in cited primary/third-party sources):**
- Model release dates, parameter counts, licenses, language lists, quantization sizes, runtime support (cited above).
- OAL snapshots and Handy/aiview/speakmore/Vocco measurements as quoted.
- Cohere 2 limitations (no prompt, no streaming, short-clip auto-detect caveat), Qwen issue #186, TheWhisper/whisper.cpp issue #4263, Cohere 2 llama.cpp merge date and sherpa-onnx Nano support date.
- speakinput's current architecture (engine list, profiles, initial_prompt, 16 kHz path).

**Inferred (my judgement from the evidence):**
- The top-5 ordering for this specific app. It weights (a) both-language independent dictation accuracy over OAL English, (b) preserving vocabulary bias, (c) Python feasibility on Linux + macOS, (d) short-utterance latency, (e) license. A reader who weights English-only accuracy or minimal code change differently could swap #1/#2 or promote #4.
- That Cohere 2's Mandarin dictation accuracy is probably close to Qwen's but slightly behind, based on v1 zh-TW results and vendor v2 claims. **This is not established** — no independent zh v2 dictation run was found.
- That TheWhisper's Chinese accuracy exceeds Whisper turbo but likely trails Qwen/Fun-ASR on short Mandarin dictation; its AISHELL/FLEURS cancellation is strong but no independent dictation test exists.
- That Qwen's prompt leakage can be mitigated by not passing a prompt (or using sherpa-onnx hotwords cautiously); the efficacy/side-effects of sherpa-onnx hotwords on this model are not measured here.
- Handy/aiview measurements will not transfer exactly to speakinput's mic, accent, utterance length (2–5 s), and hardware; they are the closest available proxies.

**Not established / open:**
- No independent side-by-side of **Cohere Transcribe 2 (2B/Nano) vs Qwen3-ASR-1.7B on short (2–5 s) real EN and ZH dictation clips**.
- No published RTX 4060 Ti timings for Cohere 2, TheWhisper, Qwen 1.7B, or Fun-ASR-Nano (only Qwen 0.6B / SenseVoice on 4060 Ti, and 3090 for others).
- Cohere 2 long-form/repetition behavior in llama.cpp on short dictation clips is not quantified; one third-party port reports repeat loops (2026-12-25).
- Exact Cohere 2 FLEURS per-language zh numbers in the tech report table image were not machine-read; the 6.83%/8.83% come from vendor blog/secondary summary.
- Whether Qwen3-ASR will be superseded by an open Qwen-Audio-3.1-ASR checkpoint; as of 2026-12-29 Qwen-Audio-3.1-ASR is API-only (59 languages/8 dialects).
- Gemma 4 narrow audio-ASR benchmarks are third-party only; no Google ASR leaderboard numbers.
- The "yoob ASR Pro v1" cloud API at OAL #1 (4.47%) is little-documented; not evaluated.

---

## 7. Recommendation (what the evidence supports)

1. **Do not treat Whisper large-v3-turbo as the end state.** It is the right immediate config-only step if you want a safe improvement today (existing pywhispercpp path, q5_0/q8_0 models, keeps initial_prompt), but on independent dictation data it trails Qwen3-ASR and Cohere Transcribe 2 on both English and (especially) Mandarin.
2. **The evidence best supports making Qwen3-ASR the default target for the combined EN+ZH requirement**, with Cohere Transcribe 2 (2B for accuracy, Nano for CPU/light) as the English-leaning alternative and Fun-ASR-Nano as a Chinese-profile specialist with real hotword support. These three all run locally with Python via llama.cpp/GGUF, sherpa-onnx (Qwen 0.6B, Cohere Nano, Fun-ASR) or MLX, and are Apache-2.0 / (Fun-ASR: custom, commercial with attribution).
3. **If keeping one model for both profiles and preserving `initial_prompt` is a product requirement**, the choices are: Qwen3-ASR (prompt supported but leakage risk; needs testing), TheWhisper (Whisper-compatible prompt/keyword path but new runtime), or Whisper large-v3-turbo (safe, lower accuracy). Cohere 2 cannot satisfy vocabulary bias without an external mechanism.
4. **Do not choose Parakeet Unified / Parakeet TDT v3 / Canary / Granite / Moonshine for Mandarin.** They are good English/European/local-fast options only, and can serve as the `en` profile model in a two-model setup if you accept two model files loaded.
5. **Before committing, run a small bake-off on speakinput's own audio** (2–5 s utterances, your mic/accents, ~50–100 clips EN + ZH, with and without the vocabulary prompt): Whisper large-v3-turbo (current engine), Qwen3-ASR-0.6B/1.7B (llama.cpp or sherpa-onnx), Cohere Transcribe 2 / Nano (llama.cpp/MLX/sherpa), TheWhisper (transformers), Fun-ASR-Nano (sherpa-onnx). Measure CER/WER, p50/p95 time-to-text on the RTX 4060 Ti and the Mac, prompt-leakage on silence/short clips, and memory. That measurement is what would resolve the open questions above; the public benchmarks settle the shortlist, not the final pick.

---

## 8. References (all read 2026-12-28/29 unless noted)

**Leaderboards / third-party benchmarks**
- Hugging Face Open ASR Leaderboard — https://huggingface.co/spaces/hf-audio/open_asr_leaderboard (v1.19.1 dated 2026-12-15; read via snapshots below)
- FluidVox, "Best Speech to Text Models in 2026, Compared", 2026-12-17 — https://www.fluidvox.com/blog/best-speech-to-text-model
- Micdrop, "Best Open Source Speech to Text Models in 2026: 10 Ranked", updated 2026-12-08 — https://micdrop.dev/blog/top-open-source-speech-to-text-models
- Northflank, "Best open source speech-to-text (STT) model in 2026 (with benchmarks)", 2026-10-15 — https://northflank.com/blog/best-open-source-speech-to-text-stt-model-in-2026-benchmarks
- Amical, "Best Speech-to-Text Model for Dictation (2026)", 2026-10-29 — https://amical.ai/blog/best-speech-recognition-models-2026
- Handy model benchmarks (languages en/zh, recommendations) — https://models.handy.computer/languages/en, https://models.handy.computer/languages/zh, https://models.handy.computer/recommendations (read 2026-12-29)
- Handy docs, "Models" — https://handy.computer/docs/models.html
- AI 新視界, "離線聽寫工具 Handy 與 Hex 實測：11 個中文語音模型在台灣口音的錯誤率…", 2026-11-02 — https://aiview.tw/articles/handy-hex-dictation-zhtw-2026-11
- speakmore benchmark results, 2026-10-16/17 — https://github.com/zephyr4123/speakmore/blob/main/bench/results/asr-round1-2026-10-16.md and https://github.com/zephyr4123/speakmore/blob/main/bench/results/asr-windows-2026-10-17.md
- Vocco ASR benchmark — https://github.com/leemingynng-create/vocco-asr-benchmark
- OpenCaptions, "Speech model benchmarks" — https://docs.opencaptions.app/project/speech-model-benchmarks
- Cekura, "Real-Time Transcription APIs: 12 Ranked by Measured Latency", 2026-12-01 — https://www.cekura.ai/blogs/real-time-transcription-api
- Coval Deepgram benchmarks (Dec 2026) — https://benchmarks.coval.ai/providers/deepgram

**Model cards / papers / repos**
- Cohere Transcribe 2 — https://huggingface.co/CohereLabs/cohere-transcribe-2.0 ; blog https://cohere.com/blog/transcribe-2 (2026-12-07) ; tech report https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07 ; docs https://docs.cohere.com/docs/transcribe ; Nano card https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- Qwen3-ASR-1.7B — https://huggingface.co/Qwen/Qwen3-ASR-1.7B ; report https://arxiv.org/html/2601.21337v2 (2026-01-29/30) ; Transformers docs https://huggingface.co/docs/transformers/en/model_doc/qwen3_asr ; GitHub https://github.com/QwenLM/Qwen3-ASR ; issue #186 https://github.com/QwenLM/Qwen3-ASR/issues/186 ; GGUF https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF
- TheWhisper — https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo ; vendor blog 2026-12-03 https://app.thestage.ai/blog/TheWhisper:-%231-Open-Multilingual-Model-Open-ASR-Leaderboard?id=30 ; repo https://github.com/TheStageAI/TheWhisper
- Parakeet TDT 0.6B v3 — https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 ; Parakeet Unified EN — https://huggingface.co/nvidia/parakeet-unified-en-0.6b ; Nemotron 3.5 ASR Streaming — https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b ; Nemotron 3.5 Transcribe (via Micdrop/Northflank) — https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8
- Granite Speech 4.1 2B — https://huggingface.co/ibm-granite/granite-speech-4.1-2b ; Granite 5.0 TurboCTC blog — https://huggingface.co/blog/ibm-granite/granite-speech-5-0-470m-turboctc ; card — https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc ; repo table — https://github.com/ibm-granite/granite-speech-models
- Whisper large-v3-turbo — https://huggingface.co/openai/whisper-large-v3-turbo ; release discussion https://github.com/openai/whisper/discussions/2363 ; whisper.cpp models https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md ; release v1.9.6 https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6 ; issue #4263 https://github.com/ggml-org/whisper.cpp/issues/4263
- Voxtral Realtime 4B — https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602 ; Voxtral 3.1 release notes — https://docs.mistral.ai/resources/release-notes/2026-12-21-voxtral-3-1-audio-family ; Voxtral Transcribe 3 deep dive — https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive
- Moonshine — https://github.com/moonshine-ai/moonshine ; available models https://moonshine-voice.readthedocs.io/en/latest/models/available-models/ ; license https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md ; paper https://arxiv.org/abs/2602.12241
- SenseVoice — https://huggingface.co/FunAudioLLM/SenseVoiceSmall ; release scope https://github.com/QwenAudio/SenseVoice/releases/tag/v1.0.0 ; ModelScope card https://modelscope.cn/models/iic/sensevoicesmall
- Fun-ASR-Nano — https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512 ; README https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512/blob/main/README.md ; licence issue https://github.com/QwenAudio/Fun-ASR/issues/99 ; release https://github.com/QwenAudio/Fun-ASR/releases/tag/v1.0.0
- GLM-ASR-Nano-2512 — https://github.com/zai-org/GLM-ASR ; https://huggingface.co/zai-org/GLM-ASR-Nano-2512
- MiMo-V2.5-ASR — https://huggingface.co/XiaomiMiMo/MiMo-V2.5-ASR ; blog https://mimo.xiaomi.com/mimo-v2-5-asr ; API https://mimo.mi.com/models/en-US/mimo-v2.5-asr
- VibeVoice-ASR-Streaming — https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B ; report arXiv 2609.02812
- Meta Omnilingual ASR — https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition ; https://github.com/facebookresearch/omnilingual-asr
- Gemma 4 — https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4 ; audio docs https://gemma.ai/get-started/capabilities/audio ; third-party ASR bench https://twango.dev/writing/gemma4-asr-benchmark
- Kyutai STT — https://github.com/kyutai-labs/delayed-streams-modeling (via Micdrop)
- TranscribePsy2 — https://huggingface.co/blog/qvac/transcribepsy2 (2026-12-10)

**Runtimes**
- whisper.cpp releases — https://github.com/ggml-org/whisper.cpp/releases
- faster-whisper releases — https://github.com/SYSTRAN/faster-whisper/releases
- sherpa-onnx CHANGELOG — https://github.com/k2-fsa/sherpa-onnx/blob/master/CHANGELOG.md ; Cohere v2 docs https://k2-fsa.github.io/sherpa/onnx/cohere_transcribe/v2.html ; Qwen3-ASR docs https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/pretrained.html ; PR #4481 https://github.com/k2-fsa/sherpa-onnx/pull/4481 ; PR #3399 https://github.com/k2-fsa/sherpa-onnx/pull/3399
- llama.cpp multimodal docs — https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md ; Earshot Cohere benchmark note 2026-12-13 https://github.com/tapresle/Earshot-Notes/blob/main/docs/benchmarks/20261213-cohere-transcribe.md ; llama.cpp PR #34034 referenced in https://github.com/tapresle/Earshot-Notes/issues/282
- mlx-audio models — https://blaizzy.github.io/mlx-audio/models/stt ; Cohere 2 PR https://github.com/Neywa-Labs/mlx-audio/pull/1281
- transcribe.cpp Qwen3-ASR model doc — https://github.com/anomalyco/transcribe.cpp/blob/main/docs/models/qwen3-asr-1.7b.md

**Hosted API pricing/docs**
- OpenAI pricing — https://developers.openai.com/api/docs/pricing ; gpt-transcribe https://developers.openai.com/api/docs/models/gpt-transcribe ; gpt-live-transcribe https://developers.openai.com/api/docs/models/gpt-live-transcribe
- Google Gemini Transcribe 1 — https://aistudio.google.com/docs/models/gemini-transcribe-1 ; pricing https://aistudio.google.com/docs/pricing
- Deepgram pricing — https://deepgram.com/pricing ; Flux quickstart https://developers.deepgram.com/docs/flux/quickstart
- AssemblyAI pricing — https://www.assemblyai.com/pricing ; STT-3.7 https://www.assemblyai.com/blog/introducing-assemblyai-stt-3-7
- ElevenLabs API pricing — https://elevenlabs.io/pricing/api ; Scribe v3 (2026-11-10) https://elevenlabs.io/blog/scribe-v3
- Microsoft MAI Transcribe 2.5 — https://microsoft.ai/news/mai-transcribe-2-5 (2026-12-03)
- Cohere OpenRouter pricing — https://cohere.com/blog/transcribe-2
- Alibaba Qwen-ASR API — https://www.alibabacloud.com/help/en/model-studio/qwen-asr-api-reference (updated 2026-12-11) ; Qwen-Audio-3.1 blog https://qwenaudio.github.io/en/blog/qwen-audio-3-1 (2026-09-23)
- Xiaomi MiMo API — https://mimo.mi.com/models/en-US/mimo-v2.5-asr
- Poixe AI, "Cheapest speech-to-text API in December 2026" (2026-12-26) — https://poixeai.github.io/blog/posts/en/cheapest-speech-to-text-api-2026
