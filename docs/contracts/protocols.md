# Contracts — Protocols

**IF-0005** Qwen3-ASR model download and archive (outbound HTTPS, external
artifact). **IF-0006** sherpa-onnx Qwen3-ASR runtime call sequence (external
library API).

## IF-0005 — Model download protocol (outbound only)

- Method: HTTPS `GET` on the pinned URL (IF-0002), no credentials, no
  cookies/tokens. Redirects allowed only to `https://` hosts in
  `_DOWNLOAD_HOSTS = {github.com, objects.githubusercontent.com,
  release-assets.githubusercontent.com}` (the pinned asset redirects to
  `release-assets.githubusercontent.com`; verified 2026-12-29). A redirect
  to any other scheme/host aborts with `ModelDownloadError`.
- Socket timeout: 30 s per operation (stall detection); total transfer
  unbounded.
- Stream chunk size: 1 MiB; hash with SHA-256 while streaming.
- Verify before extract: byte count == `spec.size` AND digest ==
  `spec.sha256` (case-insensitive hex).
- Archive format: bzip2 tar (`.tar.bz2`) whose root contains one directory
  with `conv_frontend.onnx`, `encoder.int8.onnx`, `decoder.int8.onnx`,
  `tokenizer/{vocab.json,merges.txt,tokenizer_config.json}` (plus README,
  `test_wavs/`). Directory name is not trusted/assumed; find by content.
- Extraction safety: accept only regular files and directories; reject
  absolute paths, `..` components, symlinks, hardlinks, devices/FIFOs.
  Reject any resolved member path outside the staging root.
- State machine:

```
ABSENT --download--> .part (hashed) --verify--> staging --extract/find--> staged dir
  |                     | fail                    | fail                        |
  |                     v                         v                             |
  +<--------- cleanup (.part, staging removed) <-+                             |
                                                                               v
                                                   final dir (atomic rename) --> COMPLETE
COMPLETE --required file missing/empty--> rename aside --> staged download --> new COMPLETE
```

- Concurrency: serialized by the CLI single-instance lock held from before
  config load through startup. No separate download lock.
- Failure modes and outcomes:

| Failure | Outcome |
|---|---|
| DNS/TLS/HTTP/network/read timeout | `ModelDownloadError`, `.part` removed |
| Disk full during download/extract | `ModelDownloadError`, staging/.part removed |
| Wrong byte size or SHA-256 | `ModelDownloadError` with expected/actual digest, `.part` removed |
| Unsafe tar member | `ModelDownloadError`, staging removed |
| Required file absent after extract | `ModelDownloadError`, staging removed |
| Cache not writable | `ModelDownloadError` naming path (unless COMPLETE already) |
| Existing final incomplete and rename fails | `ModelDownloadError`, old dir left as found/aside path reported |

## IF-0006 — sherpa-onnx Qwen3-ASR runtime call

Source: k2-fsa/sherpa-onnx v2.0.4
`sherpa-onnx/python/sherpa_onnx/offline_recognizer.py`
(`OfflineRecognizer.from_qwen3_asr`) and
`python-api-examples/offline-qwen3-asr-decode-files.py`.

Construction:

```
OfflineRecognizer.from_qwen3_asr(
    conv_frontend=<dir>/conv_frontend.onnx,
    encoder=<dir>/encoder.int8.onnx,
    decoder=<dir>/decoder.int8.onnx,
    tokenizer=<dir>/tokenizer,
    num_threads=<threads>,
    sample_rate=16000,
    feature_dim=128,
    decoding_method="greedy_search",
    debug=False,
    provider="cpu",
    max_total_len=512,          # factory default (KV limit of the export)
    max_new_tokens=128,         # design constant (_SHERPA_MAX_NEW_TOKENS)
    temperature=1e-6,
    top_p=0.8,
    seed=42,
)
```

Per utterance:

```
stream = recognizer.create_stream()
if language in ("en", "zh"):
    stream.set_option("language", {"en": "English", "zh": "Chinese"}[language])
stream.accept_waveform(sample_rate, audio_float32_mono)
recognizer.decode_stream(stream)
text = stream.result.text.strip()
```

- `language` values are the capitalized English names accepted by the Qwen
  system prompt (example script help: "Korean, Chinese, English").
- `accept_waveform` resamples from `sample_rate` to 16 kHz internally
  (sherpa docs output shows `in_sample_rate: 44100 output_sample_rate:
  16000`); 16 kHz input is the expected common path.
- `max_total_len=512` caps prompt + audio + generated tokens. When audio
  placeholders exceed the remaining budget sherpa truncates audio silently
  and stops generation at the limit (`offline-recognizer-qwen3-asr-impl.cc`
  truncation/`max_new_tokens` paths). The engine therefore slices audio
  into consecutive ≤15 s units (`_SHERPA_SLICE_SECONDS`, ≈195 audio tokens
  at ≈13 tokens/s) and decodes each in its own stream with the same
  language; texts are joined in order with one space.
- No `hotwords` passed; factory default `""`.
- The library does not download models; it takes local paths only.
