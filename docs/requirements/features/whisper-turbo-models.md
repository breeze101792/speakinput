# Feature — Whisper `large-v3-turbo` models

**Status:** design. **Requirements:** REQ-STT-004/005/007/035/036/037.

## What changes for the user

Add to the model catalog (config validation, `-m/--model`, `-L/--list-models`,
README/model table):

| Model name | Engine | Size (source: HF metadata in research report) | Languages |
|---|---|---|---|
| `large-v3-turbo` | `whispercpp`, `faster_whisper` | GGML q5_0 547 MiB / q8_0 834 MiB; full ~1.62 GB | multilingual (en, zh, 99 langs) |
| `large-v3-turbo-q5_0` | `whispercpp` only | ~574 MB | multilingual |
| `large-v3-turbo-q8_0` | `whispercpp` only | ~874 MB | multilingual |

- `whispercpp` downloads via pywhispercpp (`AVAILABLE_MODELS` includes
  `large-v3-turbo`, `large-v3-turbo-q5_0`, `large-v3-turbo-q8_0` in the
  installed pywhispercpp `constants.py:40-42`).
- `faster_whisper` accepts only `large-v3-turbo`; the ggml quantization
  suffixes are not CTranslate2 models, so validation rejects them.
- All turbo names are multilingual: `language = "zh"` and `"auto"` are
  accepted (`_ENGLISH_ONLY_MODELS` no longer applies to them).
- Prompt, continuity hints, `beam_size`, GPU selection and `zh_conversion`
  behave exactly as for `small`/`medium`/`large-v3`.

## Evidence

- OpenAI `large-v3-turbo` (809M decoder-4): OAL v1.18.2 8.75 %, Handy
  FLEURS en 4.38 % / zh 8.50 %; a real accuracy step over `small`/`medium`
  and much faster than `large-v3`; no code change needed in pywhispercpp.
- TheWhisper large-v3-turbo variant is better on paper (OAL 5.65 %) but
  has no whisper.cpp support → out of scope.
- Not the accuracy answer vs Qwen3-ASR; kept as the Whisper path and as the
  default fallback target.

## Acceptance summary

- Existing configs unchanged (REQ-STT-009).
- `-m large-v3-turbo-q5_0` downloads into pywhispercpp's existing cache and
  overrides only the primary profile (REQ-STT-037).
- `faster_whisper` + `-q5_0` rejected with exit 1 (REQ-STT-005).
