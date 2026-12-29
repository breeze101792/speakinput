# ADR-0004 — Per-call language override; cache key `(model_ref, beam_size)`

**Status:** accepted (design).

## Decision

1. Extend the `Transcriber` protocol:
   `transcribe(audio, sample_rate, initial_prompt=None, language=None)`.
   `language=None` means the constructor's language; otherwise the call
   uses the override string `"auto" | "en" | "zh"`. Each engine normalizes
   `"auto"` to its own sentinel (`None` to pywhispercpp/faster-whisper
   libraries; no option for sherpa; system locale for Apple) and passes the
   value explicitly on every call (pywhispercpp mutates its persistent
   model params per call, so a stale value must not leak). Engines implement
   it at their natural per-call boundary: pywhispercpp
   `transcribe(language=)`, faster-whisper `transcribe(language=)`, Apple
   recognition request locale, sherpa `stream.set_option("language", …)`.
2. `App._transcribe_with_recovery` always passes
   `language=profile.language` (the string; never `None`).
3. Transcriber cache key is `(str(model_ref), beam_size)` **only for
   `whispercpp`** (beam strategy fixed at construction); for
   `faster_whisper`, `apple`, `sherpa_onnx` the key is `(str(model_ref),)`.
   `language` is never part of the key.

## Why

- Qwen3-ASR sets language per stream, and its typical usage in this app is
  EN + ZH profiles sharing one ~0.8 GB model. Keying the cache by
  `(model, language)` would load two copies; third-party CPU peak RSS for
  one Qwen 0.6B instance is reported at 2.5–4.0 GB (`speakmore`,
  2026-10-17), so doubling it is not acceptable (the exact in-app RSS is
  unmeasured; T-0036 records it).
- Existing code already had this latent bug: `_build_transcribers` caches
  by model path only, so two profiles sharing `small` with different
  languages both used the first profile's constructor language
  (`app.py:575-623`; `Transcriber` binds language in the constructor).
- All engine APIs already accept language per call, so the protocol
  change is small and does not break callers that omit the argument.
- `beam_size` controls sampling strategy at pywhispercpp construction
  time (`transcriber.py:233-247`), so it must stay in the key there only;
  the other engines either pass beam per call or ignore it, and keeping it
  out avoids duplicate Qwen/Apple model instances for no output change.

## Alternatives rejected

- Cache key including language: doubles model memory for the default
  two-profile config.
- Separate transcriber per profile: same memory cost.
- Passing language via a request dataclass: more churn than three keyword
  arguments and breaks many tests asserting `transcribe` kwargs.

## Consequences

- Existing engines' `transcribe` signatures gain the optional parameter;
  `--diagnose` and `transcribe(zeros, 16000)` keep working.
- `AppleSpeechTranscriber` gains per-call locale support (small change in
  its request setup).
- On reload, `App._reload_transcriber` replaces every key pointing at the
  old instance, so sharing survives recovery.
