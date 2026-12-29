"""Speech-to-text abstraction with a whisper.cpp (pywhispercpp) implementation.

GPU acceleration
----------------

Whisper can run on CPU or on a GPU-backed whisper.cpp build. The
*build* time choice decides which backend (CUDA / Vulkan / Metal /
OpenCL / HIP) is available — the *runtime* only has to opt in via
`context_params={"use_gpu": True, ...}`. There is no app-level
backend selection: the wheel is built against one backend and that
is the only one it can use.

Detection at startup: `_probe_gpu_backend()` reads the symbols
embedded in the loaded `libwhisper.so` and reports the first GPU
backend it finds (priority order: cuda > vulkan > metal > hip >
opencl). If none is present, the wheel is CPU-only and we log a
one-line hint to the README's "GPU acceleration" section.

To enable GPU on Linux:

    # NVIDIA (primary — fastest on the user's RTX 4060 Ti)
    sudo pacman -S cuda
    GGML_CUDA=1 pip install --force-reinstall --no-cache \\
        git+https://github.com/absadiki/pywhispercpp

    # Vulkan (any vendor — works on AMD, Intel, ARM, NVIDIA)
    sudo pacman -S vulkan-icd-loader nvidia-utils   # or vulkan-radeon / vulkan-intel
    GGML_VULKAN=1 pip install --force-reinstall --no-cache \\
        git+https://github.com/absadiki/pywhispercpp

The startup banner shows which backend is active, so you can tell
at a glance whether the rebuild succeeded.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from speakinput.languages import (
    apple_locale,
    sherpa_language,
    whisper_language,
)
from speakinput.models import (
    QWEN3_ASR_REQUIRED_FILES,
    ensure_model,
    resolve_for_language,
    whisper_fallback_model,
)

try:
    from pywhispercpp.model import Model as _WhisperModel
except ImportError:  # pragma: no cover - exercised only when missing
    _WhisperModel = None

# --- sherpa-onnx Qwen3-ASR constants --------------------------------------

_SHERPA_MAX_NEW_TOKENS = 128
_SHERPA_MAX_TOTAL_LEN = 512
_SHERPA_FEATURE_DIM = 128
_SHERPA_SAMPLE_RATE = 16000
_SHERPA_SLICE_SECONDS = 15
_SHERPA_DEFAULT_THREADS_CAP = 4


# --- GPU backend probe ----------------------------------------------------
#
# whisper.cpp embeds the names of its enabled backends as strings in the
# shipped `libwhisper.{so,dylib,dll}`. We scan for those strings instead
# of asking pywhispercpp (which exposes `use_gpu=True` as a single flag
# without telling you *which* backend is live). The probe is cached at
# module load — the loaded lib never changes for the lifetime of the
# process.

# Priority order: CUDA first (the user is on NVIDIA today and CUDA is
# the fastest on NVIDIA), then Vulkan (universal), then Metal (macOS),
# then HIP (AMD ROCm — less common, listed for completeness), then
# OpenCL (legacy fallback for hardware without Vulkan).
_GPU_BACKEND_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cuda", ("ggml-cuda", "ggml_cuda", "cublas")),
    ("vulkan", ("ggml-vulkan", "ggml_vulkan")),
    ("metal", ("ggml-metal", "ggml_metal", "coreml")),
    ("hip", ("ggml-hip", "ggml_hip", "rocm")),
    ("opencl", ("ggml-opencl", "ggml_opencl")),
)

_LIB_NAMES = ("libwhisper.so", "libwhisper.dylib", "whisper.dll")


def _locate_libwhisper() -> Path | None:
    """Return the path of the loaded whisper.cpp shared library, if findable."""
    try:
        import _pywhispercpp  # noqa: F401  (must be importable for any of this to work)
    except ImportError:
        return None
    # The .so / .dylib / .dl sits next to the extension module.
    for name in _LIB_NAMES:
        candidate = Path(_pywhispercpp.__file__).parent / name
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=1)
def _probe_gpu_backend() -> str | None:
    """Return the first GPU backend present in the loaded lib, or None for CPU.

    Order: cuda > vulkan > metal > hip > opencl. The result is cached
    so the file scan happens at most once per process.
    """
    lib = _locate_libwhisper()
    if lib is None:
        return None
    try:
        # Don't load the whole file into a Python str (it can be tens of MB);
        # `errors='replace'` keeps us safe for any non-UTF-8 bytes.
        with lib.open("rb") as f:
            blob = f.read()
    except OSError:
        return None
    haystack = blob.decode("utf-8", errors="replace")
    for name, markers in _GPU_BACKEND_MARKERS:
        if any(marker in haystack for marker in markers):
            return name
    return None


def _resolve_context_params(
    use_gpu: bool | None,
    gpu_device: int,
) -> dict[str, Any]:
    """Pick the right `context_params` dict for the user's intent + the loaded lib.

    `use_gpu=None` means "auto": enable GPU if a backend is present,
    else stay on CPU. `use_gpu=True` is the same but with a warning
    if no backend is present (so the user knows the install was a
    no-op). `use_gpu=False` is explicit CPU.
    """
    if use_gpu is False:
        return {}

    backend = _probe_gpu_backend()
    if backend is None:
        if use_gpu is True:
            print(
                "[transcribe] warning: use_gpu=true but no GPU backend found "
                "in the loaded pywhispercpp wheel — falling back to CPU. "
                "See README → 'GPU acceleration' for the rebuild command.",
                file=sys.stderr,
                flush=True,
            )
        return {}

    # GPU is available. `flash_attn` is supported on CUDA and Vulkan
    # builds; harmless on others (whisper.cpp ignores it if the
    # backend doesn't have a flash-attn path).
    return {
        "use_gpu": True,
        "gpu_device": gpu_device,
        "flash_attn": True,
    }


def _gpu_summary(use_gpu: bool | None, gpu_device: int) -> str:
    """One-line description of the chosen backend, for the startup banner."""
    if use_gpu is False:
        return "cpu (forced off)"
    backend = _probe_gpu_backend()
    if backend is None:
        return "cpu (wheel is CPU-only — see README → 'GPU acceleration')"
    params = _resolve_context_params(use_gpu, gpu_device)
    extras = []
    if params.get("flash_attn"):
        extras.append("flash_attn=on")
    extras_str = ", ".join(extras)
    if extras_str:
        return f"{backend} (GPU {gpu_device}, {extras_str})"
    return f"{backend} (GPU {gpu_device})"


def _normalize_language(language: str | None) -> str | None:
    return whisper_language(language)


class Transcriber(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> str: ...


class TranscriberError(RuntimeError):
    pass


class WhisperCppTranscriber:
    """Wraps pywhispercpp.Model with our config defaults.

    ENGINE_NAME identifies the effective engine for the startup banner.

    The model is loaded eagerly in the constructor. The caller is expected to
    have already ensured the model file exists on disk (via
    `speakinput.models.ensure_model`) — passing a bare name still works for
    the v1 convenience path where pywhispercpp will auto-download on Model()
    init, but the recommended flow is the explicit bootstrap step.

    GPU use is controlled by the `use_gpu` kwarg:
    - `None` (default) — auto-detect: enable GPU if the wheel has a
      GPU backend, else stay on CPU.
    - `True` — force GPU on. If the wheel is CPU-only, log a warning
      and fall back to CPU (don't crash; the user will see the
      warning in stderr).
    - `False` — force CPU.
    """

    ENGINE_NAME = "whispercpp"

    def __init__(
        self,
        model: str | Path = "small",
        language: str = "auto",
        beam_size: int = 1,
        translate: bool = False,
        initial_prompt: str = "",
        *,
        use_gpu: bool | None = None,
        gpu_device: int = 0,
        n_threads: int = 0,
    ) -> None:
        if _WhisperModel is None:
            raise TranscriberError(
                "pywhispercpp is not installed. Install with `pip install pywhispercpp`."
            )
        if gpu_device < 0:
            raise TranscriberError(
                f"gpu_device must be >= 0, got {gpu_device}"
            )
        if n_threads < 0:
            raise TranscriberError(
                f"n_threads must be >= 0 (0 = auto), got {n_threads}"
            )
        self._model_path = str(model)
        # pywhispercpp uses `language=None` to enable per-utterance language
        # identification. The config "auto" maps to that here.
        self._language = None if language in (None, "", "auto") else language
        # pywhispercpp uses sampling strategy (0=greedy, 1=beam_search) set at
        # construction time. For v1 we always use greedy; the config field is
        # preserved for v2 when beam_search params will be wired in.
        self._beam_size = beam_size
        self._translate = translate
        # Whisper's initial_prompt is a lexical prior — tokenized once and
        # used to bias the decoder at the start of every transcription. Empty
        # string means "no prompt" (the whisper.cpp default behavior).
        self._initial_prompt = initial_prompt or None
        # params_sampling_strategy: 0 = GREEDY, 1 = BEAM_SEARCH
        strategy = 1 if self._beam_size and self._beam_size > 1 else 0
        context_params = _resolve_context_params(use_gpu, gpu_device)
        # n_threads=0 → use pywhispercpp's default (min(4, cores)).
        # n_threads>0 → forward the user's choice.
        model_kwargs: dict[str, Any] = dict(
            params_sampling_strategy=strategy,
            print_progress=False,
            print_realtime=False,
            print_timestamps=False,
        )
        if context_params:
            model_kwargs["context_params"] = context_params
        if n_threads > 0:
            model_kwargs["n_threads"] = n_threads
        self._model = _WhisperModel(  # type: ignore[call-arg]
            self._model_path,
            **model_kwargs,
        )

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> str:
        if audio.size == 0:
            return ""
        # pywhispercpp expects a 1-D float32 array already at the model's
        # native rate (16 kHz for whisper). `sample_rate` is accepted for
        # interface parity with future Transcriber implementations.
        del sample_rate
        # Per-call `initial_prompt` overrides the instance default. The
        # caller (App) builds a layered prompt: configured lexical bias
        # + across-press hint (if recent) + within-press chunk text.
        # `None` means "use whatever the constructor set"; `""` is
        # treated like `None` (whisper.cpp's "no prompt" sentinel).
        if initial_prompt is None:
            effective_prompt = self._initial_prompt
        elif not initial_prompt:
            effective_prompt = None
        else:
            effective_prompt = initial_prompt
        # Per-call language overrides the constructor default; "auto"
        # normalizes to None (per-utterance language identification).
        effective_language = (
            self._language
            if language is None
            else _normalize_language(language)
        )
        segments = self._model.transcribe(  # type: ignore[attr-defined]
            audio,
            language=effective_language,
            translate=self._translate,
            initial_prompt=effective_prompt,
        )
        # pywhispercpp can return the same segment multiple times when
        # whisper's temperature fallback chain re-samples the same low-
        # confidence region. Real speech segments are unique; collapsing
        # consecutive identical segments removes the duplicates without
        # affecting correct output. Whisper also emits a `[BLANK_AUDIO]`
        # marker for non-speech regions; drop it.
        _NO_SPEECH_MARKERS = ("[BLANK_AUDIO]",)
        seen: list[str] = []
        for seg in segments:
            text = getattr(seg, "text", "").strip()
            if not text or text in _NO_SPEECH_MARKERS:
                continue
            if seen and seen[-1] == text:
                continue
            seen.append(text)
        return " ".join(seen).strip()


class FasterWhisperTranscriber:
    """Wraps faster-whisper (CTranslate2) for GPU-accelerated inference.

    faster-whisper is an alternative backend that uses CTranslate2
    for inference. It's typically faster than whisper.cpp on NVIDIA
    GPUs and supports int8 quantization for CPU. The model is
    downloaded from Hugging Face on first use (same models as
    openai/whisper).

    OS support: Linux (NVIDIA, AMD, Intel), macOS (Intel), Windows.
    Not recommended on Apple Silicon — use the apple or whispercpp
    engine there.

    The model is loaded eagerly in the constructor. The caller is
    expected to have already ensured the model file is available
    (faster-whisper downloads from HF on first use, similar to
    pywhispercpp).
    """

    ENGINE_NAME = "faster_whisper"

    def __init__(
        self,
        model: str | Path = "small",
        language: str = "auto",
        beam_size: int = 1,
        translate: bool = False,
        initial_prompt: str = "",
        *,
        use_gpu: bool | None = None,
        gpu_device: int = 0,
        n_threads: int = 0,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscriberError(
                "faster_whisper is not installed. Install with "
                "`pip install faster-whisper`."
            ) from exc
        self._model_name = str(model)
        self._language = None if language in (None, "", "auto") else language
        self._beam_size = beam_size
        self._translate = translate
        self._initial_prompt = initial_prompt or None
        # CTranslate2 device selection: "cuda" for NVIDIA GPU, "cpu" otherwise.
        # compute_type: "int8" for CPU, "float16" for GPU.
        backend = _probe_gpu_backend()
        if use_gpu is False:
            device = "cpu"
            compute_type = "int8"
        elif backend == "cuda" and (use_gpu is None or use_gpu is True):
            device = "cuda"
            compute_type = "float16"
        else:
            device = "cpu"
            compute_type = "int8"
        if use_gpu is True and backend is None:
            print(
                "[transcribe] warning: use_gpu=true but no GPU backend found "
                "— faster_whisper falling back to CPU.",
                file=sys.stderr,
                flush=True,
            )
        model_kwargs: dict[str, Any] = dict(
            device=device,
            compute_type=compute_type,
        )
        if n_threads > 0:
            model_kwargs["cpu_threads"] = n_threads
        self._model = WhisperModel(self._model_name, **model_kwargs)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> str:
        if audio.size == 0:
            return ""
        del sample_rate
        if initial_prompt is None:
            effective_prompt = self._initial_prompt
        elif not initial_prompt:
            effective_prompt = None
        else:
            effective_prompt = initial_prompt
        effective_language = (
            self._language
            if language is None
            else _normalize_language(language)
        )
        segments, _info = self._model.transcribe(
            audio,
            language=effective_language,
            beam_size=self._beam_size,
            initial_prompt=effective_prompt,
        )
        texts: list[str] = []
        for seg in segments:
            text = getattr(seg, "text", "").strip()
            if not text or text in ("[BLANK_AUDIO]",):
                continue
            if texts and texts[-1] == text:
                continue
            texts.append(text)
        return " ".join(texts).strip()


class AppleSpeechTranscriber:
    """Wraps Apple's SFSpeechRecognizer for on-device transcription.

    Available on macOS 13+ (Ventura) with Apple Silicon or Intel.
    Uses the OS's built-in speech recognition — no model download
    needed, lowest latency on Apple hardware, and respects the
    system's language settings. Falls back to whispercpp if the
    framework isn't available (pre-Ventura, non-macOS).

    This engine is special: it doesn't use whisper models at all.
    The `model` and `initial_prompt` config fields are ignored.
    Language is mapped from the profile's language setting to a
    BCP-47 locale code.
    """

    ENGINE_NAME = "apple"

    def __init__(
        self,
        model: str | Path = "small",
        language: str = "auto",
        beam_size: int = 1,
        translate: bool = False,
        initial_prompt: str = "",
        *,
        use_gpu: bool | None = None,
        gpu_device: int = 0,
        n_threads: int = 0,
    ) -> None:
        if sys.platform != "darwin":
            raise TranscriberError(
                "Apple Speech engine is only available on macOS."
            )
        try:
            import Speech  # noqa: F401
            from Speech import SFSpeechRecognizer
        except ImportError as exc:
            raise TranscriberError(
                "pyobjc-framework-Speech is not installed. Install with "
                "`pip install pyobjc-framework-Speech`. Requires macOS 13+."
            ) from exc
        if not SFSpeechRecognizer.isAvailable():
            raise TranscriberError(
                "SFSpeechRecognizer is not available on this system. "
                "Requires macOS 13+ and speech recognition enabled in "
                "System Settings → Keyboard → Dictation."
            )
        self._language = apple_locale(language)
        self._recognizer = SFSpeechRecognizer.alloc().init()
        del model, beam_size, translate, initial_prompt, use_gpu, gpu_device, n_threads

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> str:
        del initial_prompt
        if audio.size == 0:
            return ""
        locale = self._language if language is None else apple_locale(language)
        # Apple's SFSpeechRecognizer works with audio files, not raw
        # numpy arrays. We write the audio to a temporary WAV file,
        # then feed it to the recognizer. This adds ~50ms of I/O
        # overhead per transcription, which is negligible compared to
        # the recognition time.
        import tempfile
        import wave

        from Foundation import NSURL

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        try:
            with wave.open(tmp_path, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes((audio * 32767).astype(np.int16).tobytes())
            url = NSURL.fileURLWithPath_(tmp_path)
            try:
                from Speech import SFSpeechURLRecognitionRequest

                request = SFSpeechURLRecognitionRequest.alloc().initWithURL_(url)
                if locale:
                    from Locale import NSLocale

                    request.setLocale_(NSLocale.localeWithLocaleIdentifier_(locale))
            except ImportError:
                return ""
            # SFSpeechRecognizer is async; we need to wait for the
            # result. Use a semaphore to block until the callback fires.
            import threading

            done = threading.Event()
            result_text: list[str] = []

            def _handler(recognition_result, error):
                if error:
                    done.set()
                    return
                if recognition_result and recognition_result.isFinal():
                    result_text.append(
                        recognition_result.bestTranscription().formattedString()
                    )
                done.set()

            self._recognizer.recognitionTaskWithRequest_resultHandler_(
                request, _handler
            )
            done.wait(timeout=30.0)
            return " ".join(result_text).strip()
        finally:
            import os

            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _sherpa_language_option(language: str | None) -> str | None:
    return sherpa_language(language)


class SherpaOnnxTranscriber:
    """Wraps sherpa-onnx Qwen3-ASR (offline) for one model directory.

    CPU only in this release (the PyPI wheel is CPU-only). `initial_prompt`,
    `beam_size`, `translate`, and `gpu_device` are ignored. Language is
    applied per call via the stream option; audio longer than
    `_SHERPA_SLICE_SECONDS` is split into consecutive slices so the export's
    KV budget cannot silently truncate a long press.
    """

    ENGINE_NAME = "sherpa_onnx"

    def __init__(
        self,
        model: str | Path = "",
        language: str = "auto",
        beam_size: int = 1,
        translate: bool = False,
        initial_prompt: str = "",
        *,
        use_gpu: bool | None = None,
        gpu_device: int = 0,
        n_threads: int = 0,
    ) -> None:
        del beam_size, translate, initial_prompt, gpu_device
        if n_threads < 0:
            raise TranscriberError(f"n_threads must be >= 0 (0 = auto), got {n_threads}")
        model_dir = Path(model)
        if not model_dir.is_dir():
            raise TranscriberError(f"sherpa_onnx model directory not found: {model_dir}")
        missing = [
            rel
            for rel in QWEN3_ASR_REQUIRED_FILES
            if not (model_dir / rel).is_file()
            or (model_dir / rel).stat().st_size <= 0
        ]
        if missing:
            raise TranscriberError(
                f"sherpa_onnx model directory incomplete ({model_dir}): "
                f"missing or empty {', '.join(missing)}"
            )
        try:
            import sherpa_onnx
        except Exception as exc:  # broken native wheel raises OSError/RuntimeError
            raise TranscriberError(
                "sherpa_onnx is not installed. Install with `pip install sherpa-onnx`."
            ) from exc
        factory = getattr(
            getattr(sherpa_onnx, "OfflineRecognizer", None),
            "from_qwen3_asr",
            None,
        )
        if factory is None:
            raise TranscriberError(
                "installed sherpa_onnx has no Qwen3-ASR support (need >=2.0.4)."
            )
        if use_gpu is True:
            print(
                "[transcribe] warning: sherpa_onnx runs CPU-only "
                "(PyPI wheel is CPU-only); ignoring use_gpu",
                file=sys.stderr,
                flush=True,
            )
        self._language = _sherpa_language_option(language)
        threads = (
            n_threads
            if n_threads > 0
            else min(_SHERPA_DEFAULT_THREADS_CAP, os.cpu_count() or 1)
        )
        try:
            self._recognizer = factory(
                conv_frontend=str(model_dir / "conv_frontend.onnx"),
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.int8.onnx"),
                tokenizer=str(model_dir / "tokenizer"),
                num_threads=threads,
                sample_rate=_SHERPA_SAMPLE_RATE,
                feature_dim=_SHERPA_FEATURE_DIM,
                decoding_method="greedy_search",
                debug=False,
                provider="cpu",
                max_total_len=_SHERPA_MAX_TOTAL_LEN,
                max_new_tokens=_SHERPA_MAX_NEW_TOKENS,
                temperature=1e-6,
                top_p=0.8,
                seed=42,
            )
        except Exception as exc:
            raise TranscriberError(
                f"failed to initialise sherpa_onnx Qwen3-ASR: {exc}"
            ) from exc

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        initial_prompt: str | None = None,
        language: str | None = None,
    ) -> str:
        del initial_prompt
        if audio.size == 0:
            return ""
        lang = (
            self._language
            if language is None
            else _sherpa_language_option(language)
        )
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        slice_len = _SHERPA_SLICE_SECONDS * max(1, sample_rate)
        parts: list[str] = []
        for start in range(0, samples.size, slice_len):
            chunk = samples[start : start + slice_len]
            stream = self._recognizer.create_stream()
            if lang:
                stream.set_option("language", lang)
            stream.accept_waveform(sample_rate, chunk)
            self._recognizer.decode_stream(stream)
            text = (getattr(stream.result, "text", "") or "").strip()
            if text:
                parts.append(text)
        return " ".join(parts)


def engine_available(engine: str) -> tuple[bool, str | None]:
    """Return (usable, reason) without raising for any import/load failure."""
    try:
        if engine == "whispercpp":
            try:
                from pywhispercpp.model import Model as _M  # noqa: F401
            except ImportError:
                return False, "pywhispercpp is not installed"
            return True, None
        if engine == "faster_whisper":
            try:
                from faster_whisper import WhisperModel as _M  # noqa: F401
            except ImportError:
                return False, "faster_whisper is not installed"
            return True, None
        if engine == "apple":
            if sys.platform != "darwin":
                return False, "only available on macOS"
            from Speech import SFSpeechRecognizer
            if not SFSpeechRecognizer.isAvailable():
                return False, "SFSpeechRecognizer is not available on this system"
            return True, None
        if engine == "sherpa_onnx":
            try:
                import sherpa_onnx
            except Exception:
                return False, "sherpa_onnx is not installed"
            factory = getattr(
                getattr(sherpa_onnx, "OfflineRecognizer", None),
                "from_qwen3_asr",
                None,
            )
            if factory is None:
                return (
                    False,
                    "installed sherpa_onnx has no Qwen3-ASR support (need >=2.0.4)",
                )
            return True, None
    except Exception as exc:
        return False, str(exc) or exc.__class__.__name__
    return False, f"unknown engine {engine!r}"


# --- engine registry -------------------------------------------------------
#
# The registry maps engine name -> transcriber class. The factory
# `create_transcriber` tries the requested engine first, then falls
# back to whispercpp (the always-available default) if the engine's
# package isn't installed or the constructor raises. This keeps the
# app running even when an optional engine is misconfigured.

_ENGINE_REGISTRY: dict[str, type] = {}


def _register_engine(name: str, cls: type) -> None:
    _ENGINE_REGISTRY[name] = cls


_register_engine("whispercpp", WhisperCppTranscriber)
_register_engine("faster_whisper", FasterWhisperTranscriber)
_register_engine("apple", AppleSpeechTranscriber)
_register_engine("sherpa_onnx", SherpaOnnxTranscriber)


def create_transcriber(
    engine: str,
    model: str | Path = "small",
    language: str = "auto",
    beam_size: int = 1,
    translate: bool = False,
    initial_prompt: str = "",
    *,
    use_gpu: bool | None = None,
    gpu_device: int = 0,
    n_threads: int = 0,
    allow_fallback: bool = True,
) -> "Transcriber":
    """Create a transcriber for the named engine, with fallback.

    Tries the requested engine first. If the engine's package isn't
    installed or the constructor raises TranscriberError, falls back
    to whispercpp (the always-available default) with a warning. This
    means the app never fails to start just because an optional engine
    was requested but isn't installed — the user gets a working
    whispercpp transcriber instead.

    `allow_fallback=False` re-raises `TranscriberError` instead (used by
    the app's bounded reload path, which performs the fallback's model
    download outside the timeout).
    """
    cls = _ENGINE_REGISTRY.get(engine)
    if cls is None:
        print(
            f"[transcribe] unknown engine {engine!r}; falling back to whispercpp",
            file=sys.stderr,
            flush=True,
        )
        cls = WhisperCppTranscriber
    try:
        return cls(
            model=model,
            language=language,
            beam_size=beam_size,
            translate=translate,
            initial_prompt=initial_prompt,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            n_threads=n_threads,
        )
    except TranscriberError as exc:
        if engine == "whispercpp" or not allow_fallback:
            raise
        fallback_model, _ = resolve_for_language(
            "whispercpp", whisper_fallback_model(model), language
        )
        print(
            f"[transcribe] engine {engine!r} unavailable ({exc}); "
            f"falling back to whispercpp with model {fallback_model!r}",
            file=sys.stderr,
            flush=True,
        )
        fallback_ref = ensure_model(fallback_model, engine="whispercpp")
        return WhisperCppTranscriber(
            model=fallback_ref,
            language=language,
            beam_size=beam_size,
            translate=translate,
            initial_prompt=initial_prompt,
            use_gpu=use_gpu,
            gpu_device=gpu_device,
            n_threads=n_threads,
        )


def engine_gpu_summary(
    engine: str, use_gpu: bool | None, gpu_device: int
) -> str:
    """One-line compute summary for the startup banner, per engine."""
    if engine == "whispercpp":
        return _gpu_summary(use_gpu, gpu_device)
    if engine == "faster_whisper":
        if use_gpu is False:
            return "cpu (forced off)"
        if _probe_gpu_backend() == "cuda":
            return f"cuda (GPU {gpu_device})"
        return "cpu"
    if engine == "apple":
        return "system (SFSpeechRecognizer)"
    if engine == "sherpa_onnx":
        return "cpu (sherpa-onnx wheel)"
    return "unknown engine"


# Allow `from speakinput.transcriber import _GPU_BACKEND_MARKERS` for tests
# that want to assert against the table without re-defining it.
__all__ = [
    "Transcriber",
    "TranscriberError",
    "WhisperCppTranscriber",
    "FasterWhisperTranscriber",
    "AppleSpeechTranscriber",
    "SherpaOnnxTranscriber",
    "create_transcriber",
    "engine_available",
    "engine_gpu_summary",
    "_GPU_BACKEND_MARKERS",
    "_LIB_NAMES",
    "_locate_libwhisper",
    "_probe_gpu_backend",
    "_resolve_context_params",
    "_gpu_summary",
]
