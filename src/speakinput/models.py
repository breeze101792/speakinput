"""Model catalog and bootstrap.

Owns the engine-scoped model catalog, resolves and downloads model files, and
verifies/extracts the sherpa-onnx Qwen3-ASR archive. `pywhispercpp` is
imported lazily so importing this module (or `config`, which validates
against the catalog) does not load any engine package.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir

APP_NAME = "speakinput"

# Engine names, single source of truth for `config.VALID_ENGINES`.
ENGINES: tuple[str, ...] = ("whispercpp", "faster_whisper", "apple", "sherpa_onnx")

# --- Whisper model catalog -------------------------------------------------

_BASE_WHISPER_MODELS: tuple[str, ...] = (
    "tiny.en",
    "base.en",
    "small.en",
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
)
_TURBO_WHISPER_MODELS: tuple[str, ...] = (
    "large-v3-turbo",
    "large-v3-turbo-q5_0",
    "large-v3-turbo-q8_0",
)
WHISPERCPP_MODELS: tuple[str, ...] = _BASE_WHISPER_MODELS + _TURBO_WHISPER_MODELS
FASTER_WHISPER_MODELS: tuple[str, ...] = _BASE_WHISPER_MODELS + ("large-v3-turbo",)

# English-only models and the multilingual model with the same size tier.
_EN_TO_MULTILINGUAL = {
    "tiny.en": "tiny",
    "base.en": "base",
    "small.en": "small",
}

# Languages that need a multilingual model at runtime; `auto` also upgrades
# because an English-only model would just detect "en" and pay for the pass.
_NEEDS_MULTILINGUAL = {"zh", "ja", "auto"}

# --- sherpa-onnx Qwen3-ASR model ------------------------------------------

QWEN3_ASR_MODEL_NAME = "qwen3-asr-0.6b"
_QWEN3_DIRNAME = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
_QWEN3_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
)
_QWEN3_SIZE_BYTES = 878_702_423
_QWEN3_SHA256 = "393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96"
_QWEN3_UNPACKED_ESTIMATE_BYTES = 1_000_000_000
QWEN3_ASR_REQUIRED_FILES: tuple[str, ...] = (
    "conv_frontend.onnx",
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer_config.json",
)

# --- Download constants ----------------------------------------------------

_DISK_HEADROOM_BYTES = 256 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_PROGRESS_STEP_PERCENT = 10
_HTTP_TIMEOUT_S = 30
_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
_FALLBACK_WHISPER_MODEL = "small"

ModelKind = str  # "package" | "download" | "none"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    engine: str
    kind: ModelKind
    english_only: bool = False
    multilingual_upgrade: str | None = None
    dirname: str = ""
    url: str = ""
    size: int = 0
    sha256: str = ""
    unpacked_estimate: int = 0
    required_files: tuple[str, ...] = ()


def _whisper_specs(engine: str, names: tuple[str, ...]) -> dict[str, ModelSpec]:
    return {
        name: ModelSpec(
            name=name,
            engine=engine,
            kind="package",
            english_only=name in _EN_TO_MULTILINGUAL,
            multilingual_upgrade=_EN_TO_MULTILINGUAL.get(name),
        )
        for name in names
    }


CATALOG: dict[str, dict[str, ModelSpec]] = {
    "whispercpp": _whisper_specs("whispercpp", WHISPERCPP_MODELS),
    "faster_whisper": _whisper_specs("faster_whisper", FASTER_WHISPER_MODELS),
    "apple": {},
    "sherpa_onnx": {
        QWEN3_ASR_MODEL_NAME: ModelSpec(
            name=QWEN3_ASR_MODEL_NAME,
            engine="sherpa_onnx",
            kind="download",
            dirname=_QWEN3_DIRNAME,
            url=_QWEN3_URL,
            size=_QWEN3_SIZE_BYTES,
            sha256=_QWEN3_SHA256,
            unpacked_estimate=_QWEN3_UNPACKED_ESTIMATE_BYTES,
            required_files=QWEN3_ASR_REQUIRED_FILES,
        )
    },
}


class ModelNotFoundError(RuntimeError):
    """Raised when the configured model name is not in the curated allowlist."""


class ModelDownloadError(RuntimeError):
    """Raised when a model cannot be downloaded, verified, or unpacked."""


def models_for(engine: str) -> tuple[str, ...]:
    if engine not in CATALOG:
        raise KeyError(engine)
    return tuple(CATALOG[engine])


def all_model_names() -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for engine in ENGINES:
        for name in CATALOG[engine]:
            seen.setdefault(name, None)
    return tuple(seen)


_DEFAULT_MODELS: dict[str, str] = {
    "whispercpp": "small",
    "faster_whisper": "small",
    "sherpa_onnx": QWEN3_ASR_MODEL_NAME,
}


def default_model_for(engine: str) -> str | None:
    """Default model name used when switching to `engine` (None for apple)."""
    return _DEFAULT_MODELS.get(engine)


def engine_for_model(name: str) -> str | None:
    """First non-apple engine whose catalog accepts `name`, or None."""
    for engine in ENGINES:
        if engine == "apple":
            continue
        if name in CATALOG[engine]:
            return engine
    return None


def get_spec(engine: str, name: str) -> ModelSpec | None:
    """Return the model spec for `(engine, name)`; None for `apple` (ignored)."""
    if engine not in CATALOG:
        raise ModelNotFoundError(f"unknown engine {engine!r}")
    if engine == "apple":
        return None
    spec = CATALOG[engine].get(name)
    if spec is None:
        allowed = ", ".join(models_for(engine))
        raise ModelNotFoundError(
            f"unknown model {name!r} for engine {engine!r} (allowed: {allowed})"
        )
    return spec


def resolve_for_language(
    engine: str, model: str, language: str
) -> tuple[str, str | None]:
    """Upgrade an English-only model to its multilingual counterpart.

    Returns `(model, info_message)`; the message is non-None only when an
    upgrade happened. Path-like model names and the `apple` engine are
    returned unchanged.
    """
    if engine == "apple" or _is_path_like(model):
        return model, None
    spec = CATALOG.get(engine, {}).get(model)
    if spec is None or not spec.english_only:
        return model, None
    if language in _NEEDS_MULTILINGUAL and spec.multilingual_upgrade:
        upgraded = spec.multilingual_upgrade
        if upgraded in CATALOG.get(engine, {}):
            msg = (
                f"model {model!r} is English-only; upgrading to {upgraded!r} "
                f"so language={language!r} works"
            )
            return upgraded, msg
    return model, None


def whisper_fallback_model(model: str | Path) -> str:
    """Pick the Whisper model to use when an engine falls back to whispercpp."""
    name = str(model)
    if name in CATALOG["whispercpp"]:
        return name
    if name.endswith(".bin") and Path(name).expanduser().is_file():
        return name
    return _FALLBACK_WHISPER_MODEL


def _is_path_like(name: str) -> bool:
    return "/" in name or name.endswith(".bin")


def _load_pw_utils() -> Any | None:
    try:
        from pywhispercpp import utils as pw_utils
    except ImportError:
        return None
    return pw_utils


def _cache_root() -> Path:
    return Path(user_cache_dir(APP_NAME, appauthor=False)) / "models"


def _print_err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def ensure_model(name: str, *, engine: str = "whispercpp") -> Path | str:
    """Ensure `name` is available for `engine` and return its reference.

    whispercpp -> Path to the `.bin` file (downloads on first use).
    faster_whisper -> the model name (downloads from HF on init).
    apple -> the model name unchanged (ignored, no file access).
    sherpa_onnx -> Path to the verified, unpacked model directory.
    """
    if engine not in CATALOG:
        raise ModelNotFoundError(f"unknown engine {engine!r}")
    if engine == "apple":
        return name
    if engine == "whispercpp" and _is_path_like(name):
        p = Path(name).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"model file not found: {p}")
        return p.resolve()
    spec = get_spec(engine, name)
    assert spec is not None
    if engine == "faster_whisper":
        return name
    if engine == "whispercpp":
        return _ensure_whispercpp_model(spec)
    return _ensure_sherpa_model(spec)


def _ensure_whispercpp_model(spec: ModelSpec) -> Path:
    pw_utils = _load_pw_utils()
    if pw_utils is None:
        raise ModelDownloadError(
            "pywhispercpp is not installed. Install with `pip install pywhispercpp`."
        )
    if spec.name not in pw_utils.AVAILABLE_MODELS:
        raise ModelNotFoundError(
            f"unknown whisper model: {spec.name!r}. "
            f"Use --list-models to see available options, or pass an absolute path."
        )
    _print_err(f"checking model {spec.name}...")
    try:
        path = pw_utils.download_model(spec.name)
    except Exception as exc:
        raise ModelDownloadError(f"failed to download model {spec.name!r}: {exc}") from exc
    if not path:
        raise ModelDownloadError(f"download_model({spec.name!r}) returned no path")
    resolved = Path(path).resolve()
    _print_err(f"model ready: {resolved}")
    return resolved


def _dir_complete(model_dir: Path, required_files: tuple[str, ...]) -> bool:
    for rel in required_files:
        f = model_dir / rel
        try:
            st = f.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
                return False
        except OSError:
            return False
    return True


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for fname in files:
                try:
                    total += (Path(root) / fname).stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return candidate


def _remove_path(path: Path) -> None:
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink()
    except OSError:
        pass


def _sweep_transients(cache_root: Path, spec: ModelSpec) -> None:
    if not cache_root.is_dir():
        return
    dirname = spec.dirname
    for pattern in (
        f"{dirname}.part",
        f".staging-{dirname}-*",
    ):
        for path in cache_root.glob(pattern):
            _remove_path(path)
    if not _dir_complete(cache_root / dirname, spec.required_files):
        return
    for path in cache_root.glob(f"{dirname}.old-*"):
        _remove_path(path)


def _validate_url(url: str, *, what: str = "URL") -> None:
    """Require HTTPS and an allowlisted GitHub download host."""
    import urllib.parse

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in _DOWNLOAD_HOSTS:
        raise ModelDownloadError(f"disallowed {what}: {url!r}")


def _build_download_opener():
    import urllib.error
    import urllib.request

    class _RedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
            try:
                _validate_url(newurl, what="redirect target")
            except ModelDownloadError as exc:
                raise urllib.error.URLError(str(exc))
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    return urllib.request.build_opener(_RedirectHandler())


def _download_archive(spec: ModelSpec, dest: Path) -> str:
    import http.client
    import urllib.error
    import urllib.request

    _validate_url(spec.url)
    opener = _build_download_opener()
    request = urllib.request.Request(spec.url, headers={"User-Agent": "speakinput"})
    digest = hashlib.sha256()
    written = 0
    size_mib = round(spec.size / (1024 * 1024))
    _print_err(f"downloading {spec.name} ({size_mib} MiB) from GitHub...")
    next_report = _PROGRESS_STEP_PERCENT
    try:
        with opener.open(request, timeout=_HTTP_TIMEOUT_S) as resp, os.fdopen(
            os.open(
                dest,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            ),
            "wb",
        ) as out:
            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = None
                if declared is not None and declared > spec.size:
                    raise ModelDownloadError(
                        f"failed to download model {spec.name!r}: "
                        f"server announced {declared} bytes, expected {spec.size}"
                    )
            while True:
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > spec.size:
                    raise ModelDownloadError(
                        f"failed to download model {spec.name!r}: "
                        f"received more than the expected {spec.size} bytes"
                    )
                out.write(chunk)
                digest.update(chunk)
                if spec.size > 0:
                    pct = written * 100 // spec.size
                    if pct >= next_report:
                        done_mib = written // (1024 * 1024)
                        _print_err(f"  ... {pct}% ({done_mib} MiB / {size_mib} MiB)")
                        next_report = ((pct // _PROGRESS_STEP_PERCENT) + 1) * _PROGRESS_STEP_PERCENT
    except ModelDownloadError:
        raise
    except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        raise ModelDownloadError(
            f"failed to download model {spec.name!r}: {exc}"
        ) from exc
    return digest.hexdigest()


def _verify_archive(spec: ModelSpec, archive: Path, actual_sha256: str) -> None:
    actual_size = archive.stat().st_size
    if actual_size != spec.size or actual_sha256.lower() != spec.sha256.lower():
        raise ModelDownloadError(
            f"checksum mismatch for model {spec.name!r} in {_cache_root()}: "
            f"expected sha256 {spec.sha256[:12]}... ({spec.size} bytes), "
            f"got {actual_sha256[:12]}... ({actual_size} bytes)"
        )


def _safe_extract(archive: Path, staging_root: Path, spec: ModelSpec) -> None:
    staging_root.mkdir(parents=True, exist_ok=True)
    root_resolved = staging_root.resolve()
    try:
        with tarfile.open(archive, "r:bz2") as tar:
            members = tar.getmembers()
            for member in members:
                name = member.name
                if not (member.isfile() or member.isdir()):
                    raise ModelDownloadError(
                        f"unsafe archive member for model {spec.name!r}: {name!r}"
                    )
                if (
                    name.startswith("/")
                    or ".." in Path(name).parts
                    or name.startswith("\\")
                ):
                    raise ModelDownloadError(
                        f"unsafe archive member for model {spec.name!r}: {name!r}"
                    )
                target = (root_resolved / name).resolve()
                if target != root_resolved and not target.is_relative_to(root_resolved):
                    raise ModelDownloadError(
                        f"unsafe archive member for model {spec.name!r}: {name!r}"
                    )
            for member in members:
                target = (root_resolved / member.name).absolute()
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(member)
                    if src is None:
                        raise ModelDownloadError(
                            f"failed to extract model {spec.name!r}: unreadable {member.name!r}"
                        )
                    with src, target.open("wb") as out:
                        shutil.copyfileobj(src, out)
    except ModelDownloadError:
        raise
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise ModelDownloadError(
            f"failed to extract model {spec.name!r} in {staging_root}: {exc}"
        ) from exc


def _find_extracted_model_dir(staging_root: Path, spec: ModelSpec) -> Path:
    matches = list(staging_root.rglob("conv_frontend.onnx"))
    for marker in matches:
        candidate = marker.parent
        if _dir_complete(candidate, spec.required_files):
            return candidate
    raise ModelDownloadError(
        f"failed to extract model {spec.name!r}: required files missing after extraction"
    )


def _promote(located: Path, final: Path) -> None:
    old: Path | None = None
    if final.exists():
        old = final.parent / f"{final.name}.old-{os.getpid()}"
        _remove_path(old)
        os.replace(final, old)
    try:
        os.replace(located, final)
    except OSError as exc:
        if old is not None and old.exists() and not final.exists():
            try:
                os.replace(old, final)
            except OSError as restore_exc:
                raise OSError(
                    f"failed to install model at {final} and failed to restore "
                    f"the previous copy at {old}: {restore_exc}"
                ) from exc
        raise
    if old is not None:
        _remove_path(old)


def _ensure_sherpa_model(spec: ModelSpec) -> Path:
    cache_root = _cache_root()
    final = cache_root / spec.dirname
    _print_err(f"checking model {spec.name}...")
    if _dir_complete(final, spec.required_files):
        _print_err(f"model ready: {final}")
        return final

    try:
        _sweep_transients(cache_root, spec)
    except OSError:
        # A permission problem on the cache surfaces on the write below
        # with a clearer message; sweeps are best-effort.
        pass
    required = (
        spec.size
        + spec.unpacked_estimate
        + _DISK_HEADROOM_BYTES
        + _dir_size(final)
    )
    try:
        usage = shutil.disk_usage(_existing_ancestor(cache_root))
    except OSError as exc:
        raise ModelDownloadError(
            f"cannot access model cache {cache_root}: {exc}"
        ) from exc
    if usage.free < required:
        raise ModelDownloadError(
            f"insufficient disk space for model {spec.name!r} in {cache_root}: "
            f"need {required} bytes, {usage.free} available"
        )
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(dir=cache_root, prefix=f".staging-{spec.dirname}-")
        )
    except OSError as exc:
        raise ModelDownloadError(
            f"cannot write model {spec.name!r} to {cache_root}: {exc}"
        ) from exc

    archive = cache_root / f"{spec.dirname}.part"
    try:
        actual_sha = _download_archive(spec, archive)
        _verify_archive(spec, archive, actual_sha)
        _print_err(f"extracting {spec.name}...")
        _safe_extract(archive, staging, spec)
        located = _find_extracted_model_dir(staging, spec)
        _promote(located, final)
    except ModelDownloadError:
        raise
    except OSError as exc:
        raise ModelDownloadError(
            f"cannot write model {spec.name!r} to {cache_root}: {exc}"
        ) from exc
    finally:
        _remove_path(archive)
        _remove_path(staging)
    _print_err(f"model ready: {final}")
    return final
