"""Tests for the model catalog and bootstrap module."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import tarfile
import urllib.error
from collections import namedtuple
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from speakinput import models as m
from speakinput.models import (
    CATALOG,
    ENGINES,
    ModelDownloadError,
    ModelNotFoundError,
    ModelSpec,
    all_model_names,
    ensure_model,
    get_spec,
    models_for,
    resolve_for_language,
    whisper_fallback_model,
)

_WISPER_NAMES = [
    "tiny.en",
    "base.en",
    "small.en",
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
    "large-v3-turbo-q5_0",
    "large-v3-turbo-q8_0",
]


@pytest.fixture
def fake_pw_utils(monkeypatch):
    """Replace the lazily-loaded pywhispercpp.utils module."""
    fake = MagicMock()
    fake.AVAILABLE_MODELS = list(_WISPER_NAMES)
    fake.download_model = MagicMock(return_value="/cache/small.bin")
    monkeypatch.setattr(m, "_load_pw_utils", lambda: fake)
    return fake


# --- catalog ----------------------------------------------------------------


def test_engines_and_models_per_engine():
    assert ENGINES == ("whispercpp", "faster_whisper", "apple", "sherpa_onnx")
    assert models_for("whispercpp") == tuple(_WISPER_NAMES)
    assert "large-v3-turbo" in models_for("faster_whisper")
    assert "large-v3-turbo-q5_0" not in models_for("faster_whisper")
    assert models_for("apple") == ()
    assert models_for("sherpa_onnx") == ("qwen3-asr-0.6b",)
    assert len(all_model_names()) == len(set(all_model_names()))
    assert "qwen3-asr-0.6b" in all_model_names()


def test_get_spec_valid_invalid_apple():
    spec = get_spec("sherpa_onnx", "qwen3-asr-0.6b")
    assert isinstance(spec, ModelSpec)
    assert spec.size == 878702423
    assert len(spec.sha256) == 64
    assert get_spec("apple", "anything") is None
    with pytest.raises(ModelNotFoundError, match="sherpa_onnx"):
        get_spec("sherpa_onnx", "small")
    with pytest.raises(ModelNotFoundError, match="whispercpp"):
        get_spec("whispercpp", "qwen3-asr-0.6b")


def test_turbo_specs_multilingual():
    for name in ("large-v3-turbo", "large-v3-turbo-q5_0", "large-v3-turbo-q8_0"):
        spec = get_spec("whispercpp", name)
        assert spec is not None and spec.english_only is False


def test_config_import_does_not_import_pywhispercpp():
    code = (
        "import sys; import speakinput.models, speakinput.config; "
        "assert 'pywhispercpp' not in sys.modules, sorted(k for k in sys.modules if 'whisper' in k)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# --- known model name (download path) ---------------------------------------


def test_ensure_known_model_calls_downloader(fake_pw_utils, capsys):
    path = ensure_model("small")
    assert str(path) == "/cache/small.bin"
    fake_pw_utils.download_model.assert_called_once_with("small")
    captured = capsys.readouterr()
    assert "checking model" in captured.err
    assert "model ready" in captured.err


def test_ensure_turbo_model_delegates(fake_pw_utils):
    fake_pw_utils.download_model.return_value = "/cache/turbo-q5.bin"
    path = ensure_model("large-v3-turbo-q5_0", engine="whispercpp")
    assert str(path) == "/cache/turbo-q5.bin"
    fake_pw_utils.download_model.assert_called_once_with("large-v3-turbo-q5_0")


def test_ensure_unknown_known_model_raises(fake_pw_utils):
    with pytest.raises(ModelNotFoundError, match="whispercpp"):
        ensure_model("not-a-model")


def test_ensure_downloader_failure_raises(fake_pw_utils):
    fake_pw_utils.download_model.side_effect = RuntimeError("network down")
    with pytest.raises(ModelDownloadError, match="failed to download"):
        ensure_model("small")


def test_ensure_downloader_returns_empty_raises(fake_pw_utils):
    fake_pw_utils.download_model.return_value = None
    with pytest.raises(ModelDownloadError, match="no path"):
        ensure_model("small")


def test_ensure_without_pywhispercpp_raises(monkeypatch):
    monkeypatch.setattr(m, "_load_pw_utils", lambda: None)
    with pytest.raises(ModelDownloadError, match="pywhispercpp is not installed"):
        ensure_model("base.en")


# --- non-whisper engines ----------------------------------------------------


def test_ensure_faster_whisper_returns_name_no_download(monkeypatch):
    def explode():
        raise AssertionError("faster_whisper ensure_model must not load pywhispercpp")

    monkeypatch.setattr(m, "_load_pw_utils", explode)
    assert ensure_model("large-v3-turbo", engine="faster_whisper") == "large-v3-turbo"
    with pytest.raises(ModelNotFoundError):
        ensure_model("large-v3-turbo-q5_0", engine="faster_whisper")


def test_ensure_apple_noop(monkeypatch):
    monkeypatch.setattr(m, "_load_pw_utils", lambda: None)
    assert ensure_model("small", engine="apple") == "small"
    assert ensure_model("qwen3-asr-0.6b", engine="apple") == "qwen3-asr-0.6b"


# --- path input (no download) -----------------------------------------------


def test_ensure_path_verifies_existence(tmp_path, fake_pw_utils):
    p = tmp_path / "custom.bin"
    p.write_bytes(b"\x00" * 10)
    out = ensure_model(str(p))
    assert out == p.resolve()
    fake_pw_utils.download_model.assert_not_called()


def test_ensure_missing_path_raises(tmp_path, fake_pw_utils):
    with pytest.raises(FileNotFoundError, match="model file not found"):
        ensure_model(str(tmp_path / "missing.bin"))


# --- resolve_for_language --------------------------------------------------


def test_resolve_upgrades_en_model_for_zh():
    new, msg = resolve_for_language("whispercpp", "base.en", "zh")
    assert new == "base"
    assert msg is not None
    assert "English-only" in msg


def test_resolve_upgrades_en_model_for_auto():
    new, msg = resolve_for_language("whispercpp", "small.en", "auto")
    assert new == "small"
    assert msg is not None


def test_resolve_does_not_upgrade_for_explicit_en():
    new, msg = resolve_for_language("whispercpp", "base.en", "en")
    assert new == "base.en"
    assert msg is None


def test_resolve_does_not_upgrade_multilingual_model():
    new, msg = resolve_for_language("whispercpp", "small", "zh")
    assert new == "small"
    assert msg is None


def test_resolve_passes_through_path():
    new, msg = resolve_for_language("whispercpp", "/Users/me/custom.bin", "zh")
    assert new == "/Users/me/custom.bin"
    assert msg is None


def test_resolve_upgrades_all_three_en_tiers():
    assert resolve_for_language("whispercpp", "tiny.en", "zh")[0] == "tiny"
    assert resolve_for_language("whispercpp", "base.en", "zh")[0] == "base"
    assert resolve_for_language("whispercpp", "small.en", "zh")[0] == "small"


def test_resolve_sherpa_and_apple_noop():
    assert resolve_for_language("sherpa_onnx", "qwen3-asr-0.6b", "zh") == ("qwen3-asr-0.6b", None)
    assert resolve_for_language("apple", "small.en", "zh") == ("small.en", None)


# --- whisper fallback model -------------------------------------------------


def test_whisper_fallback_model(tmp_path):
    real_bin = tmp_path / "custom.bin"
    real_bin.write_bytes(b"x")
    assert whisper_fallback_model(str(real_bin)) == str(real_bin)
    assert whisper_fallback_model("small") == "small"
    assert whisper_fallback_model("small.en") == "small.en"
    assert whisper_fallback_model("large-v3-turbo") == "large-v3-turbo"
    assert whisper_fallback_model("/cache/does-not-exist.bin") == "small"
    assert whisper_fallback_model("/cache/sherpa-onnx-qwen3-asr-0.6B") == "small"
    assert whisper_fallback_model("qwen3-asr-0.6b") == "small"


# --- sherpa model ensure (fake HTTP + tiny archive) -------------------------

_SPEC_FILES = ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx",
               "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json")


def _make_archive(extra_members=(), payload_size=64) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for rel in _SPEC_FILES:
            data = b"x" * payload_size
            info = tarfile.TarInfo(f"sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/{rel}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, data, kind in extra_members:
            info = tarfile.TarInfo(name)
            if kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeResponse(io.BytesIO):
    headers: dict[str, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


@pytest.fixture
def sherpa_env(monkeypatch, tmp_path):
    """Small qwen spec, tmp cache root, and a fake HTTP opener."""
    cache = tmp_path / "models"
    monkeypatch.setattr(m, "_cache_root", lambda: cache)
    archive = _make_archive()
    spec = ModelSpec(
        name="qwen3-asr-0.6b",
        engine="sherpa_onnx",
        kind="download",
        dirname="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/x.tar.bz2",
        size=len(archive),
        sha256=hashlib.sha256(archive).hexdigest(),
        unpacked_estimate=1024,
        required_files=_SPEC_FILES,
    )
    monkeypatch.setitem(CATALOG["sherpa_onnx"], "qwen3-asr-0.6b", spec)
    holder = {"data": archive, "opened": 0}

    class _Opener:
        def open(self, request, timeout=None):
            holder["opened"] += 1
            return _FakeResponse(holder["data"])

    monkeypatch.setattr(m, "_build_download_opener", lambda *a, **k: _Opener())
    return cache, spec, holder


def _write_complete(cache: Path, spec: ModelSpec) -> Path:
    final = cache / spec.dirname
    for rel in spec.required_files:
        p = final / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"y" * 10)
    return final


def test_sherpa_fast_path_complete(sherpa_env, capsys):
    cache, spec, holder = sherpa_env
    final = _write_complete(cache, spec)
    out = ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert out == final
    assert holder["opened"] == 0
    err = capsys.readouterr().err
    assert "checking model qwen3-asr-0.6b" in err
    assert "model ready" in err
    assert str(final) in err


def test_sherpa_download_extract_promote(sherpa_env, capsys):
    cache, spec, holder = sherpa_env
    out = ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert out == cache / spec.dirname
    for rel in spec.required_files:
        assert (out / rel).is_file()
    assert holder["opened"] == 1
    assert not (cache / f"{spec.dirname}.part").exists()
    assert not list(cache.glob(".staging-*"))
    err = capsys.readouterr().err
    assert "downloading qwen3-asr-0.6b" in err
    assert "extracting qwen3-asr-0.6b" in err


def test_sherpa_checksum_mismatch(sherpa_env, capsys):
    cache, spec, holder = sherpa_env
    bad = _make_archive(payload_size=10)
    holder["data"] = bad
    # pin the original spec size/hash (archive differs)
    with pytest.raises(ModelDownloadError, match="checksum mismatch") as excinfo:
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert str(cache) in str(excinfo.value)
    assert not (cache / spec.dirname).exists()
    assert not list(cache.glob(".staging-*"))
    assert not (cache / f"{spec.dirname}.part").exists()


def test_sherpa_download_error_cleans_up(sherpa_env, monkeypatch):
    cache, spec, _holder = sherpa_env

    class _Boom:
        def open(self, request, timeout=None):
            raise urllib.error.URLError("network down")

    monkeypatch.setattr(m, "_build_download_opener", lambda *a, **k: _Boom())
    with pytest.raises(ModelDownloadError, match="failed to download"):
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert not (cache / spec.dirname).exists()


def test_sherpa_incomplete_dir_repairs(sherpa_env):
    cache, spec, holder = sherpa_env
    final = _write_complete(cache, spec)
    (final / "encoder.int8.onnx").write_bytes(b"")  # empty -> incomplete
    out = ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert out == final
    assert holder["opened"] == 1
    assert (final / "encoder.int8.onnx").stat().st_size > 0
    assert not list(cache.glob(f"{spec.dirname}.old-*"))
    assert not list(cache.glob(".staging-*"))


def test_sherpa_insufficient_disk_writes_nothing(sherpa_env, monkeypatch):
    cache, spec, holder = sherpa_env
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(m.shutil, "disk_usage", lambda p: Usage(10, 10, 1))
    with pytest.raises(ModelDownloadError, match="insufficient disk space") as excinfo:
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert str(cache) in str(excinfo.value)
    assert holder["opened"] == 0
    assert not cache.exists()


def test_sherpa_read_only_cache_repair_error(sherpa_env, monkeypatch):
    cache, spec, holder = sherpa_env
    cache.mkdir(parents=True)
    orig_mkdir = Path.mkdir

    def deny(self, *a, **k):
        if str(self).startswith(str(cache)):
            raise PermissionError("read-only")
        return orig_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", deny)
    with pytest.raises(ModelDownloadError, match="cannot write model") as excinfo:
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert str(cache) in str(excinfo.value)
    assert holder["opened"] == 0


def test_sherpa_unsafe_archive_member_rejected(monkeypatch, tmp_path):
    cache = tmp_path / "models"
    monkeypatch.setattr(m, "_cache_root", lambda: cache)
    for bad_name, kind in (("../evil", "file"), ("/abs/evil", "file"), ("evil", "sym")):
        archive = _make_archive(extra_members=[(bad_name, b"bad", kind)])
        spec = ModelSpec(
            name="qwen3-asr-0.6b",
            engine="sherpa_onnx",
            kind="download",
            dirname=f"dir-{abs(hash(bad_name))}",
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/x.tar.bz2",
            size=len(archive),
            sha256=hashlib.sha256(archive).hexdigest(),
            unpacked_estimate=1024,
            required_files=_SPEC_FILES,
        )
        monkeypatch.setitem(CATALOG["sherpa_onnx"], "qwen3-asr-0.6b", spec)

        class _Opener:
            def open(self, request, timeout=None):
                return _FakeResponse(archive)

        monkeypatch.setattr(m, "_build_download_opener", lambda *a, **k: _Opener())
        with pytest.raises(ModelDownloadError, match="unsafe archive member"):
            ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
        assert not (cache / spec.dirname).exists()
        assert not (tmp_path / "evil").exists()
        assert not Path("/abs/evil").exists()


def test_url_allowlist_validation():
    for url in (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/x.tar.bz2",
        "https://objects.githubusercontent.com/x",
        "https://release-assets.githubusercontent.com/x",
    ):
        m._validate_url(url)
    for url in (
        "https://evil.example/file",
        "http://github.com/file",
        "file:///etc/passwd",
        "https://github.com@evil.example/file",
    ):
        with pytest.raises(ModelDownloadError, match="disallowed"):
            m._validate_url(url)


def test_download_rejects_oversized_stream(sherpa_env, monkeypatch):
    cache, spec, holder = sherpa_env
    big = b"x" * (spec.size + 10)
    holder["data"] = big
    with pytest.raises(ModelDownloadError, match="more than the expected"):
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert not (cache / spec.dirname).exists()
    assert not list(cache.glob(".staging-*"))


def test_sherpa_rejects_symlinked_required_file(sherpa_env, tmp_path):
    cache, spec, holder = sherpa_env
    final = _write_complete(cache, spec)
    real = tmp_path / "real.onnx"
    real.write_bytes(b"x" * 10)
    (final / "encoder.int8.onnx").unlink()
    (final / "encoder.int8.onnx").symlink_to(real)
    out = ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
    assert out == final
    assert holder["opened"] == 1
    assert not (final / "encoder.int8.onnx").is_symlink()


def test_download_disallowed_url_rejected(sherpa_env, monkeypatch):
    cache, spec, holder = sherpa_env
    bad = ModelSpec(**{**spec.__dict__, "url": "https://evil.example/model.tar.bz2"})
    monkeypatch.setitem(CATALOG["sherpa_onnx"], "qwen3-asr-0.6b", bad)
    with pytest.raises(ModelDownloadError, match="disallowed URL"):
        ensure_model("qwen3-asr-0.6b", engine="sherpa_onnx")
