"""Tests for SherpaOnnxTranscriber, engine availability, fallback, per-call language."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest

from speakinput.models import QWEN3_ASR_REQUIRED_FILES


def _make_model_dir(tmp_path):
    model = tmp_path / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
    for rel in QWEN3_ASR_REQUIRED_FILES:
        p = model / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 8)
    return model


class _FakeRecognizer:
    """Records factory kwargs, creates streams, fills results in order."""

    def __init__(self, texts=None):
        self.texts = list(texts) if texts is not None else ["  hello world  "]
        self.streams = []
        self.decode_calls = 0

    def create_stream(self):
        stream = MagicMock()
        stream.result.text = ""
        self.streams.append(stream)
        return stream

    def decode_stream(self, stream):
        idx = self.decode_calls
        self.decode_calls += 1
        text = self.texts[idx] if idx < len(self.texts) else self.texts[-1]
        stream.result.text = text


def _inject_sherpa(monkeypatch, factory_fn):
    module = types.ModuleType("sherpa_onnx")
    recognizer_cls = type("OfflineRecognizer", (), {})
    recognizer_cls.from_qwen3_asr = MagicMock(side_effect=factory_fn)
    module.OfflineRecognizer = recognizer_cls
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    return module


@pytest.fixture
def sherpa_model(tmp_path):
    return _make_model_dir(tmp_path)


# --- T-0018 constructor -----------------------------------------------------


def test_sherpa_constructor_args_and_ignored_knobs(monkeypatch, sherpa_model):
    from speakinput import transcriber as t_mod
    from speakinput.transcriber import SherpaOnnxTranscriber

    rec = _FakeRecognizer()
    factory = MagicMock(return_value=rec)
    _inject_sherpa(monkeypatch, factory)
    monkeypatch.setattr(t_mod.os, "cpu_count", lambda: 8)
    t = SherpaOnnxTranscriber(
        model=sherpa_model,
        language="auto",
        beam_size=4,
        translate=True,
        initial_prompt="do not send",
        gpu_device=3,
        n_threads=0,
    )
    assert SherpaOnnxTranscriber.ENGINE_NAME == "sherpa_onnx"
    assert t is not None
    kwargs = factory.call_args.kwargs
    assert kwargs["conv_frontend"] == str(sherpa_model / "conv_frontend.onnx")
    assert kwargs["encoder"] == str(sherpa_model / "encoder.int8.onnx")
    assert kwargs["decoder"] == str(sherpa_model / "decoder.int8.onnx")
    assert kwargs["tokenizer"] == str(sherpa_model / "tokenizer")
    assert kwargs["num_threads"] == 4  # min(4, cpu_count)
    assert kwargs["decoding_method"] == "greedy_search"
    assert kwargs["provider"] == "cpu"
    assert kwargs["max_new_tokens"] == 128
    assert "hotwords" not in kwargs
    SherpaOnnxTranscriber(model=sherpa_model, n_threads=6)
    assert factory.call_args.kwargs["num_threads"] == 6


def test_sherpa_use_gpu_warning(monkeypatch, sherpa_model, capsys):
    from speakinput.transcriber import SherpaOnnxTranscriber

    _inject_sherpa(monkeypatch, lambda **kw: _FakeRecognizer())
    SherpaOnnxTranscriber(model=sherpa_model, use_gpu=True)
    err = capsys.readouterr().err
    assert err.count("runs CPU-only") == 1
    SherpaOnnxTranscriber(model=sherpa_model, use_gpu=False)
    SherpaOnnxTranscriber(model=sherpa_model, use_gpu=None)
    assert capsys.readouterr().err == ""


def test_sherpa_use_gpu_auto_and_false_no_warning(monkeypatch, sherpa_model, capsys):
    from speakinput.transcriber import SherpaOnnxTranscriber

    _inject_sherpa(monkeypatch, lambda **kw: _FakeRecognizer())
    SherpaOnnxTranscriber(model=sherpa_model, use_gpu=None)
    assert capsys.readouterr().err == ""


# --- T-0019 availability / errors -------------------------------------------


def test_engine_available_missing_package(monkeypatch):
    import builtins

    from speakinput import transcriber as t_mod

    real_import = builtins.__import__

    def _import(name, *a, **k):
        if name == "sherpa_onnx":
            raise ImportError("no sherpa")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _import)
    ok, reason = t_mod.engine_available("sherpa_onnx")
    assert ok is False
    assert reason == "sherpa_onnx is not installed"


def test_engine_available_old_package(monkeypatch):
    from speakinput import transcriber as t_mod

    module = types.ModuleType("sherpa_onnx")
    module.OfflineRecognizer = type("OfflineRecognizer", (), {})
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    ok, reason = t_mod.engine_available("sherpa_onnx")
    assert ok is False
    assert "no Qwen3-ASR support" in reason


def test_engine_available_ok(monkeypatch):
    from speakinput import transcriber as t_mod

    _inject_sherpa(monkeypatch, lambda **kw: _FakeRecognizer())
    assert t_mod.engine_available("sherpa_onnx") == (True, None)


def test_sherpa_missing_package_raises_transcriber_error(monkeypatch, sherpa_model):
    import builtins

    from speakinput.transcriber import SherpaOnnxTranscriber, TranscriberError

    real_import = builtins.__import__

    def _import(name, *a, **k):
        if name == "sherpa_onnx":
            raise ImportError("no sherpa")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _import)
    with pytest.raises(TranscriberError, match="sherpa_onnx is not installed"):
        SherpaOnnxTranscriber(model=sherpa_model)


def test_sherpa_broken_import_raises_transcriber_error(monkeypatch, sherpa_model):
    import builtins

    from speakinput.transcriber import SherpaOnnxTranscriber, TranscriberError

    real_import = builtins.__import__

    def _import(name, *a, **k):
        if name == "sherpa_onnx":
            raise OSError("libonnxruntime.so missing")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _import)
    ok, _reason = __import__("speakinput.transcriber", fromlist=["x"]).engine_available("sherpa_onnx")
    assert ok is False
    with pytest.raises(TranscriberError):
        SherpaOnnxTranscriber(model=sherpa_model)


def test_sherpa_missing_model_files_raises(tmp_path):
    from speakinput.transcriber import SherpaOnnxTranscriber, TranscriberError

    with pytest.raises(TranscriberError, match="not found"):
        SherpaOnnxTranscriber(model=tmp_path / "missing")
    d = tmp_path / "partial"
    d.mkdir()
    with pytest.raises(TranscriberError, match="incomplete"):
        SherpaOnnxTranscriber(model=d)


def test_sherpa_recognizer_init_failure_raises_transcriber_error(monkeypatch, sherpa_model):
    from speakinput.transcriber import SherpaOnnxTranscriber, TranscriberError

    def boom(**kw):
        raise RuntimeError("onnx load failed")

    _inject_sherpa(monkeypatch, boom)
    with pytest.raises(TranscriberError, match="failed to initialise"):
        SherpaOnnxTranscriber(model=sherpa_model)


# --- T-0020 / T-0021 transcribe behaviour -----------------------------------


def test_sherpa_transcribe_language_and_empty(monkeypatch, sherpa_model):
    from speakinput.transcriber import SherpaOnnxTranscriber

    rec = _FakeRecognizer([" 你好 "])
    _inject_sherpa(monkeypatch, lambda **kw: rec)
    t = SherpaOnnxTranscriber(model=sherpa_model, language="auto")

    assert t.transcribe(np.zeros(0, dtype=np.float32), 16000) == ""
    assert rec.streams == []

    out = t.transcribe(np.ones(1000, dtype=np.float32), 16000, language="zh")
    assert out == "你好"
    stream = rec.streams[0]
    stream.set_option.assert_called_once_with("language", "Chinese")
    args = stream.accept_waveform.call_args.args
    assert args[0] == 16000
    assert args[1].dtype == np.float32
    assert rec.decode_calls == 1

    # auto leaves the option unset; per-call None uses constructor (auto) too
    t.transcribe(np.ones(1000, dtype=np.float32), 16000, language="auto")
    rec.streams[1].set_option.assert_not_called()
    t.transcribe(np.ones(1000, dtype=np.float32), 16000)
    rec.streams[2].set_option.assert_not_called()

    # en mapping and constructor default en
    t_en = SherpaOnnxTranscriber(model=sherpa_model, language="en")
    t_en.transcribe(np.ones(1000, dtype=np.float32), 16000)
    rec.streams[3].set_option.assert_called_once_with("language", "English")


def test_sherpa_ignores_initial_prompt_and_hotwords(monkeypatch, sherpa_model):
    from speakinput.transcriber import SherpaOnnxTranscriber

    rec = _FakeRecognizer(["hi"])
    factory = MagicMock(return_value=rec)
    _inject_sherpa(monkeypatch, factory)
    t = SherpaOnnxTranscriber(model=sherpa_model, initial_prompt="secret vocab")
    t.transcribe(
        np.ones(1000, dtype=np.float32),
        16000,
        initial_prompt="secret vocab",
        language="en",
    )
    assert "hotwords" not in factory.call_args.kwargs
    assert not any(
        "secret" in str(c) for c in rec.streams[0].method_calls
    )


def test_sherpa_slices_long_audio(monkeypatch, sherpa_model):
    from speakinput.transcriber import SherpaOnnxTranscriber

    rec = _FakeRecognizer(["one", "", "three"])
    _inject_sherpa(monkeypatch, lambda **kw: rec)
    t = SherpaOnnxTranscriber(model=sherpa_model, language="en")
    audio = np.ones(16000 * 40, dtype=np.float32)  # 40s -> 15+15+10
    out = t.transcribe(audio, 16000)
    assert out == "one three"
    assert len(rec.streams) == 3
    lengths = [len(s.accept_waveform.call_args.args[1]) for s in rec.streams]
    assert lengths == [16000 * 15, 16000 * 15, 16000 * 10]
    for s in rec.streams:
        s.set_option.assert_called_once_with("language", "English")

    rec2 = _FakeRecognizer(["short"])
    _inject_sherpa(monkeypatch, lambda **kw: rec2)
    t2 = SherpaOnnxTranscriber(model=sherpa_model)
    assert t2.transcribe(np.ones(16000 * 5, dtype=np.float32), 16000) == "short"
    assert len(rec2.streams) == 1


# --- T-0022 per-call language for Whisper engines ---------------------------


def test_whispercpp_per_call_language(monkeypatch):
    from speakinput import transcriber as t_mod
    from speakinput.transcriber import WhisperCppTranscriber

    cls = MagicMock()
    instance = cls.return_value
    instance.transcribe.return_value = []
    monkeypatch.setattr(t_mod, "_WhisperModel", cls)
    t = WhisperCppTranscriber(language="auto")
    t.transcribe(np.ones(1600, dtype=np.float32), 16000)
    assert instance.transcribe.call_args.kwargs["language"] is None
    t.transcribe(np.ones(1600, dtype=np.float32), 16000, language="zh")
    assert instance.transcribe.call_args.kwargs["language"] == "zh"
    t.transcribe(np.ones(1600, dtype=np.float32), 16000, language="auto")
    assert instance.transcribe.call_args.kwargs["language"] is None
    t2 = WhisperCppTranscriber(language="en")
    t2.transcribe(np.ones(1600, dtype=np.float32), 16000)
    assert cls.return_value.transcribe.call_args.kwargs["language"] == "en"


def test_faster_whisper_per_call_language(monkeypatch):
    from speakinput.transcriber import FasterWhisperTranscriber

    whisper_cls = MagicMock()
    model = whisper_cls.return_value
    model.transcribe.return_value = ([], None)
    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = whisper_cls
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    t = FasterWhisperTranscriber(language="en")
    t.transcribe(np.ones(1600, dtype=np.float32), 16000, language="zh")
    assert model.transcribe.call_args.kwargs["language"] == "zh"
    t.transcribe(np.ones(1600, dtype=np.float32), 16000, language="auto")
    assert model.transcribe.call_args.kwargs["language"] is None


# --- T-0023/24/25 factory fallback and summaries ----------------------------


def test_create_transcriber_sherpa_fallback_uses_small(monkeypatch):
    from speakinput import transcriber as t_mod
    from speakinput.transcriber import create_transcriber

    monkeypatch.setattr(t_mod, "_WhisperModel", MagicMock())

    def failing_factory(**kw):
        raise RuntimeError("load failed")

    _inject_sherpa(monkeypatch, failing_factory)
    ensure = MagicMock(return_value="/cache/small.bin")
    monkeypatch.setattr(t_mod, "ensure_model", ensure)
    t = create_transcriber("sherpa_onnx", model="/cache/qwen-dir", language="zh")
    ensure.assert_called_once_with("small", engine="whispercpp")
    assert t.__class__.__name__ == "WhisperCppTranscriber"


def test_create_transcriber_whisper_fallback_keeps_model(monkeypatch):
    from speakinput import transcriber as t_mod
    from speakinput.transcriber import create_transcriber

    monkeypatch.setattr(t_mod, "_WhisperModel", MagicMock())

    def explode(**kw):
        raise ImportError("no faster_whisper")

    fw = types.ModuleType("faster_whisper")

    class _Missing:
        def __init__(self, *a, **k):
            raise AssertionError("should not construct")

    fw.WhisperModel = None  # import succeeds, but constructor raises
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    ensure = MagicMock(return_value="/cache/turbo.bin")
    monkeypatch.setattr(t_mod, "ensure_model", ensure)
    # Force the engine constructor to raise a TranscriberError
    from speakinput.transcriber import FasterWhisperTranscriber

    monkeypatch.setattr(
        FasterWhisperTranscriber,
        "__init__",
        lambda self, *a, **k: (_ for _ in ()).throw(
            t_mod.TranscriberError("faster_whisper unavailable")
        ),
    )
    t = create_transcriber(
        "faster_whisper", model="large-v3-turbo", language="zh"
    )
    ensure.assert_called_once_with("large-v3-turbo", engine="whispercpp")
    assert t.__class__.__name__ == "WhisperCppTranscriber"


def test_create_transcriber_fallback_download_error_propagates(monkeypatch):
    from speakinput import transcriber as t_mod
    from speakinput.models import ModelDownloadError
    from speakinput.transcriber import create_transcriber

    monkeypatch.setattr(t_mod, "_WhisperModel", MagicMock())

    def failing_factory(**kw):
        raise RuntimeError("load failed")

    _inject_sherpa(monkeypatch, failing_factory)
    monkeypatch.setattr(
        t_mod,
        "ensure_model",
        MagicMock(side_effect=ModelDownloadError("network down")),
    )
    with pytest.raises(ModelDownloadError):
        create_transcriber("sherpa_onnx", model="/cache/qwen-dir")


def test_whispercpp_failure_still_raises(monkeypatch):
    from speakinput import transcriber as t_mod
    from speakinput.transcriber import TranscriberError, create_transcriber

    monkeypatch.setattr(t_mod, "_WhisperModel", None)
    with pytest.raises(TranscriberError):
        create_transcriber("whispercpp")


def test_engine_gpu_summary_per_engine(monkeypatch):
    from speakinput import transcriber as t_mod

    monkeypatch.setattr(t_mod, "_probe_gpu_backend", lambda: "cuda")
    assert "cuda" in t_mod.engine_gpu_summary("faster_whisper", None, 1)
    assert t_mod.engine_gpu_summary("sherpa_onnx", True, 0) == "cpu (sherpa-onnx wheel)"
    assert "SFSpeechRecognizer" in t_mod.engine_gpu_summary("apple", None, 0)
    monkeypatch.setattr(t_mod, "_probe_gpu_backend", lambda: None)
    assert t_mod.engine_gpu_summary("faster_whisper", None, 0) == "cpu"
    assert t_mod.engine_gpu_summary("faster_whisper", False, 0) == "cpu (forced off)"
