"""App-level tests for engine-aware bootstrap, sharing, reload, banner."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from speakinput.app import App, _build_transcribers
from speakinput.config import AudioConfig, Config, Profile, TranscribeConfig


def _t(engine: str):
    t = MagicMock()
    t.ENGINE_NAME = engine
    return t


def test_build_sherpa_shared_instance_and_dedup(monkeypatch):
    from speakinput import app as app_mod

    monkeypatch.setattr(app_mod, "engine_available", lambda e: (True, None))
    ensure = MagicMock(return_value=Path("/cache/qwen-dir"))
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    fake = _t("sherpa_onnx")
    create = MagicMock(return_value=fake)
    monkeypatch.setattr(app_mod, "create_transcriber", create)

    profiles = [
        Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
        Profile(key="cmd_r", model="qwen3-asr-0.6b", language="zh"),
    ]
    out = _build_transcribers(
        profiles, engine="sherpa_onnx", use_gpu=None, gpu_device=0, n_threads=0
    )
    ensure.assert_called_once_with("qwen3-asr-0.6b", engine="sherpa_onnx")
    create.assert_called_once()
    assert out["alt_r"] is out["cmd_r"] is fake


def test_sherpa_ignores_beam_size_in_cache_key(monkeypatch):
    from speakinput import app as app_mod

    monkeypatch.setattr(app_mod, "engine_available", lambda e: (True, None))
    monkeypatch.setattr(app_mod, "ensure_model", MagicMock(return_value=Path("/cache/qwen")))
    fake = _t("sherpa_onnx")
    create = MagicMock(return_value=fake)
    monkeypatch.setattr(app_mod, "create_transcriber", create)
    profiles = [
        Profile(key="alt_r", model="qwen3-asr-0.6b", language="en", beam_size=1),
        Profile(key="cmd_r", model="qwen3-asr-0.6b", language="en", beam_size=5),
    ]
    out = _build_transcribers(profiles, engine="sherpa_onnx")
    assert create.call_count == 1
    assert out["alt_r"] is out["cmd_r"]


def test_whispercpp_beam_size_splits_instances(monkeypatch):
    from speakinput import app as app_mod

    ensure = MagicMock(return_value="/cache/small.bin")
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    cls = MagicMock(side_effect=lambda **kw: _t("whispercpp"))
    monkeypatch.setattr(app_mod, "WhisperCppTranscriber", cls)
    profiles = [
        Profile(key="alt_r", model="small", language="en", beam_size=1),
        Profile(key="cmd_r", model="small", language="en", beam_size=5),
    ]
    out = _build_transcribers(profiles)
    assert cls.call_count == 2
    assert out["alt_r"] is not out["cmd_r"]


def test_distinct_turbo_quants_load_two_instances(monkeypatch):
    from speakinput import app as app_mod

    ensure = MagicMock(side_effect=lambda name, **kw: f"/cache/{name}.bin")
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    cls = MagicMock(side_effect=lambda **kw: _t("whispercpp"))
    monkeypatch.setattr(app_mod, "WhisperCppTranscriber", cls)
    profiles = [
        Profile(key="alt_r", model="large-v3-turbo-q5_0", language="en"),
        Profile(key="cmd_r", model="large-v3-turbo-q8_0", language="zh"),
    ]
    out = _build_transcribers(profiles)
    assert cls.call_count == 2
    assert out["alt_r"] is not out["cmd_r"]
    assert ensure.call_count == 2


def test_missing_engine_falls_back_before_ensure(monkeypatch, capsys):
    from speakinput import app as app_mod

    monkeypatch.setattr(
        app_mod, "engine_available", lambda e: (False, "sherpa_onnx is not installed")
    )
    ensure = MagicMock(return_value="/cache/small.bin")
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    cls = MagicMock(side_effect=lambda **kw: _t("whispercpp"))
    monkeypatch.setattr(app_mod, "WhisperCppTranscriber", cls)
    profiles = [
        Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
        Profile(key="cmd_r", model="qwen3-asr-0.6b", language="zh"),
    ]
    out = _build_transcribers(profiles, engine="sherpa_onnx")
    ensure.assert_called_once_with("small", engine="whispercpp")
    assert cls.call_count == 1
    assert out["alt_r"] is out["cmd_r"]
    err = capsys.readouterr().err
    assert err.count("falling back to whispercpp with model 'small'") == 1


def test_faster_whisper_fallback_keeps_turbo(monkeypatch):
    from speakinput import app as app_mod

    monkeypatch.setattr(
        app_mod, "engine_available", lambda e: (False, "faster_whisper is not installed")
    )
    ensure = MagicMock(return_value="/cache/turbo.bin")
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    cls = MagicMock(side_effect=lambda **kw: _t("whispercpp"))
    monkeypatch.setattr(app_mod, "WhisperCppTranscriber", cls)
    profiles = [Profile(key="alt_r", model="large-v3-turbo", language="zh")]
    _build_transcribers(profiles, engine="faster_whisper")
    ensure.assert_called_once_with("large-v3-turbo", engine="whispercpp")


def test_apple_fallback_en_upgrades_for_zh(monkeypatch):
    from speakinput import app as app_mod

    monkeypatch.setattr(app_mod, "engine_available", lambda e: (False, "only available on macOS"))
    ensure = MagicMock(return_value="/cache/small.bin")
    monkeypatch.setattr(app_mod, "ensure_model", ensure)
    cls = MagicMock(side_effect=lambda **kw: _t("whispercpp"))
    monkeypatch.setattr(app_mod, "WhisperCppTranscriber", cls)
    profiles = [Profile(key="alt_r", model="small.en", language="zh")]
    _build_transcribers(profiles, engine="apple")
    ensure.assert_called_once_with("small", engine="whispercpp")


def test_transcribe_passes_profile_language():
    cfg = Config(
        primary=Profile(key="alt_r", model="small", language="en"),
        secondary=Profile(key="cmd_r", model="small", language="zh"),
        audio=AudioConfig(silence_threshold=0, auto_stop_seconds=0),
    )
    t = MagicMock()
    t.transcribe.return_value = "ok"
    app = App(
        config=cfg,
        recorder=MagicMock(),
        transcribers={"alt_r": t, "cmd_r": t},
        injector=MagicMock(),
        feedback=MagicMock(),
    )
    out = app._transcribe_with_recovery(
        t, np.ones(1600, dtype=np.float32), cfg.secondary, "prompt"
    )
    assert out == "ok"
    kwargs = t.transcribe.call_args.kwargs
    assert kwargs["language"] == "zh"
    assert kwargs["initial_prompt"] == "prompt"


def test_reload_replaces_all_profiles_sharing_old_instance(monkeypatch):
    from speakinput import app as app_mod

    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
        secondary=Profile(key="cmd_r", model="qwen3-asr-0.6b", language="zh"),
    )
    old = _t("sherpa_onnx")
    new = _t("sherpa_onnx")
    app = App(
        config=cfg,
        recorder=MagicMock(),
        transcribers={"alt_r": old, "cmd_r": old},
        injector=MagicMock(),
        feedback=MagicMock(),
    )
    monkeypatch.setattr(
        app_mod, "_resolve_model", lambda *a, **k: ("sherpa_onnx", "qwen3-asr-0.6b", Path("/cache/qwen"))
    )
    monkeypatch.setattr(app_mod, "_construct_transcriber", MagicMock(return_value=new))
    res = app._reload_transcriber(cfg.primary)
    assert res is new
    assert app.transcribers["alt_r"] is new
    assert app.transcribers["cmd_r"] is new


def test_banner_shows_effective_engine_and_model(capsys):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
    )
    t = _t("whispercpp")
    app = App(
        config=cfg,
        recorder=MagicMock(),
        transcribers={"alt_r": t},
        injector=MagicMock(),
        feedback=MagicMock(),
    )
    app._print_banner()
    err = capsys.readouterr().err
    assert "1  key=alt_r · model=small · language=en · prompt=" in err
    assert "engine     : whispercpp ·" in err
    assert "sherpa_onnx" not in err.split("engine     :")[1].splitlines()[0]


def test_banner_sherpa_engine(capsys):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
    )
    t = _t("sherpa_onnx")
    app = App(
        config=cfg,
        recorder=MagicMock(),
        transcribers={"alt_r": t},
        injector=MagicMock(),
        feedback=MagicMock(),
    )
    app._print_banner()
    err = capsys.readouterr().err
    assert err.startswith("╭─ speakinput")
    assert "model=qwen3-asr-0.6b · language=en→English" in err
    assert "engine     : sherpa_onnx · cpu (sherpa-onnx wheel)" in err
