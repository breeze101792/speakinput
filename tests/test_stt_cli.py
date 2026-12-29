"""CLI tests for engine-aware model listing, overrides, validation, diagnose."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from speakinput import cli
from speakinput.config import Config, Profile, TranscribeConfig


@pytest.fixture(autouse=True)
def _no_single_instance_lock(monkeypatch):
    monkeypatch.setattr(cli, "acquire_instance_lock", lambda: None)


def test_list_models_grouped_by_engine(capsys):
    rc = cli.main(["-L"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "curated models by engine:" in out
    for engine in ("whispercpp", "faster_whisper", "apple", "sherpa_onnx"):
        assert engine in out
    assert "qwen3-asr-0.6b" in out
    assert "large-v3-turbo" in out
    assert "large-v3-turbo-q5_0" in out
    assert "large-v3-turbo-q8_0" in out
    assert ".[sherpa]" in out
    # faster_whisper section must not advertise ggml quant suffixes
    fw_section = out.split("faster_whisper:")[1].split("apple:")[0]
    assert "large-v3-turbo" in fw_section
    assert "large-v3-turbo-q5_0" not in fw_section
    assert "large-v3-turbo-q8_0" not in fw_section


def test_config_model_engine_mismatch_exits_1(monkeypatch, capsys):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(model="small"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main([])
    assert rc == 1
    err = capsys.readouterr().err
    assert "config error:" in err
    assert "qwen3-asr-0.6b" in err
    assert "sherpa_onnx" in err
    app_cls.assert_not_called()


def test_model_override_switches_engine_automatically(monkeypatch):
    cfg = Config(
        primary=Profile(key="alt_r", model="small", language="en"),
        secondary=Profile(key="cmd_r", model="small", language="zh"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main(["-m", "qwen3-asr-0.6b"])
    assert rc == 0
    passed = app_cls.call_args.args[0]
    assert passed.transcribe.engine == "sherpa_onnx"
    assert passed.primary.model == "qwen3-asr-0.6b"
    assert passed.secondary.model == "qwen3-asr-0.6b"
    assert passed.primary.language == "en"
    assert passed.secondary.language == "zh"


def test_model_override_turbo_switches_from_sherpa(monkeypatch):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
        secondary=Profile(key="cmd_r", model="qwen3-asr-0.6b", language="zh"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main(["-m", "large-v3-turbo-q5_0"])
    assert rc == 0
    passed = app_cls.call_args.args[0]
    assert passed.transcribe.engine == "whispercpp"
    assert passed.primary.model == "large-v3-turbo-q5_0"
    assert passed.secondary.model == "small"
    assert passed.secondary.language == "zh"


def test_engine_override_remaps_both_profiles(monkeypatch):
    cfg = Config(
        primary=Profile(key="alt_r", model="small", language="en"),
        secondary=Profile(key="cmd_r", model="small", language="zh"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main(["--engine", "sherpa_onnx"])
    assert rc == 0
    passed = app_cls.call_args.args[0]
    assert passed.transcribe.engine == "sherpa_onnx"
    assert passed.primary.model == "qwen3-asr-0.6b"
    assert passed.secondary.model == "qwen3-asr-0.6b"


def test_engine_override_from_qwen_to_whisper_remaps(monkeypatch):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
        secondary=Profile(key="cmd_r", model="qwen3-asr-0.6b", language="zh"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main(["--engine", "whispercpp"])
    assert rc == 0
    passed = app_cls.call_args.args[0]
    assert passed.transcribe.engine == "whispercpp"
    assert passed.primary.model == "small"
    assert passed.secondary.model == "small"


def test_parser_accepts_engine_choices():
    p = cli._build_parser()
    for engine in ("whispercpp", "faster_whisper", "apple", "sherpa_onnx"):
        assert p.parse_args(["--engine", engine]).engine == engine
    with pytest.raises(SystemExit):
        p.parse_args(["--engine", "nope"])


def test_model_override_valid_turbo_overrides_primary_only(monkeypatch):
    cfg = Config(
        primary=Profile(key="alt_r", model="small", language="en"),
        secondary=Profile(key="cmd_r", model="small", language="zh"),
    )
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    app_cls = MagicMock()
    monkeypatch.setattr(cli, "App", app_cls)
    rc = cli.main(["-m", "large-v3-turbo-q5_0"])
    assert rc == 0
    passed = app_cls.call_args.args[0]
    assert passed.primary.model == "large-v3-turbo-q5_0"
    assert passed.secondary.model == "small"


def test_override_invalid_negative_threads_exits_1(monkeypatch, capsys):
    cfg = Config()
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    monkeypatch.setattr(cli, "App", MagicMock())
    rc = cli.main(["--threads", "-5"])
    assert rc == 1
    assert "config error:" in capsys.readouterr().err


def test_override_negative_gpu_device_exits_1(monkeypatch, capsys):
    cfg = Config()
    monkeypatch.setattr(cli, "load_config", lambda path: (cfg, None))
    monkeypatch.setattr(cli, "App", MagicMock())
    rc = cli.main(["--gpu-device", "-1"])
    assert rc == 1
    assert "config error:" in capsys.readouterr().err


def test_unknown_model_argparse_exits_2(monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda path: (Config(), None))
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["-m", "not-a-model"])
    assert excinfo.value.code == 2


def test_diagnose_uses_configured_engine_and_language(monkeypatch, capsys):
    cfg = Config(
        transcribe=TranscribeConfig(
            engine="sherpa_onnx", use_gpu=True, gpu_device=2, n_threads=3
        ),
        primary=Profile(key="alt_r", model="qwen3-asr-0.6b", language="en"),
    )
    fake_transcriber = MagicMock()
    fake_transcriber.transcribe.return_value = ""
    build = MagicMock(return_value={"alt_r": fake_transcriber})
    monkeypatch.setattr("speakinput.app._build_transcribers", build)
    recorder = MagicMock()
    recorder.stop.return_value = np.zeros(1600, dtype=np.float32)
    monkeypatch.setattr("speakinput.audio.AudioRecorder", lambda *a, **k: recorder)

    rc = cli._diagnose(cfg)
    assert rc == 0
    kwargs = build.call_args.kwargs
    assert kwargs["engine"] == "sherpa_onnx"
    assert kwargs["use_gpu"] is True
    assert kwargs["gpu_device"] == 2
    assert kwargs["n_threads"] == 3
    assert fake_transcriber.transcribe.call_args.kwargs["language"] == "en"


def test_help_lists_all_engines_and_models(capsys):
    try:
        cli.main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    out = capsys.readouterr().out
    for engine in ("whispercpp", "faster_whisper", "apple", "sherpa_onnx"):
        assert engine in out
    for model in (
        "tiny.en",
        "small",
        "large-v3",
        "large-v3-turbo",
        "large-v3-turbo-q5_0",
        "large-v3-turbo-q8_0",
        "qwen3-asr-0.6b",
    ):
        assert model in out
    assert "supported engines and models" in out
    assert "supported language codes" in out
    for code in ("auto", "en", "zh", "ja"):
        assert code in out


def test_save_config_writes_effective_overrides(tmp_path, capsys):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[profile.primary]\nmodel = "small"\nlanguage = "auto"\n',
        encoding="utf-8",
    )
    rc = cli.main(
        [
            "-c",
            str(cfg_path),
            "--engine",
            "sherpa_onnx",
            "-m",
            "qwen3-asr-0.6b",
            "-g",
            "ja",
            "--auto-stop-seconds",
            "1.5",
            "--save-config",
        ]
    )
    assert rc == 0
    assert f"config saved: {cfg_path}" in capsys.readouterr().err
    saved = Config.from_toml(cfg_path)
    saved.validate()
    assert saved.transcribe.engine == "sherpa_onnx"
    assert saved.primary.model == "qwen3-asr-0.6b"
    assert saved.primary.language == "ja"
    assert saved.audio.auto_stop_seconds == 1.5


def test_save_config_rejects_invalid_override_without_writing(tmp_path, capsys):
    cfg_path = tmp_path / "config.toml"
    original = '[profile.primary]\nmodel = "small"\n'
    cfg_path.write_text(original, encoding="utf-8")
    rc = cli.main(["-c", str(cfg_path), "--threads", "-3", "--save-config"])
    assert rc == 1
    assert "config error:" in capsys.readouterr().err
    assert cfg_path.read_text(encoding="utf-8") == original


def test_save_config_does_not_need_instance_lock(tmp_path, monkeypatch, capsys):
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setattr(
        cli,
        "acquire_instance_lock",
        lambda: (_ for _ in ()).throw(AssertionError("lock acquired")),
    )
    rc = cli.main(["-c", str(cfg_path), "--engine", "apple", "--save-config"])
    assert rc == 0
    assert "config saved:" in capsys.readouterr().err
    saved = Config.from_toml(cfg_path)
    assert saved.transcribe.engine == "apple"
