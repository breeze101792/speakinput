"""Tests for the startup dependency preflight check."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from speakinput.config import Config, Profile, TranscribeConfig
from speakinput.preflight import Check, required_ok, run_preflight


class FakeOpenCC:
    directions: list[str] = []

    def __init__(self, direction: str) -> None:
        FakeOpenCC.directions.append(direction)


@pytest.fixture(autouse=True)
def _fake_runtime(monkeypatch):
    """Keep core imports and engine availability green per test."""
    FakeOpenCC.directions = []
    imported: list[str] = []

    def fake_import(name: str):
        imported.append(name)
        if name == "opencc":
            return SimpleNamespace(OpenCC=FakeOpenCC)
        if name == "speakinput.transcriber":
            return SimpleNamespace(engine_available=lambda engine: (True, None))
        return SimpleNamespace()

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    return imported


def test_run_preflight_all_ok_lists_every_check():
    config = Config(primary=Profile(language="zh", zh_conversion="traditional"))
    checks = run_preflight(config)
    assert all(c.ok for c in checks)
    names = [c.name for c in checks]
    for module in ("numpy", "sounddevice", "pyperclip", "platformdirs", "pynput"):
        assert module in names
    assert "engine:whispercpp" in names
    assert "opencc" in names
    assert required_ok(checks)


def test_missing_core_module_reported_with_remedy(monkeypatch):
    def fake_import(name: str):
        if name == "numpy":
            raise ImportError("No module named 'numpy'")
        if name == "speakinput.transcriber":
            return SimpleNamespace(engine_available=lambda engine: (True, None))
        return SimpleNamespace(OpenCC=FakeOpenCC)

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    checks = run_preflight(Config(primary=Profile()))
    numpy_check = next(c for c in checks if c.name == "numpy")
    assert not numpy_check.ok
    assert "ImportError" in numpy_check.detail
    assert "pip install" in numpy_check.remedy


def test_missing_opencc_fails_when_zh_conversion_enabled(monkeypatch):
    def fake_import(name: str):
        if name == "opencc":
            raise ImportError("No module named 'opencc'")
        if name == "speakinput.transcriber":
            return SimpleNamespace(engine_available=lambda engine: (True, None))
        return SimpleNamespace()

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    checks = run_preflight(
        Config(primary=Profile(zh_conversion="traditional"))
    )
    opencc_check = next(c for c in checks if c.name == "opencc")
    assert not opencc_check.ok
    assert "No module named 'opencc'" in opencc_check.detail
    assert "pip install" in opencc_check.remedy


def test_opencc_not_needed_when_all_profiles_off(_fake_runtime):
    config = Config(
        primary=Profile(zh_conversion="off"),
        secondary=Profile(key="cmd_r", zh_conversion="off"),
    )
    checks = run_preflight(config)
    opencc_check = next(c for c in checks if c.name == "opencc")
    assert opencc_check.ok
    assert "not needed" in opencc_check.detail
    assert "opencc" not in _fake_runtime


def test_opencc_builds_only_the_needed_directions():
    config = Config(
        primary=Profile(zh_conversion="traditional"),
        secondary=Profile(key="cmd_r", zh_conversion="simplified"),
    )
    run_preflight(config)
    assert FakeOpenCC.directions == ["s2t", "t2s"]


def test_unavailable_engine_is_a_warning_not_a_required_failure(monkeypatch):
    def fake_import(name: str):
        if name == "speakinput.transcriber":
            return SimpleNamespace(
                engine_available=lambda engine: (False, "sherpa_onnx is not installed")
            )
        return SimpleNamespace(OpenCC=FakeOpenCC)

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    config = Config(
        primary=Profile(model="qwen3-asr-0.6b", zh_conversion="off"),
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
    )
    checks = run_preflight(config)
    engine_check = next(c for c in checks if c.name == "engine:sherpa_onnx")
    assert not engine_check.ok
    assert not engine_check.required
    assert "sherpa_onnx is not installed" in engine_check.detail
    assert "falls back" in engine_check.detail
    assert "[sherpa]" in engine_check.remedy
    assert required_ok(checks)


def test_engine_check_reports_transcriber_import_error_instead_of_raising(monkeypatch):
    def fake_import(name: str):
        if name == "speakinput.transcriber":
            raise ModuleNotFoundError("No module named 'numpy'")
        return SimpleNamespace(OpenCC=FakeOpenCC)

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    checks = run_preflight(Config(primary=Profile(zh_conversion="off")))
    engine_check = next(c for c in checks if c.name == "engine:whispercpp")
    assert not engine_check.ok
    assert engine_check.required
    assert "No module named 'numpy'" in engine_check.detail


def test_whispercpp_unavailable_is_required(monkeypatch):
    def fake_import(name: str):
        if name == "speakinput.transcriber":
            return SimpleNamespace(
                engine_available=lambda engine: (False, "pywhispercpp is not installed")
            )
        return SimpleNamespace(OpenCC=FakeOpenCC)

    monkeypatch.setattr(
        "speakinput.preflight._import_module", fake_import
    )
    checks = run_preflight(Config(primary=Profile(zh_conversion="off")))
    engine_check = next(c for c in checks if c.name == "engine:whispercpp")
    assert not engine_check.ok
    assert engine_check.required
    assert not required_ok(checks)


def test_check_deps_cli_ok(monkeypatch, tmp_path, capsys):
    from speakinput import cli

    cfg = tmp_path / "config.toml"
    cfg.write_text("[profile.primary]\nzh_conversion = \"off\"\n")
    monkeypatch.setattr(
        "speakinput.preflight.run_preflight",
        lambda config: [Check("numpy", True, "imported")],
    )
    rc = cli.main(["--check-deps", "--config", str(cfg)])
    assert rc == 0
    assert "[deps] ok   numpy: imported" in capsys.readouterr().out


def test_check_deps_cli_failure_returns_1(monkeypatch, tmp_path, capsys):
    from speakinput import cli

    cfg = tmp_path / "config.toml"
    cfg.write_text("[profile.primary]\nzh_conversion = \"off\"\n")
    monkeypatch.setattr(
        "speakinput.preflight.run_preflight",
        lambda config: [
            Check("opencc", False, "ImportError: missing", "pip install -e .")
        ],
    )
    rc = cli.main(["--check-deps", "--config", str(cfg)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "[deps] FAIL opencc: ImportError: missing" in out
    assert "fix: pip install -e ." in out


def test_check_deps_cli_warning_still_returns_0(monkeypatch, tmp_path, capsys):
    from speakinput import cli

    cfg = tmp_path / "config.toml"
    cfg.write_text("[profile.primary]\nzh_conversion = \"off\"\n")
    monkeypatch.setattr(
        "speakinput.preflight.run_preflight",
        lambda config: [
            Check("engine:sherpa_onnx", False, "missing", "pip install", required=False)
        ],
    )
    rc = cli.main(["--check-deps", "--config", str(cfg)])
    assert rc == 0
    assert "[deps] warn engine:sherpa_onnx: missing" in capsys.readouterr().out


def test_check_deps_cli_config_error_returns_2(tmp_path, capsys):
    from speakinput import cli

    cfg = tmp_path / "config.toml"
    cfg.write_text("not = [valid toml")
    rc = cli.main(["--check-deps", "--config", str(cfg)])
    assert rc == 2
    assert "config error:" in capsys.readouterr().err


def test_check_deps_runs_before_edit_config(monkeypatch, tmp_path, capsys):
    from speakinput import cli

    cfg = tmp_path / "config.toml"
    cfg.write_text("[profile.primary]\nzh_conversion = \"off\"\n")
    monkeypatch.setattr(
        "speakinput.preflight.run_preflight",
        lambda config: [Check("numpy", True, "imported")],
    )
    monkeypatch.setattr(
        "speakinput.cli._edit_config",
        lambda *a, **kw: pytest.fail("editor must not open"),
    )
    assert cli.main(["--check-deps", "--config", str(cfg), "-C"]) == 0


