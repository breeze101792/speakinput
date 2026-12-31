"""Writer tests for the config TUI feature (T-0054, T-0055, T-0056).

Covers `save_config_preserving`, `_atomic_write`, and `save_config` plus the
editor's external-change conflict path.
"""

from __future__ import annotations

import json
import os
import stat
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from speakinput import config as config_mod
from speakinput import tui
from speakinput.config import (
    Config,
    Profile,
    _atomic_write,
    save_config,
    save_config_preserving,
    secondary_profile,
)
from tui_fakes import example_text


def _parse(path: Path) -> Config:
    return Config.from_dict(tomllib.loads(path.read_text(encoding="utf-8")))


def _parse_text(text: str) -> Config:
    return Config.from_dict(tomllib.loads(text))


def _toml_literal(value: object) -> str:
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value)


def _minimal_full() -> str:
    return Config(secondary=secondary_profile()).to_toml()


def _drop_section(text: str, header: str) -> str:
    lines = text.splitlines(keepends=True)
    start = None
    for index, line in enumerate(lines):
        if line.strip() == header:
            start = index
            break
    assert start is not None, header
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("["):
            end = index
            break
    return "".join(lines[:start] + lines[end:])


def _section_headers(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.startswith("[")]


def _insert_after_header(text: str, header: str, line: str) -> str:
    lines = text.splitlines(keepends=True)
    for index, current in enumerate(lines):
        if current.strip() == header:
            lines.insert(index + 1, line + "\n")
            return "".join(lines)
    raise AssertionError(header)


def _dotted_profile_document() -> str:
    cfg = Config(secondary=secondary_profile())
    lines: list[str] = []
    for name, profile in (
        ("primary", cfg.primary),
        ("secondary", cfg.secondary),
    ):
        assert profile is not None
        for key in (
            "key",
            "model",
            "language",
            "beam_size",
            "zh_conversion",
            "initial_prompt",
        ):
            lines.append(
                f"profile.{name}.{key} = "
                f"{_toml_literal(getattr(profile, key))}"
            )
    suffix = cfg.to_toml().split("[audio]", 1)[1]
    return "\n".join(lines) + "\n\n[audio]" + suffix


def _inline_profile_document(*, include_secondary: bool = True) -> str:
    cfg = Config(secondary=secondary_profile())
    parts = []

    def _table(profile: Profile) -> str:
        pairs = []
        for key in (
            "key",
            "model",
            "language",
            "beam_size",
            "zh_conversion",
            "initial_prompt",
        ):
            pairs.append(f"{key} = {_toml_literal(getattr(profile, key))}")
        return "{ " + ", ".join(pairs) + " }"

    parts.append(f"primary = {_table(cfg.primary)}")
    if include_secondary:
        assert cfg.secondary is not None
        parts.append(f"secondary = {_table(cfg.secondary)}")
    profile_line = "profile = { " + ", ".join(parts) + " }"
    suffix = cfg.to_toml().split("[audio]", 1)[1]
    return profile_line + "\n\n[audio]" + suffix


# --- T-0054: preservation on a write --------------------------------------


def test_change_one_key_only_changes_its_value_token(tmp_path):
    original = example_text()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, key="f12"))

    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")

    old_lines = original.splitlines()
    new_lines = out.splitlines()
    assert len(old_lines) == len(new_lines)
    diff = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
    assert len(diff) == 1
    old_line = old_lines[diff[0]]
    new_line = new_lines[diff[0]]
    old_prefix, _, old_suffix = old_line.partition('"alt_r"')
    new_prefix, _, new_suffix = new_line.partition('"f12"')
    assert old_prefix == new_prefix
    assert old_suffix == new_suffix
    assert "key = " in new_prefix

    # Comments, blank lines, commented-out keys and table order are intact.
    assert "# [profile.secondary]" in out
    assert '# key = "cmd_r"' in out
    assert "# zh_conversion" in out
    assert [line for line in new_lines if line.lstrip().startswith("#")] == [
        line for line in old_lines if line.lstrip().startswith("#")
    ]
    assert _section_headers(out) == _section_headers(original)
    assert new_lines.count("") >= old_lines.count("")

    # Absent keys stay absent.
    data = tomllib.loads(out)
    assert "zh_conversion" not in data["profile"]["primary"]
    assert "dead_mic_consecutive" not in data["audio"]
    assert "device" not in data["audio"]
    assert "engine" not in data["transcribe"]
    assert _parse_text(out) == changed
    assert out.endswith("\n") and not out.endswith("\n\n")
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_changed_absent_key_is_appended_at_end_of_its_table(tmp_path):
    original = example_text()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(
        cfg,
        primary=replace(cfg.primary, zh_conversion="off"),
        audio=replace(cfg.audio, device=3),
        transcribe=replace(cfg.transcribe, engine="apple"),
    )
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    lines = out.splitlines()

    def index_of(text: str) -> int:
        return lines.index(text)

    zh_idx = index_of('zh_conversion = "off"')
    primary_last_comment = index_of(
        "                            # to disable."
    )
    audio_header = index_of("[audio]")
    assert primary_last_comment < zh_idx < audio_header

    device_idx = index_of("device = 3")
    device_comment = index_of(
        "                            # use `speakinput --list-devices` "
        "to see indices"
    )
    inject_header = index_of("[inject]")
    assert device_comment < device_idx < inject_header

    engine_idx = index_of('engine = "apple"')
    transcribe_last_comment = index_of(
        "                            # the default leaves cores idle."
    )
    recovery_header = index_of("[recovery]")
    assert transcribe_last_comment < engine_idx < recovery_header

    data = tomllib.loads(out)
    assert data["profile"]["primary"]["zh_conversion"] == "off"
    assert data["audio"]["device"] == 3
    assert data["transcribe"]["engine"] == "apple"
    # Unchanged absent keys were not created.
    assert "use_gpu" not in data["transcribe"]
    assert "dead_mic_consecutive" not in data["audio"]
    assert _parse_text(out) == changed


def test_device_none_deletes_key_and_use_gpu_none_writes_auto(tmp_path):
    original = _insert_after_header(
        example_text(), "[audio]", "device = 3"
    )
    original = _insert_after_header(
        original, "[transcribe]", "use_gpu = true"
    )
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(
        cfg,
        audio=replace(cfg.audio, device=None),
        transcribe=replace(cfg.transcribe, use_gpu=None),
    )
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    data = tomllib.loads(out)
    assert "device" not in data["audio"]
    assert not any(
        line.startswith("device =") for line in out.splitlines()
    )
    assert data["transcribe"]["use_gpu"] == "auto"
    assert 'use_gpu = "auto"' in out
    assert "# device = null" in out
    # Remaining comments untouched.
    assert "# --- global audio / injection ---" in out
    assert _parse_text(out) == changed


def test_changed_float_writes_decimal_and_unchanged_int_literal_stays(tmp_path):
    original = example_text()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    assert cfg.audio.vad_min_speech_ms == 80.0

    other = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    save_config_preserving(other, target, original)
    out = target.read_text(encoding="utf-8")
    assert "vad_min_speech_ms = 80 " in out
    assert "vad_min_speech_ms = 80.0" not in out

    edited = replace(
        other,
        audio=replace(other.audio, vad_min_speech_ms=90.0),
    )
    save_config_preserving(edited, target, out)
    out2 = target.read_text(encoding="utf-8")
    assert "vad_min_speech_ms = 90.0" in out2
    assert _parse_text(out2) == edited


def test_noop_write_is_byte_identical_and_roundtrips(tmp_path):
    for name, text in (
        ("example.toml", example_text()),
        ("minimal.toml", _minimal_full()),
    ):
        target = tmp_path / name
        target.write_text(text, encoding="utf-8")
        cfg = _parse(target)
        save_config_preserving(cfg, target, text)
        assert target.read_text(encoding="utf-8") == text
        assert _parse(target) == cfg
        assert not list(tmp_path.glob(".*.tmp"))


def test_empty_original_creates_complete_document(tmp_path):
    target = tmp_path / "config.toml"
    target.write_text("", encoding="utf-8")
    cfg = Config()
    cfg.validate()
    save_config_preserving(cfg, target, "")
    out = target.read_text(encoding="utf-8")
    assert _section_headers(out) == [
        "[profile.primary]",
        "[audio]",
        "[inject]",
        "[transcribe]",
        "[recovery]",
    ]
    assert _parse_text(out) == cfg
    data = tomllib.loads(out)
    assert data["transcribe"]["use_gpu"] == "auto"
    assert "device" not in data["audio"]
    assert out.endswith("\n") and not out.endswith("\n\n")


def test_crlf_stays_crlf_on_write(tmp_path):
    original = example_text()
    crlf = original.replace("\n", "\r\n")
    target = tmp_path / "config.toml"
    target.write_bytes(crlf.encode("utf-8"))
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, key="f12"))
    save_config_preserving(changed, target, crlf)
    raw = target.read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")
    assert raw.endswith(b"\r\n") and not raw.endswith(b"\r\n\r\n")
    assert _parse_text(raw.decode("utf-8").replace("\r\n", "\n")) == changed


def _assert_all_crlf(raw: bytes) -> None:
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")


def _assert_all_lf(raw: bytes) -> None:
    assert b"\r" not in raw
    assert b"\n" in raw


def test_crlf_applies_to_appended_keys_and_created_tables(tmp_path):
    # Appended missing key (device) in a CRLF example.
    example_crlf = example_text().replace("\n", "\r\n")
    target = tmp_path / "append.toml"
    target.write_bytes(example_crlf.encode("utf-8"))
    cfg = _parse(target)
    changed = replace(cfg, audio=replace(cfg.audio, device=3))
    save_config_preserving(changed, target, example_crlf)
    raw = target.read_bytes()
    _assert_all_crlf(raw)
    assert b"device = 3\r\n" in raw
    assert _parse(target) == changed

    # Created missing [audio] table in a CRLF file.
    no_audio = _drop_section(_minimal_full(), "[audio]").replace(
        "\n", "\r\n"
    )
    target2 = tmp_path / "create-audio.toml"
    target2.write_bytes(no_audio.encode("utf-8"))
    cfg2 = _parse(target2)
    changed2 = replace(
        cfg2, audio=replace(cfg2.audio, silence_threshold=0.01)
    )
    save_config_preserving(changed2, target2, no_audio)
    raw2 = target2.read_bytes()
    _assert_all_crlf(raw2)
    assert b"[audio]\r\n" in raw2
    assert _parse(target2) == changed2

    # Created missing [profile.secondary] table in a CRLF file.
    no_secondary = Config().to_toml().replace("\n", "\r\n")
    target3 = tmp_path / "create-secondary.toml"
    target3.write_bytes(no_secondary.encode("utf-8"))
    cfg3 = _parse(target3)
    changed3 = replace(cfg3, secondary=secondary_profile())
    changed3.validate()
    save_config_preserving(changed3, target3, no_secondary)
    raw3 = target3.read_bytes()
    _assert_all_crlf(raw3)
    assert b"[profile.secondary]\r\n" in raw3
    assert _parse(target3) == changed3


def test_lf_files_stay_lf_after_appends_and_table_creation(tmp_path):
    example_lf = example_text()
    target = tmp_path / "append.toml"
    target.write_bytes(example_lf.encode("utf-8"))
    cfg = _parse(target)
    changed = replace(cfg, audio=replace(cfg.audio, device=3))
    save_config_preserving(changed, target, example_lf)
    _assert_all_lf(target.read_bytes())

    no_audio = _drop_section(_minimal_full(), "[audio]")
    target2 = tmp_path / "create-audio.toml"
    target2.write_bytes(no_audio.encode("utf-8"))
    cfg2 = _parse(target2)
    changed2 = replace(
        cfg2, audio=replace(cfg2.audio, silence_threshold=0.01)
    )
    save_config_preserving(changed2, target2, no_audio)
    _assert_all_lf(target2.read_bytes())

    no_secondary = Config().to_toml()
    target3 = tmp_path / "create-secondary.toml"
    target3.write_bytes(no_secondary.encode("utf-8"))
    cfg3 = _parse(target3)
    changed3 = replace(cfg3, secondary=secondary_profile())
    save_config_preserving(changed3, target3, no_secondary)
    _assert_all_lf(target3.read_bytes())


def test_trailing_whitespace_lines_dropped_last_content_spaces_kept(tmp_path):
    original = _minimal_full().rstrip("\n") + "\n  \n\t\n\n"
    target = tmp_path / "ws-lines.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert out.endswith("\n") and not out.endswith("\n\n")
    assert out.splitlines()[-1] == "busy_lock_timeout_s = 120.0"
    assert _parse_text(out) == changed

    spaced = (
        _minimal_full().rstrip("\n")
        + "   \n  \n\n"
    )
    target2 = tmp_path / "spaced-last.toml"
    target2.write_text(spaced, encoding="utf-8")
    cfg2 = _parse(target2)
    changed2 = replace(cfg2, primary=replace(cfg2.primary, beam_size=2))
    save_config_preserving(changed2, target2, spaced)
    out2 = target2.read_text(encoding="utf-8")
    assert out2.endswith("   \n")
    assert not out2.endswith("\n\n")
    assert out2.splitlines()[-1] == "busy_lock_timeout_s = 120.0   "
    assert _parse_text(out2) == changed2


def test_trailing_blank_lines_are_dropped_on_write(tmp_path):
    original = example_text().rstrip("\n") + "\n\n\n\n"
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, key="f12"))
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert out.endswith("\n")
    assert not out.endswith("\n\n")
    assert _parse_text(out) == changed


def test_dotted_key_scalar_edit(tmp_path):
    original = _dotted_profile_document()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, key="f12"))
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert 'profile.primary.key = "f12"' in out
    assert out.count('profile.primary.key') == 1
    assert _parse_text(out) == changed
    assert _section_headers(out) == _section_headers(original)


def test_inline_table_scalar_edit(tmp_path):
    original = _inline_profile_document()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, key="f12"))
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert 'profile = { primary = { key = "f12",' in out
    assert _parse_text(out) == changed


def test_creating_table_in_inline_table_raises_and_writes_nothing(tmp_path):
    original = _inline_profile_document(include_secondary=False)
    target = tmp_path / "config.toml"
    target.write_bytes(original.encode("utf-8"))
    cfg = _parse(target)
    changed = replace(cfg, secondary=secondary_profile())
    with pytest.raises(ValueError):
        save_config_preserving(changed, target, original)
    assert target.read_bytes() == original.encode("utf-8")
    assert not list(tmp_path.glob(".*.tmp"))


# --- T-0055: missing tables ------------------------------------------------


def test_missing_audio_table_appended_with_all_fields(tmp_path):
    original = _drop_section(_minimal_full(), "[audio]")
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(
        cfg, audio=replace(cfg.audio, silence_threshold=0.01)
    )
    changed.validate()
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert _section_headers(out)[-1] == "[audio]"
    assert out.rstrip().endswith('pause_media = true')
    data = tomllib.loads(out)
    assert set(data["audio"]) == {
        "sample_rate",
        "silence_threshold",
        "vad_noise_margin",
        "vad_min_speech_ms",
        "dead_mic_consecutive",
        "auto_stop_seconds",
        "prev_clip_window_seconds",
        "pause_media",
    }
    assert "device" not in data["audio"]
    assert _parse_text(out) == changed


def test_missing_primary_with_live_secondary_creates_after_secondary(tmp_path):
    original = _drop_section(_minimal_full(), "[profile.primary]")
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    changed.validate()
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    headers = _section_headers(out)
    assert headers.index("[profile.secondary]") < headers.index(
        "[profile.primary]"
    )
    assert headers.index("[profile.primary]") < headers.index("[audio]")
    assert headers == [
        "[profile.secondary]",
        "[profile.primary]",
        "[audio]",
        "[inject]",
        "[transcribe]",
        "[recovery]",
    ]
    data = tomllib.loads(out)
    assert set(data["profile"]["primary"]) == {
        "key",
        "model",
        "language",
        "beam_size",
        "zh_conversion",
        "initial_prompt",
    }
    assert data["profile"]["primary"]["beam_size"] == 2
    assert _parse_text(out) == changed


def test_missing_primary_without_any_profile_table_appends_at_end(tmp_path):
    original = Config().to_toml()
    original = _drop_section(original, "[profile.primary]")
    assert "[profile." not in original
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    changed.validate()
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    headers = _section_headers(out)
    assert headers == [
        "[audio]",
        "[inject]",
        "[transcribe]",
        "[recovery]",
        "[profile.primary]",
    ]
    assert headers.index("[profile.primary]") > headers.index("[recovery]")
    data = tomllib.loads(out)
    assert set(data["profile"]["primary"]) == {
        "key",
        "model",
        "language",
        "beam_size",
        "zh_conversion",
        "initial_prompt",
    }
    assert data["profile"]["primary"]["beam_size"] == 2
    assert _parse_text(out) == changed


def test_missing_secondary_table_attached_after_primary_comments(tmp_path):
    original = """[profile.primary]
key = "alt_r"
model = "small"
language = "auto"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""
# comment trailing the primary table

[audio]
sample_rate = 16000
"""
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(
        cfg,
        transcribe=replace(cfg.transcribe, engine="sherpa_onnx"),
        primary=replace(cfg.primary, model="qwen3-asr-0.6b"),
        secondary=replace(secondary_profile(), model="qwen3-asr-0.6b"),
    )
    changed.validate()
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    comment_idx = out.index("# comment trailing the primary table")
    sec_idx = out.index("[profile.secondary]")
    audio_idx = out.index("[audio]")
    assert comment_idx < sec_idx < audio_idx
    assert out.index("[profile.primary]") < comment_idx
    data = tomllib.loads(out)
    assert set(data["profile"]["secondary"]) == {
        "key",
        "model",
        "language",
        "beam_size",
        "zh_conversion",
        "initial_prompt",
    }
    assert data["profile"]["secondary"]["model"] == "qwen3-asr-0.6b"
    assert _parse_text(out) == changed


def test_multiple_missing_root_tables_appended_in_canonical_order(tmp_path):
    original = "# just a comment\n"
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    changed.validate()
    save_config_preserving(changed, target, original)
    out = target.read_text(encoding="utf-8")
    assert out.startswith("# just a comment\n")
    assert _section_headers(out) == [
        "[profile.primary]",
        "[audio]",
        "[inject]",
        "[transcribe]",
        "[recovery]",
    ]
    assert _parse_text(out) == changed


# --- T-0056: atomic write, save_config, conflict --------------------------


def test_atomic_write_mode_temp_cleanup_and_return_value(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)
    mkstemp_calls: list[Path] = []
    real_mkstemp = config_mod.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        mkstemp_calls.append(Path(kwargs.get("dir", ".")))
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(config_mod.tempfile, "mkstemp", recording_mkstemp)

    written = _atomic_write(target, "new\n")
    assert written == target
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert mkstemp_calls == [tmp_path]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]

    fresh = tmp_path / "fresh.toml"
    _atomic_write(fresh, "x\n")
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "config.toml",
        "fresh.toml",
    ]


def test_atomic_write_preserves_symlink_and_updates_target(tmp_path):
    real = tmp_path / "real.toml"
    real.write_text("old\n", encoding="utf-8")
    os.chmod(real, 0o640)
    link = tmp_path / "link.toml"
    link.symlink_to(real)

    written = _atomic_write(link, "via link\n")
    assert written == link
    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == "via link\n"
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "link.toml",
        "real.toml",
    ]


def test_atomic_write_expands_home_and_handles_relative_paths(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    written = _atomic_write(Path("~/sub/config.toml"), "home\n")
    expected = home / "sub" / "config.toml"
    assert written == expected
    assert expected.read_text(encoding="utf-8") == "home\n"

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    relative = _atomic_write(Path("relative.toml"), "rel\n")
    assert relative == Path("relative.toml")
    assert (work / "relative.toml").read_text(encoding="utf-8") == "rel\n"
    assert sorted(p.name for p in work.iterdir()) == ["relative.toml"]


def test_atomic_write_cleans_temp_on_error(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    target.write_text("old\n", encoding="utf-8")

    def _fail(*args, **kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(config_mod.os, "replace", _fail)
    with pytest.raises(OSError, match="replace failed"):
        _atomic_write(target, "new\n")
    assert target.read_text(encoding="utf-8") == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["config.toml"]


def test_save_config_returns_path_and_cli_prints_supplied_path(
    tmp_path, capsys
):
    target = tmp_path / "config.toml"
    assert save_config(Config(), target) == target
    assert target.exists()
    assert not list(tmp_path.glob(".*.tmp"))

    cli_target = tmp_path / "cli-config.toml"
    from speakinput import cli

    rc = cli.main(["--save-config", "-c", str(cli_target)])
    assert rc == 0
    err = capsys.readouterr().err
    assert f"config saved: {cli_target}" in err
    assert cli_target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cli-config.toml",
        "config.toml",
    ]


def test_editor_save_refuses_external_byte_change_including_crlf(tmp_path):
    original = _minimal_full()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    editor.set_value("profile.primary.beam_size", 2)
    original_bytes = editor.original_bytes

    external = original.replace("\n", "\r\n").encode("utf-8")
    target.write_bytes(external)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.FAILED
    assert outcome.message == (
        "config file changed on disk; reopen with --tui to reload"
    )
    assert outcome.field_path is None
    assert outcome.written is None
    assert target.read_bytes() == external
    assert editor.dirty is True
    assert editor.original_bytes == original_bytes
    assert editor.draft_value("profile.primary.beam_size") == 2

    # The reverse direction: a CRLF file refused after an LF-only edit.
    crlf_original = original.replace("\n", "\r\n")
    target2 = tmp_path / "crlf.toml"
    target2.write_text(crlf_original, encoding="utf-8", newline="")
    editor2 = tui.ConfigEditor.load(target2)
    editor2.set_value("profile.primary.beam_size", 2)
    lf_external = crlf_original.replace("\r\n", "\n").encode("utf-8")
    target2.write_bytes(lf_external)
    outcome2 = editor2.save()
    assert outcome2.kind is tui.SaveKind.FAILED
    assert outcome2.message == (
        "config file changed on disk; reopen with --tui to reload"
    )
    assert target2.read_bytes() == lf_external
    assert editor2.dirty is True


def test_editor_save_readback_oserror_fails_and_keeps_snapshot(
    tmp_path, monkeypatch
):
    original = _minimal_full()
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    editor.set_value("profile.primary.beam_size", 2)
    baseline = editor.original
    snapshot = editor.original_bytes
    real_read_bytes = Path.read_bytes
    calls = {"n": 0}

    def fake_read_bytes(self):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("read-back exploded")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    outcome = editor.save()
    assert calls["n"] == 2
    assert outcome.kind is tui.SaveKind.FAILED
    assert "read-back exploded" in outcome.message
    assert outcome.field_path is None
    assert outcome.written is None
    assert editor.dirty is True
    assert editor.original == baseline
    assert editor.original_bytes == snapshot
    assert editor.draft_value("profile.primary.beam_size") == 2
    assert "beam_size = 2" in target.read_text(encoding="utf-8")


def test_editor_save_roundtrip_mismatch_raises_and_writes_nothing(
    tmp_path, monkeypatch
):
    original = _minimal_full()
    target = tmp_path / "config.toml"
    target.write_bytes(original.encode("utf-8"))
    cfg = _parse(target)
    changed = replace(cfg, primary=replace(cfg.primary, beam_size=2))
    real_from_dict = Config.from_dict
    calls = {"n": 0}

    def fake_from_dict(data):
        calls["n"] += 1
        result = real_from_dict(data)
        if calls["n"] == 2:
            return replace(
                result,
                audio=replace(result.audio, sample_rate=12345),
            )
        return result

    monkeypatch.setattr(Config, "from_dict", classmethod(
        lambda cls, data: fake_from_dict(data)
    ))
    with pytest.raises(
        ValueError,
        match="internal error: preserved write did not round-trip",
    ):
        save_config_preserving(changed, target, original)
    assert calls["n"] == 2
    assert target.read_bytes() == original.encode("utf-8")
    assert not list(tmp_path.glob(".*.tmp"))
