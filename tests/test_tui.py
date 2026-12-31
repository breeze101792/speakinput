"""Host tests for MOD-0006 `tui.py` (T-0046..T-0053, T-0058).

The view tests drive `_run_view` on the fake screen from `tui_fakes`.
"""

from __future__ import annotations

import builtins
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import pytest

from speakinput import config as config_mod
from speakinput import tui
from speakinput.config import (
    VALID_ENGINES,
    VALID_HOTKEYS,
    VALID_INJECT_BACKENDS,
    VALID_ZH_CONVERSION,
    AudioConfig,
    Config,
    InjectConfig,
    Profile,
    RecoveryConfig,
    TranscribeConfig,
    primary_profile,
    secondary_profile,
)
from speakinput.languages import VALID_LANGUAGES
from speakinput.models import ENGINES, models_for
from tui_fakes import (
    FakeScreen,
    Resize,
    drive_view,
    run_tui_fake,
    write_editor,
)


SPEC = tui.FieldSpec
KIND = tui.FieldKind
SECTION_PRIMARY = tui.SECTION_PRIMARY
SECTION_SECONDARY = tui.SECTION_SECONDARY
SECTION_AUDIO = tui.SECTION_AUDIO
SECTION_INJECT = tui.SECTION_INJECT
SECTION_TRANSCRIBE = tui.SECTION_TRANSCRIBE
SECTION_RECOVERY = tui.SECTION_RECOVERY


def _spec(path: str) -> tui.FieldSpec:
    return next(spec for spec in tui.CATALOG if spec.path == path)


def _minimal_full() -> str:
    return Config(secondary=secondary_profile()).to_toml()


def _editor(tmp_path: Path, text: str):
    return write_editor(tmp_path, text)


def _editor_no_secondary(tmp_path: Path, **overrides) -> tui.ConfigEditor:
    cfg = Config(**overrides)
    return _editor(tmp_path, cfg.to_toml())


def _replace_line(text: str, prefix: str, replacement: str) -> str:
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = replacement + "\n"
            return "".join(lines)
    raise AssertionError(f"no line starts with {prefix!r}")


def _patch_draft_config(monkeypatch, cfg: Config) -> None:
    """Defensive-test seam: inject a draft Config that typed load rejects.

    Only the two unreachable states (use_gpu = 1 and a string beam_size) need
    this; every loadable validation branch loads through ConfigEditor.load().
    """
    monkeypatch.setattr(
        tui.ConfigEditor, "config", property(lambda self: cfg)
    )


# --- T-0046: catalog completeness, kinds, order, bounds -------------------


def test_catalog_matches_dataclass_leaves():
    leaf_paths = set()
    for cls, section in (
        (Profile, SECTION_PRIMARY),
        (Profile, SECTION_SECONDARY),
        (AudioConfig, SECTION_AUDIO),
        (InjectConfig, SECTION_INJECT),
        (TranscribeConfig, SECTION_TRANSCRIBE),
        (RecoveryConfig, SECTION_RECOVERY),
    ):
        for field in fields(cls):
            leaf_paths.add(f"{section}.{field.name}")
    data_specs = [
        spec for spec in tui.CATALOG if spec.kind is not KIND.SECONDARY
    ]
    paths = [spec.path for spec in data_specs]
    assert len(paths) == len(set(paths))
    assert set(paths) == leaf_paths
    assert [
        spec.path for spec in tui.CATALOG if spec.kind is KIND.SECONDARY
    ] == ["profile.secondary.enabled"]
    assert len(tui.CATALOG) == 38


def test_catalog_kinds_order_and_links_match_ui_section_4():
    expected = [
        (SECTION_PRIMARY, "key", KIND.PICKER),
        (SECTION_PRIMARY, "model", KIND.PICKER),
        (SECTION_PRIMARY, "language", KIND.PICKER),
        (SECTION_PRIMARY, "beam_size", KIND.INT),
        (SECTION_PRIMARY, "zh_conversion", KIND.PICKER),
        (SECTION_PRIMARY, "initial_prompt", KIND.TEXT),
        (SECTION_SECONDARY, "enabled", KIND.SECONDARY),
        (SECTION_SECONDARY, "key", KIND.PICKER),
        (SECTION_SECONDARY, "model", KIND.PICKER),
        (SECTION_SECONDARY, "language", KIND.PICKER),
        (SECTION_SECONDARY, "beam_size", KIND.INT),
        (SECTION_SECONDARY, "zh_conversion", KIND.PICKER),
        (SECTION_SECONDARY, "initial_prompt", KIND.TEXT),
        (SECTION_AUDIO, "device", KIND.OPT_INT),
        (SECTION_AUDIO, "sample_rate", KIND.INT),
        (SECTION_AUDIO, "silence_threshold", KIND.FLOAT),
        (SECTION_AUDIO, "vad_noise_margin", KIND.FLOAT),
        (SECTION_AUDIO, "vad_min_speech_ms", KIND.FLOAT),
        (SECTION_AUDIO, "dead_mic_consecutive", KIND.INT),
        (SECTION_AUDIO, "auto_stop_seconds", KIND.FLOAT),
        (SECTION_AUDIO, "prev_clip_window_seconds", KIND.FLOAT),
        (SECTION_AUDIO, "pause_media", KIND.BOOL),
        (SECTION_INJECT, "restore_clipboard_ms", KIND.INT),
        (SECTION_INJECT, "trailing_space", KIND.BOOL),
        (SECTION_INJECT, "backend", KIND.PICKER),
        (SECTION_TRANSCRIBE, "engine", KIND.PICKER),
        (SECTION_TRANSCRIBE, "use_gpu", KIND.TRI_STATE),
        (SECTION_TRANSCRIBE, "gpu_device", KIND.INT),
        (SECTION_TRANSCRIBE, "n_threads", KIND.INT),
        (SECTION_RECOVERY, "transcribe_retries", KIND.INT),
        (SECTION_RECOVERY, "transcribe_backoff_s", KIND.FLOAT),
        (SECTION_RECOVERY, "mic_failover_scan", KIND.BOOL),
        (SECTION_RECOVERY, "mic_open_retries", KIND.INT),
        (SECTION_RECOVERY, "injector_fallback", KIND.BOOL),
        (SECTION_RECOVERY, "listener_restart_min_interval_s", KIND.FLOAT),
        (SECTION_RECOVERY, "transcribe_timeout_s", KIND.FLOAT),
        (SECTION_RECOVERY, "inject_timeout_s", KIND.FLOAT),
        (SECTION_RECOVERY, "busy_lock_timeout_s", KIND.FLOAT),
    ]
    actual = [
        (spec.section, spec.key, spec.kind) for spec in tui.CATALOG
    ]
    assert actual == expected
    for spec in tui.CATALOG:
        assert spec.path == f"{spec.section}.{spec.key}"
        assert spec.label == spec.key
        assert spec.help.strip()


def test_field_default_matches_dataclass_and_profile_defaults():
    primary = primary_profile()
    secondary = secondary_profile()
    sections = {
        SECTION_AUDIO: AudioConfig(),
        SECTION_INJECT: InjectConfig(),
        SECTION_TRANSCRIBE: TranscribeConfig(),
        SECTION_RECOVERY: RecoveryConfig(),
    }
    for spec in tui.CATALOG:
        if spec.kind is KIND.SECONDARY:
            expected: object = False
        elif spec.section == SECTION_PRIMARY:
            expected = getattr(primary, spec.key)
        elif spec.section == SECTION_SECONDARY:
            expected = getattr(secondary, spec.key)
        else:
            expected = getattr(sections[spec.section], spec.key)
        assert tui.field_default(spec) == expected, spec.path


def test_numeric_bounds_accepted_by_validate_and_out_of_bound_refused():
    for spec in tui.CATALOG:
        if spec.kind not in (KIND.INT, KIND.FLOAT, KIND.OPT_INT):
            continue
        assert spec.min_value is not None and spec.max_value is not None
        for bound in (spec.min_value, spec.max_value):
            if spec.kind is KIND.FLOAT:
                value: object = float(bound)
            else:
                value = int(bound)
            cfg = tui.replace_field(Config(), spec.path, value)
            cfg.validate()
            assert tui.parse_input(spec, str(value)) == value or (
                spec.kind is KIND.FLOAT
                and tui.parse_input(spec, str(value)) == float(value)
            )
        low = int(spec.min_value) - 1
        high = int(spec.max_value) + 1
        for text in (str(low), str(high)):
            with pytest.raises(ValueError):
                tui.parse_input(spec, text)
        if spec.kind is KIND.FLOAT:
            for text in (repr(float(spec.min_value) - 1),
                         repr(float(spec.max_value) + 1)):
                with pytest.raises(ValueError):
                    tui.parse_input(spec, text)


# --- T-0047: pickers, notes and the apple/unknown engine guards -----------


def test_picker_choices_and_notes_match_validation_tuples():
    base = Config()
    static = (
        ("transcribe.engine", VALID_ENGINES),
        ("profile.primary.language", VALID_LANGUAGES),
        ("profile.primary.key", VALID_HOTKEYS),
        ("profile.primary.zh_conversion", VALID_ZH_CONVERSION),
        ("inject.backend", VALID_INJECT_BACKENDS),
        ("profile.secondary.enabled", ()),
    )
    for path, expected in static:
        spec = _spec(path)
        if spec.kind is KIND.SECONDARY:
            assert tui.field_choices(spec, base) == ()
            assert tui.field_notes(spec, base) == ()
            continue
        assert tui.field_choices(spec, base) == expected
        notes = tui.field_notes(spec, base)
        assert len(notes) == len(expected)
        assert tuple(option for option, _ in notes) == expected
        assert all(note for _, note in notes)

    use_gpu = _spec("transcribe.use_gpu")
    assert tui.field_choices(use_gpu, base) == ("auto", "true", "false")
    notes = tui.field_notes(use_gpu, base)
    assert [option for option, _ in notes] == ["auto", "true", "false"]
    assert all(note for _, note in notes)

    model = _spec("profile.primary.model")
    for engine in ENGINES:
        cfg = Config(transcribe=TranscribeConfig(engine=engine))
        expected = () if engine == "apple" else models_for(engine)
        assert tui.field_choices(model, cfg) == expected
        model_notes = tui.field_notes(model, cfg)
        assert len(model_notes) == len(expected)
        assert tuple(option for option, _ in model_notes) == expected
        if engine == "whispercpp":
            notes_map = dict(model_notes)
            assert notes_map["tiny.en"] == "English-only"
            assert notes_map["small"] == "multilingual"
            assert (
                notes_map["large-v3-turbo-q5_0"]
                == "multilingual, quantised"
            )
        if engine == "sherpa_onnx":
            assert dict(model_notes)["qwen3-asr-0.6b"] == "multilingual"
        if engine == "faster_whisper":
            assert dict(model_notes)["small.en"] == "English-only"

    assert tui.field_choices(_spec("audio.sample_rate"), base) == ()
    assert tui.field_notes(_spec("audio.sample_rate"), base) == ()


def test_picker_cycles_with_wrap_and_enters_out_of_list_value(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    path = "profile.primary.language"
    editor.set_value(path, VALID_LANGUAGES[0])
    seen = [editor.draft_value(path)]
    for _ in range(len(VALID_LANGUAGES)):
        editor.set_value(path, editor.next_value(path, 1))
        seen.append(editor.draft_value(path))
    assert seen == list(VALID_LANGUAGES) + [VALID_LANGUAGES[0]]
    editor.set_value(path, VALID_LANGUAGES[0])
    assert editor.next_value(path, -1) == VALID_LANGUAGES[-1]

    text = _replace_line(
        _minimal_full(),
        "language = ",
        'language = "weird"',
    )
    weird = _editor(tmp_path / "weird", text)
    assert weird.next_value(path, 1) == VALID_LANGUAGES[0]
    assert weird.next_value(path, -1) == VALID_LANGUAGES[-1]

    # View Left/Right on an out-of-list loaded value: first / last.
    weird.focus(path)
    code, _screen, _ = drive_view(monkeypatch, weird, [261], stop=True)
    assert code is None
    assert weird.draft_value(path) == VALID_LANGUAGES[0]

    weird2 = _editor(tmp_path / "weird2", text)
    weird2.focus(path)
    code, _screen, _ = drive_view(monkeypatch, weird2, [260], stop=True)
    assert code is None
    assert weird2.draft_value(path) == VALID_LANGUAGES[-1]


def test_picker_popup_enter_accepts_and_esc_cancels(tmp_path, monkeypatch):
    path = "profile.primary.language"
    editor = _editor(tmp_path, _minimal_full())
    editor.focus(path)
    code, _screen, _ = drive_view(
        monkeypatch, editor, ["\n", "j", "\n"], stop=True
    )
    assert code is None
    assert editor.draft_value(path) == VALID_LANGUAGES[1]

    editor2 = _editor(tmp_path / "esc", _minimal_full())
    editor2.focus(path)
    code, screen, _ = drive_view(
        monkeypatch, editor2, ["\n", "j", "\x1b"], stop=True
    )
    assert code is None
    assert editor2.draft_value(path) == VALID_LANGUAGES[0]
    assert editor2.dirty is False


def test_set_value_refuses_picker_value_outside_list(tmp_path):
    editor = _editor(tmp_path, _minimal_full())
    path = "profile.primary.language"
    before = editor.draft_value(path)
    with pytest.raises(ValueError):
        editor.set_value(path, "klingon")
    assert editor.draft_value(path) == before
    with pytest.raises(ValueError):
        editor.set_value("profile.primary.nope", "x")
    with pytest.raises(ValueError):
        editor.set_value(path, 1)


def test_apple_engine_disables_model_row_and_preserves_stored_model(
    tmp_path, monkeypatch
):
    cfg = Config(
        transcribe=TranscribeConfig(engine="apple"),
        primary=primary_profile(),
    )
    text = cfg.to_toml()
    target = tmp_path / "config.toml"
    target.write_text(text, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    model_spec = _spec("profile.primary.model")
    assert tui.field_choices(model_spec, editor.config) == ()
    assert (
        tui.format_value(
            model_spec,
            editor.draft_value("profile.primary.model"),
            editor.config,
        )
        == "ignored (apple)"
    )

    editor.focus("profile.primary.model")
    code, screen, _ = drive_view(monkeypatch, editor, ["l"], stop=True)
    assert code is None
    assert "model is ignored while engine is apple" in screen.line(22)
    assert editor.draft_value("profile.primary.model") == "small"

    editor.focus("profile.primary.model")
    code, screen, _ = drive_view(monkeypatch, editor, ["\n"], stop=True)
    assert code is None
    assert "model is ignored while engine is apple" in screen.line(22)
    assert "Up/Down move" in screen.line(23)
    assert "+ model" not in "\n".join(screen.lines())

    editor.set_value("profile.primary.beam_size", 2)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert 'model = "small"' in out
    assert Config.from_dict(tomllib.loads(out)).primary.model == "small"


def test_unknown_engine_has_empty_model_choices_and_no_models_for_call(
    tmp_path, monkeypatch
):
    cfg = Config(transcribe=TranscribeConfig(engine="nope"))
    text = cfg.to_toml()
    target = tmp_path / "config.toml"
    target.write_text(text, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    model_spec = _spec("profile.primary.model")
    assert tui.field_choices(model_spec, editor.config) == ()
    assert tui.field_notes(model_spec, editor.config) == ()

    real_models_for = tui.models_for

    def guarded(engine: str):
        if engine not in ENGINES:
            raise AssertionError(f"models_for called with {engine!r}")
        return real_models_for(engine)

    monkeypatch.setattr(tui, "models_for", guarded)
    # initialize_view() focuses transcribe.engine; jump to Primary and model.
    code, screen, _ = drive_view(
        monkeypatch, editor, ["1", "j", "\n"], stop=True
    )
    assert code is None
    assert editor.active_path == "profile.primary.model"
    assert editor.draft_value("profile.primary.model") == "small"
    assert "+ model " not in "\n".join(screen.lines())
    assert "Up/Down move" in screen.line(23)
    with pytest.raises(ValueError):
        editor.set_value("transcribe.engine", "nope")


# --- T-0048: booleans and the three-state use_gpu picker ------------------


BAKE_BOOL_FIELDS = (
    "audio.pause_media",
    "inject.trailing_space",
    "recovery.mic_failover_scan",
    "recovery.injector_fallback",
)


@pytest.mark.parametrize("path", BAKE_BOOL_FIELDS)
def test_bool_rows_toggle_and_format(tmp_path, monkeypatch, path):
    spec = _spec(path)
    assert tui.format_value(spec, True, Config()) == "[x]"
    assert tui.format_value(spec, False, Config()) == "[ ]"

    for key, expected in (("\n", False), (" ", False), ("h", False)):
        editor = _editor(
            tmp_path / str(expected) / key.encode().hex(), _minimal_full()
        )
        editor.focus(path)
        code, _screen, _ = drive_view(monkeypatch, editor, [key], stop=True)
        assert code is None
        assert editor.draft_value(path) is expected

    editor = _editor(tmp_path / "right", _minimal_full())
    editor.set_value(path, False)
    editor.focus(path)
    code, _screen, _ = drive_view(monkeypatch, editor, ["l"], stop=True)
    assert code is None
    assert editor.draft_value(path) is True

    keyed = _editor(tmp_path / "arrows", _minimal_full())
    keyed.focus(path)
    code, _screen, _ = drive_view(monkeypatch, keyed, [260], stop=True)
    assert code is None
    assert keyed.draft_value(path) is False
    keyed.set_value(path, False)
    code, _screen, _ = drive_view(monkeypatch, keyed, [261], stop=True)
    assert code is None
    assert keyed.draft_value(path) is True


def test_enabled_bool_row_toggles_enter_space_left_right(
    tmp_path, monkeypatch
):
    path = "profile.secondary.enabled"
    spec = _spec(path)
    assert tui.format_value(spec, False, Config()) == "[ ]"
    assert tui.format_value(spec, True, Config()) == "[x]"

    for key in ("\n", " ", "l"):
        editor = _editor_no_secondary(tmp_path / key.encode().hex())
        editor.focus(path)
        code, _screen, _ = drive_view(monkeypatch, editor, [key], stop=True)
        assert code is None
        assert editor.draft_value(path) is True

    editor = _editor_no_secondary(tmp_path / "off")
    editor.set_value(path, True)
    editor.focus(path)
    code, _screen, _ = drive_view(monkeypatch, editor, ["h"], stop=True)
    assert code is None
    assert editor.draft_value(path) is False


def test_use_gpu_tri_state_cycles_formats_and_popup(tmp_path, monkeypatch):
    path = "transcribe.use_gpu"
    spec = _spec(path)
    editor = _editor(tmp_path, _minimal_full())
    for current, forward, backward in (
        (None, True, False),
        (True, False, None),
        (False, None, True),
    ):
        editor.set_value(path, current)
        assert editor.next_value(path, 1) is forward
        assert editor.next_value(path, -1) is backward
    for value, expected in ((None, "auto"), (True, "true"), (False, "false")):
        assert tui.format_value(spec, value, editor.config) == expected

    editor.focus(path)
    code, screen, _ = drive_view(monkeypatch, editor, ["\n"], stop=True)
    assert code is None
    text = "\n".join(screen.lines())
    assert "+ use_gpu " in text
    assert "auto" in text and "true" in text and "false" in text
    assert "Up/Down choose  PgUp/PgDn page  Enter accept  Esc cancel" in (
        screen.line(23)
    )

    editor2 = _editor(tmp_path / "accept", _minimal_full())
    editor2.focus(path)
    drive_view(
        monkeypatch, editor2, ["\n", "j", "j", "\n"], stop=True
    )
    assert editor2.draft_value(path) is False

    editor3 = _editor(tmp_path / "cancel", _minimal_full())
    editor3.focus(path)
    drive_view(monkeypatch, editor3, ["\n", "j", "\x1b"], stop=True)
    assert editor3.draft_value(path) is None


@pytest.mark.parametrize(
    "spelling,expected_value,expected_display",
    [
        ('"yes"', True, "true"),
        ('"0"', False, "false"),
        ('""', None, "auto"),
        ("true", True, "true"),
        ('"auto"', None, "auto"),
    ],
)
def test_loaded_use_gpu_spellings_normalised_and_not_rewritten(
    tmp_path, spelling, expected_value, expected_display
):
    original = _replace_line(
        _minimal_full(),
        "use_gpu = ",
        f"use_gpu = {spelling}",
    )
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    spec = _spec("transcribe.use_gpu")
    assert editor.draft_value(spec.path) == expected_value
    assert (
        tui.format_value(spec, editor.draft_value(spec.path), editor.config)
        == expected_display
    )
    editor.set_value("profile.primary.beam_size", 2)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    if spelling.startswith('"'):
        assert f"use_gpu = {spelling}" in out
    else:
        assert "use_gpu = true" in out
    reparsed = Config.from_dict(tomllib.loads(out))
    assert reparsed.transcribe.use_gpu == expected_value


@pytest.mark.parametrize(
    "base_spelling,target_value,written",
    [
        ('"yes"', None, 'use_gpu = "auto"'),
        ('"0"', True, "use_gpu = true"),
        ('"auto"', False, "use_gpu = false"),
    ],
)
def test_changed_use_gpu_writer_emits_expected_spelling(
    tmp_path, base_spelling, target_value, written
):
    original = _replace_line(
        _minimal_full(),
        "use_gpu = ",
        f"use_gpu = {base_spelling}",
    )
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    editor.set_value("transcribe.use_gpu", target_value)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert written in out
    assert Config.from_dict(tomllib.loads(out)).transcribe.use_gpu == target_value


# --- T-0049: numeric, device and text editors -----------------------------


def test_parse_input_int_and_float_rules_and_refusal_messages():
    int_spec = _spec("profile.primary.beam_size")
    for text in ("1.5", "", "abc", "-1", "+1", "0", "11", " 1"):
        with pytest.raises(
            ValueError, match=r"enter a whole number from 1 to 10"
        ):
            tui.parse_input(int_spec, text)
    assert tui.parse_input(int_spec, "1") == 1
    assert tui.parse_input(int_spec, "10") == 10

    sample_rate = _spec("audio.sample_rate")
    with pytest.raises(
        ValueError, match=r"enter a whole number from 8000 to 192000"
    ):
        tui.parse_input(sample_rate, "7999")

    float_spec = _spec("audio.silence_threshold")
    for text in ("nan", "inf", "-inf", "1e999", "-0.1", "1.5", "abc", ""):
        with pytest.raises(
            ValueError, match=r"enter a number from 0 to 1"
        ):
            tui.parse_input(float_spec, text)
    assert tui.parse_input(float_spec, "0") == 0.0
    assert tui.parse_input(float_spec, "1") == 1.0

    speech_spec = _spec("audio.vad_min_speech_ms")
    parsed = tui.parse_input(speech_spec, "80")
    assert parsed == 80.0 and isinstance(parsed, float)
    assert tui.parse_input(speech_spec, ".5") == 0.5
    assert tui.parse_input(speech_spec, "2.") == 2.0


def test_parse_input_device_and_text_rules():
    device_spec = _spec("audio.device")
    message = (
        r"enter a device index from 0 to 64, "
        r"or leave empty for the system default"
    )
    assert tui.parse_input(device_spec, "") is None
    assert tui.parse_input(device_spec, "   ") is None
    assert tui.parse_input(device_spec, "0") == 0
    assert tui.parse_input(device_spec, "64") == 64
    for text in ("-1", "65", "x", "1.5"):
        with pytest.raises(ValueError, match=message):
            tui.parse_input(device_spec, text)
    assert "speakinput --list-devices" in device_spec.help

    text_spec = _spec("profile.primary.initial_prompt")
    assert tui.parse_input(text_spec, "") == ""
    assert tui.parse_input(text_spec, "hello") == "hello"


def test_view_refusal_keeps_value_and_stays_in_edit_then_esc(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    path = "profile.primary.beam_size"
    editor.focus(path)
    code, screen, _ = drive_view(
        monkeypatch,
        editor,
        ["\n", "\x15", "0", "\n"],
        stop=True,
    )
    assert code is None
    assert editor.draft_value(path) == 1
    assert "editing beam_size - range 1..10" in screen.line(22)
    joined = "\n".join(screen.lines())
    assert "! enter a whole number from 1 to 10" in joined
    assert "> beam_size" in screen.line(5)

    code, screen2, _ = drive_view(
        monkeypatch,
        editor,
        ["\n", "\x15", "0", "\n", "\x1b"],
        stop=True,
    )
    assert code is None
    assert editor.draft_value(path) == 1
    assert "editing" not in screen2.line(22)
    assert "enter a whole number" not in "\n".join(screen2.lines())

    float_path = "audio.silence_threshold"
    float_editor = _editor(tmp_path / "float", _minimal_full())
    float_editor.focus(float_path)
    code, screen3, _ = drive_view(
        monkeypatch,
        float_editor,
        ["\n", "\x15", "2", "\n"],
        stop=True,
    )
    assert code is None
    assert float_editor.draft_value(float_path) == 0.005
    assert "editing silence_threshold - range 0..1" in screen3.line(22)
    assert "! enter a number from 0 to 1" in "\n".join(screen3.lines())


def test_equal_commit_is_not_dirty(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    editor.focus("profile.primary.beam_size")
    code, screen, _ = drive_view(
        monkeypatch, editor, ["\n", "\n"], stop=True
    )
    assert code is None
    assert editor.dirty is False
    assert editor.draft_value("profile.primary.beam_size") == 1
    assert "editing" not in screen.line(22)


def test_loaded_integer_float_normalises_and_writes_decimal_only_after_edit(
    tmp_path
):
    original = _replace_line(
        _minimal_full(),
        "vad_min_speech_ms = ",
        "vad_min_speech_ms = 80",
    )
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    assert editor.draft_value("audio.vad_min_speech_ms") == 80.0
    assert isinstance(editor.draft_value("audio.vad_min_speech_ms"), float)
    assert editor.original.audio.vad_min_speech_ms == 80.0
    assert editor.dirty is False
    spec = _spec("audio.vad_min_speech_ms")
    assert (
        tui.format_value(spec, editor.draft_value(spec.path), editor.config)
        == "80"
    )

    editor.set_value("profile.primary.beam_size", 2)
    assert editor.save().kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert "vad_min_speech_ms = 80\n" in out
    assert "vad_min_speech_ms = 80.0" not in out

    editor.set_value("audio.vad_min_speech_ms", 90)
    assert editor.save().kind is tui.SaveKind.SAVED
    out2 = target.read_text(encoding="utf-8")
    assert "vad_min_speech_ms = 90.0" in out2


def test_device_clears_to_none_and_deletes_key_without_sounddevice(
    tmp_path, monkeypatch
):
    original = _replace_line(
        _minimal_full(),
        "[audio]",
        "[audio]\ndevice = 3",
    )
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    assert editor.draft_value("audio.device") == 3

    real_import = builtins.__import__

    def no_audio_import(name, *args, **kwargs):
        if name in ("sounddevice", "speakinput.audio"):
            raise AssertionError(f"unexpected import {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_audio_import)
    editor.set_value("audio.device", None)
    assert editor.draft_value("audio.device") is None
    spec = _spec("audio.device")
    assert (
        tui.format_value(spec, None, editor.config)
        == "(system default)"
    )
    assert editor.save().kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    data = tomllib.loads(out)
    assert "device" not in data["audio"]
    assert not any(line.startswith("device =") for line in out.splitlines())


def test_initial_prompt_empty_roundtrip_long_value_and_escaped_load(
    tmp_path, monkeypatch
):
    path = "profile.primary.initial_prompt"
    spec = _spec(path)
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value(path, "")
    assert editor.save().kind is tui.SaveKind.SAVED
    out = (tmp_path / "config.toml").read_text(encoding="utf-8")
    assert 'initial_prompt = ""' in out
    assert Config.from_dict(tomllib.loads(out)).primary.initial_prompt == ""

    long_value = "".join(chr(0x20 + (i % 95)) for i in range(4096))
    assert tui.parse_input(spec, long_value) == long_value
    long_editor = _editor(tmp_path / "long", _minimal_full())
    long_editor.set_value(path, long_value)
    assert tui.format_value(spec, long_editor.draft_value(path), long_editor.config) == long_value
    assert long_editor.save().kind is tui.SaveKind.SAVED
    reparsed = Config.from_dict(
        tomllib.loads((tmp_path / "long" / "config.toml").read_text(encoding="utf-8"))
    )
    assert reparsed.primary.initial_prompt == long_value

    escaped = _replace_line(
        _minimal_full(),
        "initial_prompt = ",
        'initial_prompt = "a\\nb\\tc"',
    )
    target = tmp_path / "escaped" / "config.toml"
    target.parent.mkdir(parents=True)
    target.write_text(escaped, encoding="utf-8")
    eeditor = tui.ConfigEditor.load(target)
    draft = eeditor.draft_value(path)
    assert draft == "a\nb\tc"
    assert tui.format_value(spec, draft, eeditor.config) == "a\nb\tc"
    assert tui.sanitize_display(tui.format_value(spec, draft, eeditor.config)) == (
        "a\\nb\\tc"
    )
    eeditor.set_value("profile.primary.beam_size", 2)
    assert eeditor.save().kind is tui.SaveKind.SAVED
    out_esc = target.read_text(encoding="utf-8")
    assert 'initial_prompt = "a\\nb\\tc"' in out_esc
    assert Config.from_dict(tomllib.loads(out_esc)).primary.initial_prompt == (
        "a\nb\tc"
    )


def test_sanitize_display_maps_control_and_non_ascii():
    assert tui.sanitize_display("a\nb\tc\r") == "a\\nb\\tc\\r"
    assert tui.sanitize_display("h\u00e9llo\u2014\u4e16\u754c") == "h?llo???"
    assert tui.sanitize_display("\x00\x1f ~") == "?? ~"
    assert tui.sanitize_display(tui.sanitize_display("a\n\u4e16")) == (
        tui.sanitize_display("a\n\u4e16")
    )


def test_editing_non_ascii_prompt_opens_sanitized_buffer(tmp_path, monkeypatch):
    path = "profile.primary.initial_prompt"
    original = _replace_line(
        _minimal_full(),
        "initial_prompt = ",
        'initial_prompt = "h\u00e9llo"',
    )
    editor = _editor(tmp_path, original)
    editor.focus(path)
    code, screen, _ = drive_view(monkeypatch, editor, ["\n"], stop=True)
    assert code is None
    row = 7
    assert "h?llo" in screen.line(row)
    assert "h\u00e9llo" not in "\n".join(screen.lines())

    code, _screen2, _ = drive_view(
        monkeypatch, editor, ["\n", "!", "\n"], stop=True
    )
    assert code is None
    assert editor.draft_value("profile.primary.initial_prompt") == "h?llo!"

    escaped_editor = _editor(tmp_path / "esc", original)
    escaped_editor.focus(path)
    drive_view(monkeypatch, escaped_editor, ["\n", "\x1b"], stop=True)
    assert escaped_editor.draft_value(path) == "h\u00e9llo"
    drive_view(monkeypatch, escaped_editor, ["\n", "\n"], stop=True)
    assert escaped_editor.draft_value(path) == "h\u00e9llo"


# --- T-0051: engine / model coupling --------------------------------------


def test_engine_change_matrix(tmp_path):
    def editor_for(engine: str, primary_model: str, secondary_model=None):
        cfg = Config(
            transcribe=TranscribeConfig(engine=engine),
            primary=replace(primary_profile(), model=primary_model, language="en"),
            secondary=(
                replace(
                    secondary_profile(),
                    model=secondary_model,
                    language="zh",
                )
                if secondary_model is not None
                else None
            ),
        )
        return _editor(tmp_path / f"{engine}-{primary_model}", cfg.to_toml())

    ed = editor_for("whispercpp", "small", "small")
    ed.set_value("transcribe.engine", "sherpa_onnx")
    assert ed.config.primary.model == "qwen3-asr-0.6b"
    assert ed.config.secondary.model == "qwen3-asr-0.6b"
    assert ed.config.primary.language == "en"
    assert ed.config.secondary.language == "zh"

    ed = editor_for("sherpa_onnx", "qwen3-asr-0.6b", "qwen3-asr-0.6b")
    ed.set_value("transcribe.engine", "apple")
    assert ed.config.primary.model == "qwen3-asr-0.6b"
    assert ed.config.secondary.model == "qwen3-asr-0.6b"

    ed = editor_for("whispercpp", "small", "small.en")
    ed.set_value("transcribe.engine", "apple")
    assert ed.config.primary.model == "small"
    assert ed.config.secondary.model == "small.en"

    ed = editor_for("apple", "weird")
    ed.set_value("transcribe.engine", "whispercpp")
    assert ed.config.primary.model == "small"

    ed = editor_for("apple", "small.en")
    ed.set_value("transcribe.engine", "whispercpp")
    assert ed.config.primary.model == "small.en"

    ed = editor_for("sherpa_onnx", "qwen3-asr-0.6b")
    ed.set_value("transcribe.engine", "faster_whisper")
    assert ed.config.primary.model == "small"

    ed = editor_for("whispercpp", "large-v3-turbo", "large-v3-turbo")
    ed.set_value("transcribe.engine", "faster_whisper")
    assert ed.config.primary.model == "large-v3-turbo"
    assert ed.config.secondary.model == "large-v3-turbo"


def test_unknown_engine_skips_rule_until_valid_engine_chosen(
    tmp_path, monkeypatch
):
    cfg = Config(
        transcribe=TranscribeConfig(engine="nope"),
        primary=replace(primary_profile(), model="qwen3-asr-0.6b"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    assert editor.validate_current() is not None

    real_models_for = tui.models_for

    def guarded(engine: str):
        if engine not in ENGINES:
            raise AssertionError(f"models_for called with {engine!r}")
        return real_models_for(engine)

    monkeypatch.setattr(tui, "models_for", guarded)
    editor.set_value("profile.secondary.enabled", True)
    assert editor.config.secondary is not None
    assert editor.config.secondary.model == "small"
    assert editor.draft_value("profile.secondary.key") == secondary_profile().key

    editor.set_value("transcribe.engine", "whispercpp")
    assert editor.config.primary.model == "small"
    assert editor.config.secondary.model == "small"


def test_describe_engine_change_forms_and_dirty_roundtrip(tmp_path):
    base = Config(
        transcribe=TranscribeConfig(engine="whispercpp"),
        primary=replace(primary_profile(), model="small"),
    )
    changed_engine = replace(
        base, transcribe=replace(base.transcribe, engine="faster_whisper")
    )
    assert tui.describe_engine_change(base, changed_engine) == (
        "engine set to faster_whisper"
    )

    after_sherpa = replace(
        base,
        transcribe=replace(base.transcribe, engine="sherpa_onnx"),
        primary=replace(base.primary, model="qwen3-asr-0.6b"),
    )
    assert tui.describe_engine_change(base, after_sherpa) == (
        "engine set to sherpa_onnx; reset primary.model to qwen3-asr-0.6b"
    )

    before_secondary = replace(
        base,
        primary=replace(base.primary, model="qwen3-asr-0.6b"),
        secondary=replace(secondary_profile(), model="small"),
    )
    after_secondary = replace(
        before_secondary,
        transcribe=replace(base.transcribe, engine="sherpa_onnx"),
        secondary=replace(before_secondary.secondary, model="qwen3-asr-0.6b"),
    )
    assert tui.describe_engine_change(before_secondary, after_secondary) == (
        "engine set to sherpa_onnx; reset secondary.model to qwen3-asr-0.6b"
    )

    both_before = replace(
        base, secondary=replace(secondary_profile(), model="small")
    )
    both_after = replace(
        both_before,
        transcribe=replace(base.transcribe, engine="sherpa_onnx"),
        primary=replace(both_before.primary, model="qwen3-asr-0.6b"),
        secondary=replace(both_before.secondary, model="qwen3-asr-0.6b"),
    )
    assert tui.describe_engine_change(both_before, both_after) == (
        "engine set to sherpa_onnx; "
        "reset primary.model, secondary.model to qwen3-asr-0.6b"
    )

    editor = _editor(tmp_path, base.to_toml())
    editor.set_value("transcribe.engine", "apple")
    assert editor.dirty is True
    editor.set_value("transcribe.engine", "whispercpp")
    assert editor.dirty is False


def test_engine_change_view_status(tmp_path, monkeypatch):
    cfg = Config(transcribe=TranscribeConfig(engine="whispercpp"))
    editor = _editor(tmp_path, cfg.to_toml())
    editor.focus("transcribe.engine")
    code, screen, _ = drive_view(monkeypatch, editor, ["l"], stop=True)
    assert code is None
    assert "engine set to faster_whisper" in screen.line(22)


# --- T-0052: secondary profile enable / disable ---------------------------


def test_enable_secondary_fills_defaults_applies_engine_rule_and_dirty(
    tmp_path
):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=replace(primary_profile(), model="qwen3-asr-0.6b"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    enabled = "profile.secondary.enabled"
    assert editor.is_enabled(enabled) is True
    for spec in tui.CATALOG:
        if spec.section == SECTION_SECONDARY and spec.kind is not KIND.SECONDARY:
            assert editor.is_enabled(spec.path) is False
    editor.set_value(enabled, True)
    assert editor.dirty is True
    assert editor.is_enabled(enabled) is True
    for spec in tui.CATALOG:
        if spec.section == SECTION_SECONDARY and spec.kind is not KIND.SECONDARY:
            assert editor.is_enabled(spec.path) is True
    assert editor.config.secondary == replace(
        secondary_profile(), model="qwen3-asr-0.6b"
    )
    assert editor.config.secondary.language == "zh"
    assert editor.config.secondary.key == secondary_profile().key
    before = editor.config
    editor.set_value(enabled, True)
    assert editor.config == before


def test_enable_secondary_remaps_only_secondary_model(tmp_path):
    cfg = Config(
        transcribe=TranscribeConfig(engine="whispercpp"),
        primary=replace(primary_profile(), model="qwen3-asr-0.6b"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    assert editor.validate_current() is not None
    editor.set_value("profile.secondary.enabled", True)
    assert editor.draft_value("profile.primary.model") == "qwen3-asr-0.6b"
    assert editor.draft_value("profile.secondary.model") == "small"

    sherpa = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=replace(primary_profile(), model="qwen3-asr-0.6b"),
    )
    editor2 = _editor(tmp_path / "sherpa", sherpa.to_toml())
    editor2.set_value("profile.secondary.enabled", True)
    assert editor2.draft_value("profile.primary.model") == "qwen3-asr-0.6b"
    assert editor2.draft_value("profile.secondary.model") == (
        "qwen3-asr-0.6b"
    )

    # An engine switch still remaps both enabled profiles.
    both = Config(
        transcribe=TranscribeConfig(engine="whispercpp"),
        primary=replace(primary_profile(), model="small"),
        secondary=replace(secondary_profile(), model="small"),
    )
    editor3 = _editor(tmp_path / "both", both.to_toml())
    editor3.set_value("transcribe.engine", "sherpa_onnx")
    assert editor3.draft_value("profile.primary.model") == (
        "qwen3-asr-0.6b"
    )
    assert editor3.draft_value("profile.secondary.model") == (
        "qwen3-asr-0.6b"
    )


def test_disable_secondary_retains_draft_clears_config_and_focus(tmp_path):
    cfg = Config(
        secondary=secondary_profile(),
        primary=replace(primary_profile(), key="alt_r"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    editor.set_value("profile.secondary.key", "f12")
    editor.set_value("profile.secondary.language", "en")
    editor.focus("profile.secondary.model")
    editor.set_value("profile.secondary.enabled", False)
    assert editor.config.secondary is None
    assert editor.is_enabled("profile.secondary.enabled") is True
    assert editor.is_enabled("profile.secondary.model") is False
    assert editor.draft_value("profile.secondary.key") == "f12"
    assert editor.draft_value("profile.secondary.language") == "en"
    assert editor.active_section == SECTION_SECONDARY
    assert editor.active_path == "profile.secondary.enabled"

    editor.set_value("profile.secondary.enabled", True)
    assert editor.config.secondary is not None
    assert editor.config.secondary.key == "f12"
    assert editor.config.secondary.language == "en"


def test_reenable_reapplies_engine_rule_after_engine_changed_while_off(
    tmp_path
):
    cfg = Config(
        transcribe=TranscribeConfig(engine="whispercpp"),
        secondary=secondary_profile(),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    editor.set_value("profile.secondary.enabled", False)
    assert editor.draft_value("profile.secondary.model") == "small"
    editor.set_value("transcribe.engine", "sherpa_onnx")
    assert editor.draft_value("profile.secondary.model") == "small"
    editor.set_value("profile.secondary.enabled", True)
    assert editor.config.secondary.model == "qwen3-asr-0.6b"


def test_disable_secondary_clears_secondary_validation_error(tmp_path, monkeypatch):
    cfg = Config(
        secondary=secondary_profile(),
        primary=primary_profile(),
    )
    cfg = replace(
        cfg,
        secondary=replace(cfg.secondary, key=cfg.primary.key),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    message = editor.initialize_view()
    assert message is not None
    assert editor.active_section == SECTION_SECONDARY
    assert editor.active_path == "profile.secondary.key"
    code, screen, _ = drive_view(
        monkeypatch, editor, ["k", "\n"], stop=True
    )
    assert code is None
    assert editor.draft_value("profile.secondary.enabled") is False
    assert editor.config.secondary is None
    assert editor.validate_current() is None
    assert "! " not in "\n".join(screen.lines()[18:22])


def test_save_with_secondary_disabled_removes_live_table_and_blocks(tmp_path):
    original = """# comment above secondary
# [profile.secondary] commented block stays

[profile.primary]
key = "alt_r"
model = "small"
language = "auto"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""

[profile.secondary]
# comment inside the live table
key = "f12"
model = "small"
language = "en"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""

[audio]
sample_rate = 16000
"""
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    editor.set_value("profile.secondary.enabled", False)
    editor.set_value("profile.primary.beam_size", 2)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert "# comment above secondary" in out
    assert "# [profile.secondary] commented block stays" in out
    assert "[profile.secondary]" not in [
        line for line in out.splitlines() if not line.startswith("#")
    ]
    assert "# comment inside the live table" not in out
    assert 'key = "f12"' not in out
    data = tomllib.loads(out)
    assert "secondary" not in data["profile"]
    assert data["profile"]["primary"]["beam_size"] == 2

    # Re-enabling after the save starts from defaults, not the old draft.
    editor.set_value("profile.secondary.enabled", True)
    assert editor.draft_value("profile.secondary.key") == (
        secondary_profile().key
    )
    assert editor.draft_value("profile.secondary.language") == (
        secondary_profile().language
    )


def test_empty_secondary_table_loads_enabled(tmp_path):
    text = (
        "[profile.primary]\n"
        'key = "alt_r"\n'
        'model = "small"\n'
        'language = "auto"\n'
        "beam_size = 1\n"
        'zh_conversion = "traditional"\n'
        'initial_prompt = ""\n'
        "\n"
        "[profile.secondary]\n"
    )
    editor = _editor(tmp_path, text)
    assert editor.draft_value("profile.secondary.enabled") is True
    assert editor.config.secondary is not None
    assert editor.is_enabled("profile.secondary.key") is True
    assert editor.config.secondary.language == "zh"


# --- T-0053: validation gate and message mapping --------------------------


def _validation_branches(base: Config):
    branches = []

    def add(name, cfg, expected):
        branches.append((name, cfg, expected))

    add(
        "engine",
        replace(base, transcribe=replace(base.transcribe, engine="nope")),
        "transcribe.engine",
    )
    add(
        "primary.model",
        replace(
            base,
            transcribe=replace(base.transcribe, engine="sherpa_onnx"),
            primary=replace(base.primary, model="small"),
            secondary=replace(base.secondary, model="qwen3-asr-0.6b"),
        ),
        "profile.primary.model",
    )
    add(
        "secondary.model",
        replace(
            base,
            transcribe=replace(base.transcribe, engine="sherpa_onnx"),
            primary=replace(base.primary, model="qwen3-asr-0.6b"),
            secondary=replace(base.secondary, model="small"),
        ),
        "profile.secondary.model",
    )
    add(
        "primary.language",
        replace(base, primary=replace(base.primary, language="xx")),
        "profile.primary.language",
    )
    add(
        "secondary.language",
        replace(base, secondary=replace(base.secondary, language="xx")),
        "profile.secondary.language",
    )
    add(
        "english_only_primary",
        replace(
            base,
            primary=replace(base.primary, model="small.en", language="ja"),
        ),
        "profile.primary.language",
    )
    add(
        "english_only_secondary",
        replace(
            base,
            secondary=replace(base.secondary, model="small.en", language="zh"),
        ),
        "profile.secondary.language",
    )
    add(
        "primary.key",
        replace(base, primary=replace(base.primary, key="nope")),
        "profile.primary.key",
    )
    add(
        "secondary.key",
        replace(base, secondary=replace(base.secondary, key="nope")),
        "profile.secondary.key",
    )
    add(
        "primary.beam_size",
        replace(base, primary=replace(base.primary, beam_size=11)),
        "profile.primary.beam_size",
    )
    add(
        "secondary.beam_size",
        replace(base, secondary=replace(base.secondary, beam_size=0)),
        "profile.secondary.beam_size",
    )
    add(
        "primary.zh_conversion",
        replace(
            base, primary=replace(base.primary, zh_conversion="weird")
        ),
        "profile.primary.zh_conversion",
    )
    add(
        "secondary.zh_conversion",
        replace(
            base, secondary=replace(base.secondary, zh_conversion="weird")
        ),
        "profile.secondary.zh_conversion",
    )
    add(
        "duplicate_key",
        replace(
            base,
            secondary=replace(base.secondary, key=base.primary.key),
        ),
        "profile.secondary.key",
    )
    add(
        "sample_rate",
        replace(base, audio=replace(base.audio, sample_rate=0)),
        "audio.sample_rate",
    )
    add(
        "silence_threshold",
        replace(base, audio=replace(base.audio, silence_threshold=-1.0)),
        "audio.silence_threshold",
    )
    add(
        "vad_noise_margin",
        replace(base, audio=replace(base.audio, vad_noise_margin=0.5)),
        "audio.vad_noise_margin",
    )
    add(
        "vad_min_speech_ms",
        replace(base, audio=replace(base.audio, vad_min_speech_ms=-1.0)),
        "audio.vad_min_speech_ms",
    )
    add(
        "dead_mic_consecutive",
        replace(base, audio=replace(base.audio, dead_mic_consecutive=-1)),
        "audio.dead_mic_consecutive",
    )
    add(
        "auto_stop_seconds",
        replace(base, audio=replace(base.audio, auto_stop_seconds=-1.0)),
        "audio.auto_stop_seconds",
    )
    add(
        "prev_clip_window_seconds",
        replace(
            base, audio=replace(base.audio, prev_clip_window_seconds=-1.0)
        ),
        "audio.prev_clip_window_seconds",
    )
    add(
        "backend",
        replace(base, inject=replace(base.inject, backend="nope")),
        "inject.backend",
    )
    add(
        "gpu_device",
        replace(base, transcribe=replace(base.transcribe, gpu_device=-1)),
        "transcribe.gpu_device",
    )
    add(
        "n_threads",
        replace(base, transcribe=replace(base.transcribe, n_threads=-1)),
        "transcribe.n_threads",
    )
    for field_name, value in (
        ("transcribe_retries", -1),
        ("transcribe_backoff_s", -1.0),
        ("mic_open_retries", -1),
        ("listener_restart_min_interval_s", -1.0),
        ("transcribe_timeout_s", -1.0),
        ("inject_timeout_s", -1.0),
        ("busy_lock_timeout_s", -1.0),
    ):
        add(
            f"recovery.{field_name}",
            replace(base, recovery=replace(base.recovery, **{field_name: value})),
            f"recovery.{field_name}",
        )
    return branches


def test_each_validate_branch_maps_and_save_refuses_unchanged_file(
    tmp_path,
):
    base = Config(
        primary=primary_profile(), secondary=secondary_profile()
    )
    for name, cfg, expected in _validation_branches(base):
        with pytest.raises(ValueError) as excinfo:
            cfg.validate()
        message = str(excinfo.value)
        assert tui.map_validation_error(message) == expected, name
        target = tmp_path / name / "config.toml"
        text = cfg.to_toml()
        target.parent.mkdir(parents=True)
        target.write_text(text, encoding="utf-8")
        editor = tui.ConfigEditor.load(target)
        before = target.read_bytes()
        outcome = editor.save()
        assert outcome.kind is tui.SaveKind.INVALID, name
        assert outcome.message == message, name
        assert outcome.field_path == expected, name
        assert outcome.written is None
        assert target.read_bytes() == before, name
        editor.focus(outcome.field_path)
        assert editor.active_section == _spec(outcome.field_path).section
        assert editor.active_path == outcome.field_path


def test_use_gpu_validate_branch_maps_and_save_refuses(tmp_path, monkeypatch):
    base = Config(primary=primary_profile(), secondary=secondary_profile())
    invalid = replace(
        base, transcribe=replace(base.transcribe, use_gpu=1)
    )
    with pytest.raises(ValueError) as excinfo:
        invalid.validate()
    message = str(excinfo.value)
    assert tui.map_validation_error(message) == "transcribe.use_gpu"
    editor = _editor(tmp_path, base.to_toml())
    before = editor.path.read_bytes()
    _patch_draft_config(monkeypatch, invalid)
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.INVALID
    assert outcome.message == message
    assert outcome.field_path == "transcribe.use_gpu"
    assert outcome.written is None
    assert editor.path.read_bytes() == before
    editor.focus(outcome.field_path)
    assert editor.active_section == SECTION_TRANSCRIBE
    assert editor.active_path == "transcribe.use_gpu"


def test_map_validation_error_unmatched_message_returns_none():
    assert tui.map_validation_error("something unexpected happened") is None
    assert tui.map_validation_error("transcribe.engine") is None
    assert tui.map_validation_error("") is None


def test_validate_current_catches_type_error_and_build_config_wraps(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    base = Config()
    invalid = replace(
        base, primary=replace(base.primary, beam_size="x")
    )
    _patch_draft_config(monkeypatch, invalid)
    message = editor.validate_current()
    assert message is not None
    assert "int" in message.lower() or "str" in message.lower()
    with pytest.raises(ValueError) as excinfo:
        editor.build_config()
    assert str(excinfo.value) == message


def test_background_revalidation_clears_error_when_fixed(tmp_path, monkeypatch):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=replace(primary_profile(), model="small"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    message = editor.initialize_view()
    assert message is not None
    assert editor.active_path == "profile.primary.model"
    code, screen_before, _ = drive_view(monkeypatch, editor, [], stop=True)
    assert code is None
    assert "! " in "\n".join(screen_before.lines()[18:22])
    assert "invalid config" in screen_before.line(22)

    code, screen_after, _ = drive_view(
        monkeypatch, editor, ["\n", "\n"], stop=True
    )
    assert code is None
    assert editor.draft_value("profile.primary.model") == "qwen3-asr-0.6b"
    assert editor.validate_current() is None
    desc = "\n".join(screen_after.lines()[18:22])
    assert "! " not in desc
    assert "invalid config" not in screen_after.line(22)


# --- T-0043: typed load and BOM at load -----------------------------------


@pytest.mark.parametrize(
    "text,needle",
    [
        ("[audio]\nbroken = \n", "Invalid"),
        ('[profile.primary]\nbeam_size = "x"\n', "beam_size"),
        ('[audio]\nsample_rate = "x"\n', "sample_rate"),
        ("[audio]\npause_media = 1\n", "pause_media"),
        ('[audio]\ndevice = "2"\n', "device"),
        ("[profile.primary]\nmodel = []\n", "model"),
        ('[transcribe]\nuse_gpu = "maybe"\n', "use_gpu"),
        ("[audio]\nsilence_threshold = nan\n", "silence_threshold"),
    ],
)
def test_config_editor_load_rejects_parse_and_typed_load_errors(
    tmp_path, text, needle
):
    target = tmp_path / "config.toml"
    target.write_text(text, encoding="utf-8")
    before = target.read_bytes()
    with pytest.raises(tui.ConfigFileError) as excinfo:
        tui.ConfigEditor.load(target)
    assert needle in str(excinfo.value)
    assert target.read_bytes() == before


def test_config_editor_load_rejects_bom_and_bad_utf8(tmp_path):
    bom = tmp_path / "bom.toml"
    bom.write_bytes(b"\xef\xbb\xbf[audio]\n")
    with pytest.raises(
        tui.ConfigFileError, match="UTF-8 BOM is not supported"
    ):
        tui.ConfigEditor.load(bom)

    bad = tmp_path / "bad.toml"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(tui.ConfigFileError):
        tui.ConfigEditor.load(bad)


def test_unknown_profile_and_top_level_keys_survive_load_and_save(tmp_path):
    original = """[profile.primary]
key = "alt_r"
model = "small"
language = "auto"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""
unknown_primary_key = "keep me"

[audio]
sample_rate = 16000

[unknown_table]
foo = 1
"""
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    assert editor.dirty is False
    editor.set_value("profile.primary.beam_size", 2)
    assert editor.save().kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert 'unknown_primary_key = "keep me"' in out
    assert "[unknown_table]" in out
    assert "foo = 1" in out
    assert Config.from_dict(tomllib.loads(out)).primary.beam_size == 2


# --- T-0050: layout, focus, popups and too-small handling ------------------


FULL_TABS = (
    "1 Primary",
    "2 Secondary",
    "3 Audio",
    "4 Inject",
    "5 Transcribe",
    "6 Recovery",
)
COMPACT_TABS = (
    "1 Prim",
    "2 Sec",
    "3 Audio",
    "4 Inject",
    "5 Transc",
    "6 Recov",
)
FOOTER_NORMAL_FULL = (
    " Up/Down move  Left/Right change  Enter open/edit  "
    "Tab section  s save  q quit"
)
FOOTER_NORMAL_COMPACT = (
    " ^v move  <> change  Enter open  Tab sect  s save  q quit"
)
FOOTER_PICKER = " Up/Down choose  PgUp/PgDn page  Enter accept  Esc cancel"
FOOTER_EDIT = (
    " Enter accept  Esc cancel  Left/Right cursor  Ctrl-U clear"
)
FOOTER_DIALOG = " y discard and quit   n / Esc keep editing"
TOO_SMALL_LINE1 = " too small: need at least 60x10, have {w}x{h}"
TOO_SMALL_LINE2 = " enlarge the terminal, or press q to quit"
SELECTED_ATTR = (1 << 18) | (1 << 21)


def _expected_header_path(path: Path, width: int) -> str:
    home = str(Path.home())
    text = str(path)
    if text == home:
        text = "~"
    elif text.startswith(home + "/"):
        text = "~" + text[len(home) :]
    budget = width - 22
    if budget <= 0:
        return ""
    if len(text) <= budget:
        return text
    parts = text.split("/")
    for index in range(1, len(parts)):
        candidate = ".../" + "/".join(parts[index:])
        if len(candidate) <= budget:
            return candidate
    if budget <= 3:
        return "..."[:budget]
    return "..." + text[-(budget - 3) :]


def _assert_header(screen: FakeScreen, path: Path, *, dirty: bool) -> None:
    width = screen.width
    line = screen.line(0)
    assert screen.text_at(0, 3, 17) == "speakinput config"
    assert line[0] == " "
    assert line[1] == ("*" if dirty else " ")
    assert line[2] == " "
    expected = _expected_header_path(path, width)
    assert len(expected) <= width - 22
    start = width - 1 - len(expected)
    assert start >= 21
    assert screen.text_at(0, start, len(expected)) == expected
    assert line[width - 1] == " "


def _assert_tabs(screen: FakeScreen, labels, active_index: int) -> None:
    expected = " " + "  ".join(labels)
    line = screen.line(1)
    assert line.startswith(expected)
    assert line[len(expected) :].strip() == ""
    x = 1
    for index, label in enumerate(labels):
        assert screen.text_at(1, x, len(label)) == label
        attr = screen.cell_attr(1, x)
        assert attr == (SELECTED_ATTR if index == active_index else 0)
        x += len(label) + 2


def _assert_footer(screen: FakeScreen, expected: str) -> None:
    line = screen.line(screen.height - 1)
    assert line.startswith(expected)
    assert line[len(expected) :].strip() == ""


def test_layout_80x24_header_tabs_columns_desc_and_footer(tmp_path, monkeypatch):
    target = write_editor(
        tmp_path, _minimal_full(), name="layout-config.toml"
    ).path
    editor = tui.ConfigEditor.load(target)
    code, screen, _ = drive_view(monkeypatch, editor, [], stop=True)
    assert code is None
    _assert_header(screen, target, dirty=False)
    _assert_tabs(screen, FULL_TABS, 0)
    line2 = screen.line(2)
    assert line2.startswith("> key")
    assert screen.text_at(2, 2, len("key")) == "key"
    assert screen.text_at(2, 36, 5) == "alt_r"
    assert all(screen.cell_attr(2, x) == SELECTED_ATTR for x in (0, 36, 79))
    assert screen.line(17) == "-" * 80
    assert screen.line(18).rstrip() == _spec("profile.primary.key").help
    facts = screen.line(19).rstrip()
    default_key = primary_profile().key
    assert facts == (
        f"default: {default_key}  values: "
        + " | ".join(VALID_HOTKEYS)
    )
    assert screen.line(20).strip() == ""
    assert screen.line(21).strip() == ""
    assert screen.line(22).strip() == ""
    _assert_footer(screen, FOOTER_NORMAL_FULL)


def test_layout_80x10_and_60x10(tmp_path, monkeypatch):
    target = write_editor(tmp_path, _minimal_full()).path
    editor = tui.ConfigEditor.load(target)
    code, screen, _ = drive_view(monkeypatch, editor, [], height=10, width=80, stop=True)
    assert code is None
    _assert_header(screen, target, dirty=False)
    _assert_tabs(screen, FULL_TABS, 0)
    assert screen.line(6) == "-" * 80
    assert screen.line(7).rstrip() == _spec("profile.primary.key").help
    assert screen.line(8).strip() == ""
    _assert_footer(screen, FOOTER_NORMAL_FULL)
    assert screen.text_at(2, 36, 5) == "alt_r"
    assert screen.text_at(2, 2, 3) == "key"

    editor60 = tui.ConfigEditor.load(target)
    code, screen60, _ = drive_view(
        monkeypatch, editor60, [], height=10, width=60, stop=True
    )
    assert code is None
    _assert_header(screen60, target, dirty=False)
    _assert_tabs(screen60, COMPACT_TABS, 0)
    assert screen60.line(6) == "-" * 60
    assert screen60.text_at(2, 2, 3) == "key"
    assert screen60.text_at(2, 30, 5) == "alt_r"
    assert screen60.line(7).rstrip().endswith("..")
    assert len(screen60.line(7).rstrip()) <= 58
    assert screen60.line(8).strip() == ""
    _assert_footer(screen60, FOOTER_NORMAL_COMPACT)


def test_header_dirty_star_and_desc_facts_for_field_kinds(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value("profile.primary.beam_size", 2)
    code, screen, fc = drive_view(monkeypatch, editor, [], stop=True)
    assert code is None
    _assert_header(screen, editor.path, dirty=True)
    assert "* unsaved changes - press s to save" in screen.line(22)
    assert screen.cell_attr(0, 1) == (1 << 21)

    cases = [
        (
            "audio.vad_min_speech_ms",
            "default: 80  range: 0..5000",
        ),
        (
            "audio.device",
            "default: (system default)  range: 0..64 or empty",
        ),
        ("audio.pause_media", "default: on"),
        (
            "profile.primary.initial_prompt",
            "default: built-in vocabulary prompt (901 chars)  "
            "empty disables the prompt",
        ),
    ]
    for path, expected_facts in cases:
        ed = _editor(tmp_path / path, _minimal_full())
        ed.focus(path)
        code, scr, _ = drive_view(monkeypatch, ed, [], stop=True)
        assert code is None
        assert scr.line(18).rstrip() == _spec(path).help
        assert scr.line(19).rstrip() == expected_facts
        assert scr.line(20).strip() == ""
        assert scr.line(21).strip() == ""

    apple = Config(transcribe=TranscribeConfig(engine="apple"))
    apple_target = tmp_path / "apple" / "config.toml"
    apple_target.parent.mkdir(parents=True)
    apple_target.write_text(apple.to_toml(), encoding="utf-8")
    apple_editor = tui.ConfigEditor.load(apple_target)
    apple_editor.focus("profile.primary.model")
    code, scr, _ = drive_view(monkeypatch, apple_editor, [], stop=True)
    assert code is None
    assert scr.line(19).rstrip() == (
        "default: small  values: ignored (apple)"
    )


def test_focus_section_move_focus_and_section_memory(tmp_path):
    editor = _editor(tmp_path, _minimal_full())
    assert editor.active_section == SECTION_PRIMARY
    assert editor.active_path == "profile.primary.key"
    editor.focus_section(SECTION_AUDIO)
    assert editor.active_path == "audio.device"
    editor.focus_section(SECTION_SECONDARY)
    assert editor.active_path == "profile.secondary.enabled"
    editor.focus("profile.secondary.language")
    editor.focus_section(SECTION_PRIMARY)
    editor.focus("profile.primary.model")
    editor.focus_section(SECTION_AUDIO)
    editor.focus("audio.sample_rate")
    editor.focus_section(SECTION_PRIMARY)
    assert editor.active_path == "profile.primary.model"
    editor.focus_section(SECTION_AUDIO)
    assert editor.active_path == "audio.sample_rate"

    editor.focus("profile.primary.key")
    editor.move_focus(-1)
    assert editor.active_path == "profile.primary.key"
    editor.move_focus(1)
    assert editor.active_path == "profile.primary.model"
    editor.move_focus(100)
    assert editor.active_path == "profile.primary.initial_prompt"
    editor.move_focus(1)
    assert editor.active_path == "profile.primary.initial_prompt"
    assert editor.active_section == SECTION_PRIMARY

    no_sec = _editor_no_secondary(tmp_path / "nosec")
    no_sec.focus_section(SECTION_SECONDARY)
    assert no_sec.active_path == "profile.secondary.enabled"
    no_sec.move_focus(1)
    assert no_sec.active_path == "profile.secondary.enabled"
    no_sec.move_focus(-1)
    assert no_sec.active_path == "profile.secondary.enabled"

    with pytest.raises(ValueError):
        editor.focus_section("bogus")
    with pytest.raises(ValueError):
        editor.focus("bogus")


def test_view_tab_btab_digits_and_section_memory(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    editor.focus("profile.primary.model")
    code, _screen, _ = drive_view(
        monkeypatch, editor, ["\t", "\t", "1"], stop=True
    )
    assert code is None
    assert editor.active_section == SECTION_PRIMARY
    assert editor.active_path == "profile.primary.model"

    editor2 = _editor(tmp_path / "wrap", _minimal_full())
    code, _scr, _ = drive_view(monkeypatch, editor2, [353], stop=True)
    assert code is None
    assert editor2.active_section == SECTION_RECOVERY
    assert editor2.active_path == "recovery.transcribe_retries"

    editor3 = _editor(tmp_path / "wrap2", _minimal_full())
    editor3.focus_section(SECTION_RECOVERY)
    code, _scr, _ = drive_view(monkeypatch, editor3, ["\t"], stop=True)
    assert code is None
    assert editor3.active_section == SECTION_PRIMARY

    editor4 = _editor(tmp_path / "digit", _minimal_full())
    code, _scr, _ = drive_view(monkeypatch, editor4, ["5"], stop=True)
    assert code is None
    assert editor4.active_section == SECTION_TRANSCRIBE
    assert editor4.active_path == "transcribe.engine"
    code, _scr, _ = drive_view(monkeypatch, editor4, ["6"], stop=True)
    assert editor4.active_section == SECTION_RECOVERY


def test_secondary_disabled_rows_visible_and_enabled_focusable(tmp_path, monkeypatch):
    editor = _editor_no_secondary(tmp_path)
    code, screen, _ = drive_view(monkeypatch, editor, ["2"], stop=True)
    assert code is None
    assert editor.active_section == SECTION_SECONDARY
    assert editor.active_path == "profile.secondary.enabled"
    assert screen.line(2).startswith("> enabled")
    for row in range(3, 9):
        assert screen.line(row).startswith("-")
        assert screen.line(row)[0] == "-"
    code, screen2, _ = drive_view(monkeypatch, editor, ["j"], stop=True)
    assert code is None
    assert editor.active_path == "profile.secondary.enabled"


def test_scroll_markers_at_small_height_and_none_at_80x24(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch, editor, ["3"], height=10, width=80, stop=True
    )
    assert code is None
    assert screen.text_at(5, 79, 1) == "v"
    assert screen.text_at(2, 79, 1) == " "

    editor2 = _editor(tmp_path / "mid", _minimal_full())
    code, screen2, _ = drive_view(
        monkeypatch,
        editor2,
        ["3", "j", "j", "j", "j", "j"],
        height=10,
        width=80,
        stop=True,
    )
    assert code is None
    assert screen2.text_at(2, 79, 1) == "^"
    assert screen2.text_at(5, 79, 1) == "v"

    editor3 = _editor(tmp_path / "end", _minimal_full())
    code, screen3, _ = drive_view(
        monkeypatch,
        editor3,
        ["3"] + ["j"] * 8,
        height=10,
        width=80,
        stop=True,
    )
    assert code is None
    assert screen3.text_at(2, 79, 1) == "^"
    assert screen3.text_at(5, 79, 1) == " "
    assert editor3.active_path == "audio.pause_media"

    editor4 = _editor(tmp_path / "large", _minimal_full())
    code, screen4, _ = drive_view(
        monkeypatch, editor4, ["3"], height=24, width=80, stop=True
    )
    for row in range(2, 17):
        assert screen4.text_at(row, 79, 1) == " "


def _popup_geometry(screen: FakeScreen, title: str):
    top = None
    left = None
    width = None
    bottom = None
    for y in range(screen.height):
        line = screen.line(y)
        marker = f"+ {title} "
        if marker in line:
            left = line.index(marker)
            top = y
            end = line.index("+", left + 1)
            width = end - left + 1
            break
    assert top is not None and left is not None and width is not None
    for y in range(top + 1, screen.height):
        if screen.line(y)[left] == "+" and screen.line(y)[left + 1 : left + 3] == "--":
            bottom = y
            break
    assert bottom is not None
    return left, top, width, bottom


@pytest.mark.parametrize("width", [80, 60])
def test_picker_popup_geometry_and_uncovered_status_footer(
    tmp_path, monkeypatch, width
):
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value("profile.primary.beam_size", 2)
    code, screen, _ = drive_view(
        monkeypatch, editor, ["5", "\n"], height=10, width=width, stop=True
    )
    assert code is None
    spec = _spec("transcribe.engine")
    choices = tui.field_choices(spec, editor.config)
    notes = dict(tui.field_notes(spec, editor.config))
    name_width = max(len(option) for option in choices)
    longest_note = max(len(notes[option]) for option in choices)
    inner = max(
        len(spec.label), 2 + name_width + 2 + longest_note
    )
    pw = inner + 4
    ph = min(len(choices), 10 - 6) + 2
    left = (width - pw) // 2
    top = (10 - ph) // 2
    left_found, top_found, width_found, bottom_found = _popup_geometry(
        screen, spec.label
    )
    assert (left_found, top_found, width_found) == (left, top, pw)
    assert ph == 6 and top >= 2 and bottom_found <= 10 - 3
    assert bottom_found == top + ph - 1
    assert screen.line(8).startswith(" * unsaved changes - press s to save")
    _assert_footer(screen, FOOTER_PICKER)


def test_model_picker_uses_longest_rendered_row_geometry(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch, editor, ["j", "\n"], height=24, width=80, stop=True
    )
    assert code is None
    left, top, pw, bottom = _popup_geometry(screen, "model")
    assert pw == 50
    assert left == 15
    assert top == 5
    assert bottom == top + 13 - 1


def test_confirm_dialog_geometry_leaves_status_and_footer_visible(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch, editor, ["l", "q"], height=10, width=80, stop=True
    )
    assert code is None
    left, top, pw, bottom = _popup_geometry(screen, "unsaved changes")
    assert (left, top, pw, bottom) == (21, 1, 37, 7)
    interior = [
        screen.line(row)[left + 1 : left + pw - 1].strip()
        for row in range(top + 1, bottom)
    ]
    assert interior == [
        "",
        "Discard unsaved changes and quit?",
        "",
        "y  discard and quit",
        "n  keep editing",
    ]
    assert screen.line(8).startswith(" * unsaved changes - press s to save")
    _assert_footer(screen, FOOTER_DIALOG)


@pytest.mark.parametrize(
    "width,height,line1",
    [
        (59, 16, TOO_SMALL_LINE1.format(w=59, h=16)),
        (60, 9, TOO_SMALL_LINE1.format(w=60, h=9)),
    ],
)
def test_too_small_screen_lines_and_attributes(
    tmp_path, monkeypatch, width, height, line1
):
    editor = _editor(tmp_path, _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch, editor, [], height=height, width=width, stop=True
    )
    assert code is None
    assert screen.line(0).rstrip() == line1
    assert screen.line(1).rstrip() == TOO_SMALL_LINE2
    assert screen.cell_attr(0, 0) == (1 << 21)
    assert screen.cell_attr(1, 0) == 0
    assert all(not screen.line(row).strip() for row in range(2, height))


def test_too_small_ignores_edits_and_restores_state_on_resize(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    editor.focus("profile.primary.model")
    before = editor.config
    code, screen, _ = drive_view(
        monkeypatch,
        editor,
        ["j", "l", "\n", "s", "2", Resize(24, 80)],
        height=9,
        width=60,
        stop=True,
    )
    assert code is None
    assert editor.config == before
    assert editor.active_path == "profile.primary.model"
    assert editor.dirty is False
    assert screen.height == 24 and screen.width == 80
    _assert_tabs(screen, FULL_TABS, 0)
    assert screen.line(17) == "-" * 80


def test_too_small_q_esc_exit_zero_and_ctrl_c_130(tmp_path, monkeypatch):
    for keys, expected in ((["q"], 0), (["\x1b"], 0), (["\x03"], 130)):
        editor = _editor(tmp_path / keys[0].encode().hex(), _minimal_full())
        editor.set_value("profile.primary.beam_size", 2)
        path = editor.path
        before = path.read_bytes()
        rc, _screen, _ = drive_view(
            monkeypatch, editor, keys, height=9, width=60
        )
        assert rc == expected
        assert path.read_bytes() == before


def test_resize_back_restores_section_focus_draft_and_open_popup(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value("transcribe.gpu_device", 7)
    code, screen, _ = drive_view(
        monkeypatch,
        editor,
        ["5", "\n", Resize(9, 60), "j", Resize(24, 80)],
        stop=True,
    )
    assert code is None
    assert editor.active_section == SECTION_TRANSCRIBE
    assert editor.active_path == "transcribe.engine"
    assert editor.draft_value("transcribe.gpu_device") == 7
    assert screen.height == 24 and screen.width == 80
    _assert_tabs(screen, FULL_TABS, 4)
    assert "+ engine " in "\n".join(screen.lines())
    _assert_footer(screen, FOOTER_PICKER)
    assert "> whispercpp" in screen.line(
        _popup_geometry(screen, "engine")[1] + 1
    )
    assert screen.line(22).startswith(" * unsaved changes - press s to save")


def test_key_resize_redraws(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch,
        editor,
        [Resize(10, 80)],
        stop=True,
    )
    assert code is None
    assert screen.height == 10 and screen.width == 80
    assert screen.refresh_count >= 2
    _assert_footer(screen, FOOTER_NORMAL_FULL)
    assert screen.line(6) == "-" * 80


# --- T-0044: opening a validate-failing config ----------------------------


def test_invalid_config_opens_with_error_status_and_refused_save(
    tmp_path, monkeypatch
):
    original = """[profile.primary]
key = "alt_r"
model = "small"
language = "auto"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""

[transcribe]
engine = "sherpa_onnx"
"""
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    message = editor.initialize_view()
    assert message is not None
    assert "profile.primary.model" in message
    assert editor.active_section == SECTION_PRIMARY
    assert editor.active_path == "profile.primary.model"

    code, screen, fc = drive_view(monkeypatch, editor, [], stop=True)
    assert code is None
    assert screen.line(3).startswith("> model")
    assert "! small" in screen.line(3)
    desc = "\n".join(screen.lines()[18:22])
    assert " ".join(("! " + message).split()) in " ".join(desc.split())
    assert "invalid config - fix the highlighted field, then save" in (
        screen.line(22)
    )
    assert _spec("profile.primary.model").section == SECTION_PRIMARY

    code, screen2, _ = drive_view(monkeypatch, editor, ["s"], stop=True)
    assert code is None
    assert "not saved: validation failed" in screen2.line(22)
    assert target.read_text(encoding="utf-8") == original
    assert editor.dirty is False

    editor.set_value("profile.primary.model", "qwen3-asr-0.6b")
    code, _screen3, _ = drive_view(
        monkeypatch, editor, ["s", "q"], stop=True
    )
    assert code == 0
    out = target.read_text(encoding="utf-8")
    reparsed = Config.from_dict(tomllib.loads(out))
    assert reparsed == editor.config
    assert reparsed.primary.model == "qwen3-asr-0.6b"


def test_invalid_secondary_model_switches_to_secondary_tab(tmp_path, monkeypatch):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=replace(
            primary_profile(),
            model="qwen3-asr-0.6b",
            key="alt_r",
        ),
        secondary=replace(secondary_profile(), model="small", key="cmd_r"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    message = editor.initialize_view()
    assert message is not None
    assert "profile.secondary.model" in message
    assert editor.active_section == SECTION_SECONDARY
    assert editor.active_path == "profile.secondary.model"
    code, screen, _ = drive_view(monkeypatch, editor, [], stop=True)
    assert code is None
    _assert_tabs(screen, FULL_TABS, 1)


# --- T-0057: save outcomes and status row ---------------------------------


def test_clean_save_existing_file_no_changes_and_untouched(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    target = editor.path
    before_bytes = target.read_bytes()
    before_mtime = target.stat().st_mtime_ns
    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.CLEAN
    assert outcome.message == "no changes"
    assert target.read_bytes() == before_bytes
    assert target.stat().st_mtime_ns == before_mtime

    code, screen, _ = drive_view(monkeypatch, editor, ["s"], stop=True)
    assert code is None
    assert screen.line(22).startswith(" no changes")
    assert screen.line(0)[1] == " "


def test_save_oserror_reports_failed_stays_dirty_then_later_saves(
    tmp_path, monkeypatch
):
    editor = _editor(tmp_path, _minimal_full())
    target = editor.path
    editor.set_value("profile.primary.beam_size", 2)
    before = target.read_bytes()
    real_replace = config_mod.os.replace

    def _fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(config_mod.os, "replace", _fail)
    code, screen, _ = drive_view(monkeypatch, editor, ["s"], stop=True)
    assert code is None
    assert "! save failed: disk full" in screen.line(22)
    assert editor.dirty is True
    assert target.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))

    monkeypatch.setattr(config_mod.os, "replace", real_replace)
    code, screen2, _ = drive_view(monkeypatch, editor, ["s"], stop=True)
    assert code is None
    assert editor.dirty is False
    assert "+ saved" in screen2.line(22)
    assert "beam_size = 2" in target.read_text(encoding="utf-8")


def test_successful_save_status_reminder_and_clean_quit(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value("profile.primary.beam_size", 2)
    code, screen, _ = drive_view(
        monkeypatch, editor, ["s"], height=24, width=80, stop=True
    )
    assert code is None
    assert editor.dirty is False
    assert editor.original_bytes == editor.path.read_bytes()
    status = screen.line(22)
    assert status.startswith(" + saved ")
    reminder = "changes take effect on the next start"
    assert status.endswith(reminder + " ")
    assert status[80 - 1 - len(reminder) : 80 - 1] == reminder
    assert screen.line(0)[1] == " "
    assert "saved" in status

    editor2 = _editor(tmp_path / "quit", _minimal_full())
    editor2.set_value("profile.primary.beam_size", 2)
    code, _screen2, _ = drive_view(monkeypatch, editor2, ["s", "q"])
    assert code == 0

    editor3 = _editor(tmp_path / "narrow", _minimal_full())
    editor3.set_value("profile.primary.beam_size", 2)
    code, screen3, _ = drive_view(
        monkeypatch, editor3, ["s"], height=24, width=60, stop=True
    )
    assert code is None
    assert screen3.line(22).startswith(" + saved ")
    assert reminder not in screen3.line(22)


# --- T-0058: key normalization, quit/dialog, Ctrl-C, sanitize, colour -----


def test_normalize_key_table():
    assert tui.normalize_key("\x03") == (tui.Key.CTRL_C, "")
    assert tui.normalize_key("\n") == (tui.Key.ENTER, "")
    assert tui.normalize_key("\r") == (tui.Key.ENTER, "")
    assert tui.normalize_key("\x1b") == (tui.Key.ESC, "")
    assert tui.normalize_key("\t") == (tui.Key.TAB, "")
    assert tui.normalize_key("\x7f") == (tui.Key.BACKSPACE, "")
    assert tui.normalize_key("\x08") == (tui.Key.BACKSPACE, "")
    assert tui.normalize_key("\x15") == (tui.Key.CTRL_U, "")
    assert tui.normalize_key("a") == (tui.Key.CHAR, "a")
    assert tui.normalize_key(" ") == (tui.Key.CHAR, " ")
    assert tui.normalize_key("\x00") == (tui.Key.IGNORED, "")
    assert tui.normalize_key("ab") == (tui.Key.IGNORED, "")
    assert tui.normalize_key("\u4e16") == (tui.Key.IGNORED, "")
    mapping = {
        259: tui.Key.UP,
        258: tui.Key.DOWN,
        260: tui.Key.LEFT,
        261: tui.Key.RIGHT,
        262: tui.Key.HOME,
        360: tui.Key.END,
        339: tui.Key.PGUP,
        338: tui.Key.PGDN,
        263: tui.Key.BACKSPACE,
        330: tui.Key.DELETE,
        353: tui.Key.BTAB,
        410: tui.Key.RESIZE,
        343: tui.Key.ENTER,
    }
    for code, key in mapping.items():
        assert tui.normalize_key(code) == (key, "")
    for code in (265, 999, 0, -1):
        assert tui.normalize_key(code) == (tui.Key.IGNORED, "")
    assert tui.normalize_key(True) == (tui.Key.IGNORED, "")


def test_clean_q_and_esc_exit_zero_without_dialog(tmp_path, monkeypatch):
    for key in ("q", "\x1b"):
        editor = _editor(tmp_path / key.encode().hex(), _minimal_full())
        code, screen, _ = drive_view(monkeypatch, editor, [key])
        assert code == 0
        assert "unsaved changes" not in "\n".join(screen.lines())


def test_dirty_q_and_esc_open_dialog_and_y_discards(tmp_path, monkeypatch):
    for quit_key in ("q", "\x1b"):
        editor = _editor(
            tmp_path / quit_key.encode().hex(), _minimal_full()
        )
        editor.set_value("profile.primary.beam_size", 2)
        before = editor.path.read_bytes()
        code, screen, _ = drive_view(
            monkeypatch, editor, [quit_key], stop=True
        )
        assert code is None
        text = "\n".join(screen.lines())
        assert "unsaved changes" in text
        assert "Discard unsaved changes and quit?" in text
        assert " y  discard and quit" in text
        assert " n  keep editing" in text
        _assert_footer(screen, FOOTER_DIALOG)
        assert editor.path.read_bytes() == before

        code, _scr2, _ = drive_view(
            monkeypatch, editor, [quit_key, "y"]
        )
        assert code == 0
        assert editor.path.read_bytes() == before

    editor = _editor(tmp_path / "upper", _minimal_full())
    editor.set_value("profile.primary.beam_size", 2)
    before = editor.path.read_bytes()
    code, _scr, _ = drive_view(monkeypatch, editor, ["q", "Y"])
    assert code == 0
    assert editor.path.read_bytes() == before


@pytest.mark.parametrize("keep_key", ["n", "\x1b", "\n", "N"])
def test_dialog_keep_keys_return_to_editing(tmp_path, monkeypatch, keep_key):
    editor = _editor(
        tmp_path / keep_key.encode().hex(), _minimal_full()
    )
    editor.set_value("profile.primary.beam_size", 2)
    code, screen, _ = drive_view(
        monkeypatch, editor, ["q", keep_key], stop=True
    )
    assert code is None
    text = "\n".join(screen.lines())
    assert "Discard unsaved changes and quit?" not in text
    assert "unsaved changes" in screen.line(22)
    assert editor.dirty is True
    assert editor.draft_value("profile.primary.beam_size") == 2


def test_esc_in_popup_cancels_popup_not_dialog(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    editor.set_value("profile.primary.beam_size", 2)
    editor.focus("profile.primary.language")
    code, screen, _ = drive_view(
        monkeypatch, editor, ["\n", "\x1b"], stop=True
    )
    assert code is None
    text = "\n".join(screen.lines())
    assert "Discard unsaved changes and quit?" not in text
    assert "+ language " not in text
    assert editor.dirty is True


@pytest.mark.parametrize(
    "mode,keys,size",
    [
        ("normal", ["\x03"], (24, 80)),
        ("picker", ["\n", "\x03"], (24, 80)),
        ("edit", ["\n", "\x03"], (24, 80)),
        ("dialog", ["q", "\x03"], (24, 80)),
        ("too_small", ["\x03"], (9, 60)),
    ],
)
def test_ctrl_c_in_every_mode_exits_130_without_writing(
    tmp_path, monkeypatch, mode, keys, size
):
    editor = _editor(tmp_path / mode, _minimal_full())
    if mode in ("normal", "dialog"):
        editor.focus("profile.primary.key")
    elif mode == "picker":
        editor.focus("profile.primary.language")
    elif mode == "edit":
        editor.focus("profile.primary.beam_size")
    editor.set_value("profile.primary.beam_size", 2)
    before = editor.path.read_bytes()
    height, width = size
    code, _screen, fc = drive_view(
        monkeypatch, editor, keys, height=height, width=width
    )
    assert code == 130
    assert editor.path.read_bytes() == before
    called = [name for name, _args, _kwargs in fc.calls]
    assert "noraw" in called and "echo" in called


def test_keyboard_interrupt_from_loop_maps_to_130(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    target.write_text(_minimal_full(), encoding="utf-8")
    before = target.read_bytes()
    code, _screen, fc = run_tui_fake(
        monkeypatch,
        target,
        lambda path: None,
        keys=[KeyboardInterrupt("signal")],
    )
    assert code == 130
    assert target.read_bytes() == before
    assert "endwin" in [name for name, _args, _kwargs in fc.calls]


def test_exception_in_loop_ends_curses_then_prints_error(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    target.write_text(_minimal_full(), encoding="utf-8")
    before = target.read_bytes()
    events: list[object] = []

    class EventWriter:
        def write(self, text: str) -> int:
            events.append(("stderr", text))
            return len(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr("sys.stderr", EventWriter())
    code, _screen, fc = run_tui_fake(
        monkeypatch,
        target,
        lambda path: None,
        keys=[RuntimeError("boom")],
        events=events,
    )
    assert code == 1
    assert target.read_bytes() == before
    names = [name for name, _args, _kwargs in fc.calls]
    for required in ("noraw", "echo", "curs_set", "endwin"):
        assert required in names
    endwin_index = events.index("endwin")
    stderr_index = next(
        index
        for index, event in enumerate(events)
        if isinstance(event, tuple) and event[0] == "stderr"
    )
    assert endwin_index < stderr_index
    stderr_text = "".join(
        event[1] for event in events if isinstance(event, tuple)
    )
    assert "error: boom" in stderr_text


def test_dynamic_draw_strings_are_ascii_only(tmp_path, monkeypatch):
    directory = tmp_path / "\u914d\u7f6e"
    directory.mkdir()
    cfg = Config(primary=replace(primary_profile(), initial_prompt="\u4f60\u597d"))
    target = directory / "config.toml"
    target.write_text(cfg.to_toml(), encoding="utf-8")
    editor = tui.ConfigEditor.load(target)
    editor.focus("profile.primary.initial_prompt")
    code, screen, fc = drive_view(
        monkeypatch,
        editor,
        ["\n", "!", "\n", "s"],
        stop=True,
    )
    assert code is None
    for call in screen.addstr_calls:
        for char in call[2]:
            assert 0x20 <= ord(char) <= 0x7E, repr(call[2])
    for row in screen.lines():
        for char in row:
            assert 0x20 <= ord(char) <= 0x7E, repr(row)
    assert "?" in "\n".join(screen.lines())


def test_no_colour_output_matches_colour_output(tmp_path, monkeypatch):
    keys = ["j", "j", "j", "\n", "\x15", "2", "\n", "q"]
    target = write_editor(tmp_path, _minimal_full()).path
    results = {}
    for colour in (False, True):
        editor = tui.ConfigEditor.load(target)
        code, screen, fc = drive_view(
            monkeypatch,
            editor,
            keys,
            stop=True,
            has_colors=colour,
        )
        assert code is None
        results[colour] = screen.lines()
        names = [name for name, _args, _kwargs in fc.calls]
        if colour:
            assert "start_color" in names and "init_pair" in names
        else:
            assert "start_color" not in names
    assert results[True] == results[False]


def test_hardware_cursor_only_while_editing(tmp_path, monkeypatch):
    normal = _editor(tmp_path / "normal", _minimal_full())
    code, screen, fc = drive_view(
        monkeypatch, normal, ["j", "j"], stop=True
    )
    assert code is None
    assert screen.move_calls == []
    curs = [args[0] for name, args, _ in fc.calls if name == "curs_set"]
    assert curs == [0, 1]

    editor = _editor(tmp_path / "edit", _minimal_full())
    editor.focus("profile.primary.beam_size")
    code, screen2, fc2 = drive_view(
        monkeypatch, editor, ["\n", "\x1b"], stop=True
    )
    assert code is None
    assert screen2.move_calls
    assert all(row == 5 for row, _col in screen2.move_calls)
    curs2 = [args[0] for name, args, _ in fc2.calls if name == "curs_set"]
    assert curs2 == [0, 1, 0, 1]
    assert screen2.line(5).startswith("> beam_size")


def test_exit_code_matrix_only_0_1_130_and_argparse_2(tmp_path, monkeypatch):
    from speakinput import cli

    with pytest.raises(SystemExit) as excinfo:
        cli._build_parser().parse_args(["--definitely-not-an-option"])
    assert excinfo.value.code == 2

    codes: set[int] = set()
    for key, expected in (("q", 0), ("\x1b", 0), ("\x03", 130)):
        editor = _editor(tmp_path / f"quit-{key.encode().hex()}", _minimal_full())
        code, _scr, _ = drive_view(monkeypatch, editor, [key])
        assert code == expected
        assert code != 3
        codes.add(code)

    dirty = _editor(tmp_path / "discard", _minimal_full())
    dirty.set_value("profile.primary.beam_size", 2)
    code, _scr, _ = drive_view(monkeypatch, dirty, ["q", "y"])
    assert code == 0
    codes.add(code)

    target = tmp_path / "startup-error" / "config.toml"
    target.parent.mkdir(parents=True)
    target.write_text("not toml = = =\n", encoding="utf-8")
    code, _scr, _ = run_tui_fake(
        monkeypatch, target, lambda path: None, keys=["q"]
    )
    assert code == 1
    codes.add(code)

    target2 = tmp_path / "seed-error" / "config.toml"
    target2.parent.mkdir(parents=True)

    def _seed_fail(path):
        raise OSError("no space")

    code, _scr, _ = run_tui_fake(
        monkeypatch, target2, _seed_fail, keys=["q"]
    )
    assert code == 1
    codes.add(code)

    monkeypatch.setenv("TERM", "")
    valid = tmp_path / "term-error" / "config.toml"
    valid.parent.mkdir(parents=True)
    valid.write_text(_minimal_full(), encoding="utf-8")
    code, _scr, _ = run_tui_fake(
        monkeypatch, valid, lambda path: None, keys=["q"]
    )
    assert code == 1
    codes.add(code)

    assert codes <= {0, 1, 130}
    assert 3 not in codes


# --- review additions: strict fake screen, sizes and remaining gaps -------


def test_fake_screen_rejects_out_of_range_writes():
    screen = FakeScreen(10, 20)
    for args in (
        (-1, 0, "x"),
        (10, 0, "x"),
        (0, -1, "x"),
        (0, 20, "x"),
        (0, 19, "ab"),
    ):
        with pytest.raises(AssertionError):
            screen.addstr(*args)
    screen.addstr(9, 19, "x")
    assert screen.line(9)[19] == "x"


@pytest.mark.parametrize(
    "width,height",
    [
        (60, 10),
        (80, 10),
        (80, 24),
        (60, 24),
        (72, 24),
        (70, 24),
        (78, 24),
        (47, 8),
    ],
)
def test_render_paths_never_write_out_of_range(
    tmp_path, monkeypatch, width, height
):
    # Clean normal screen.
    clean = _editor(tmp_path / "clean", _minimal_full())
    code, screen, _ = drive_view(
        monkeypatch, clean, [], height=height, width=width, stop=True
    )
    assert code is None
    assert screen.height == height and screen.width == width
    if width < 60 or height < 10:
        assert screen.line(0).startswith(" too small:")
        return

    # Dirty header + picker popup.
    picker = _editor(tmp_path / "picker", _minimal_full())
    picker.set_value("profile.primary.beam_size", 2)
    picker.focus("transcribe.engine")
    code, _screen, _ = drive_view(
        monkeypatch, picker, ["\n"], height=height, width=width, stop=True
    )
    assert code is None

    # In-place edit mode.
    edit = _editor(tmp_path / "edit", _minimal_full())
    edit.focus("profile.primary.beam_size")
    code, _screen, _ = drive_view(
        monkeypatch,
        edit,
        ["\n", "2"],
        height=height,
        width=width,
        stop=True,
    )
    assert code is None

    # Confirm-discard dialog.
    dialog = _editor(tmp_path / "dialog", _minimal_full())
    dialog.set_value("profile.primary.beam_size", 2)
    code, _screen, _ = drive_view(
        monkeypatch,
        dialog,
        ["q"],
        height=height,
        width=width,
        stop=True,
    )
    assert code is None


@pytest.mark.parametrize("width", [60, 71])
def test_narrow_width_truncates_long_label(tmp_path, monkeypatch, width):
    editor = _editor(tmp_path, _minimal_full())
    label = "listener_restart_min_interval_s"
    editor.focus(f"recovery.{label}")
    code, screen, _ = drive_view(
        monkeypatch, editor, [], height=24, width=width, stop=True
    )
    assert code is None
    row = 2 + 5  # listener_restart_min_interval_s is row 5 of recovery
    cell = screen.text_at(row, 2, 26)
    assert len(cell) == 26
    assert cell.startswith("listener_restart")
    assert cell.endswith("..")
    assert label not in screen.line(row)


def test_wide_width_does_not_truncate_long_label(tmp_path, monkeypatch):
    editor = _editor(tmp_path, _minimal_full())
    label = "listener_restart_min_interval_s"
    editor.focus(f"recovery.{label}")
    code, screen, _ = drive_view(
        monkeypatch, editor, [], height=24, width=72, stop=True
    )
    assert code is None
    row = 2 + 5
    assert screen.text_at(row, 2, len(label)) == label
    assert ".." not in screen.text_at(row, 2, 32)


def test_d1_active_error_replaces_description(tmp_path, monkeypatch):
    cfg = Config(
        transcribe=TranscribeConfig(engine="sherpa_onnx"),
        primary=replace(primary_profile(), model="small"),
    )
    editor = _editor(tmp_path, cfg.to_toml())
    message = editor.initialize_view()
    assert message is not None
    code, screen, _ = drive_view(
        monkeypatch, editor, [], height=10, width=80, stop=True
    )
    assert code is None
    assert screen.line(7).startswith("! profile.primary.model")
    assert _spec("profile.primary.model").help not in "\n".join(
        screen.lines()
    )
    assert "invalid config" in screen.line(8)


def test_run_tui_ignores_locale_error(tmp_path, monkeypatch):
    target = tmp_path / "config.toml"
    target.write_text(_minimal_full(), encoding="utf-8")

    def fail_locale(*args, **kwargs):
        raise tui.locale.Error("unsupported locale")

    monkeypatch.setattr(tui.locale, "setlocale", fail_locale)
    code, screen, fc = run_tui_fake(
        monkeypatch, target, lambda path: None, keys=["q"]
    )
    assert code == 0
    assert screen.erase_count >= 1
    assert "wrapper" in [name for name, _a, _k in fc.calls]
