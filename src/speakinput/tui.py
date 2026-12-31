"""Interactive terminal config editor for `speakinput --tui`.

The headless core (catalog, pure helpers, `ConfigEditor`) never imports
`curses` or `tomlkit`; only `run_tui` and `_run_view` load curses.
"""

from __future__ import annotations

import enum
import locale
import math
import os
import sys
import textwrap
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from speakinput import config as _config
from speakinput.config import (
    VALID_ENGINES,
    VALID_HOTKEYS,
    VALID_INJECT_BACKENDS,
    VALID_ZH_CONVERSION,
    AudioConfig,
    Config,
    InjectConfig,
    RecoveryConfig,
    TranscribeConfig,
    default_config_path,
    primary_profile,
    secondary_profile,
)
from speakinput.languages import VALID_LANGUAGES
from speakinput.models import ENGINES, default_model_for, get_spec, models_for

# --- section and layout constants -----------------------------------------

SECTION_PRIMARY = "profile.primary"
SECTION_SECONDARY = "profile.secondary"
SECTION_AUDIO = "audio"
SECTION_INJECT = "inject"
SECTION_TRANSCRIBE = "transcribe"
SECTION_RECOVERY = "recovery"

SECTION_ORDER = (
    SECTION_PRIMARY,
    SECTION_SECONDARY,
    SECTION_AUDIO,
    SECTION_INJECT,
    SECTION_TRANSCRIBE,
    SECTION_RECOVERY,
)

_TAB_LABELS_FULL = (
    "1 Primary",
    "2 Secondary",
    "3 Audio",
    "4 Inject",
    "5 Transcribe",
    "6 Recovery",
)
_TAB_LABELS_COMPACT = (
    "1 Prim",
    "2 Sec",
    "3 Audio",
    "4 Inject",
    "5 Transc",
    "6 Recov",
)

MIN_COLS = 60
MIN_ROWS = 10
WIDE_COLS = 72
TABS_FULL_COLS = 70
FOOTER_FULL_COLS = 78
SAVED_REMINDER_COLS = 76
WIDE_LABEL_WIDTH = 32
NARROW_LABEL_WIDTH = 26
WIDE_VALUE_COLUMN = 36
NARROW_VALUE_COLUMN = 30
WIDE_VALUE_WIDTH_OFFSET = 37
NARROW_VALUE_WIDTH_OFFSET = 31
HEADER_PATH_RESERVED = 22
SAVED_REMINDER_OFFSET = 48
SAVED_PATH_OFFSET = 11
FLOAT_EDITOR_MAX_LEN = 12
ESC_DELAY_MS = 25
PICKER_TOP_OFFSET = 6

# --- exact user-facing strings --------------------------------------------

HEADER_TITLE = "speakinput config"
DIRTY_STATUS = "* unsaved changes - press s to save"
SAVED_WORD = "saved"
SAVED_REMINDER = "changes take effect on the next start"
REFUSED_STATUS = "not saved: validation failed"
NO_CHANGES_STATUS = "no changes"
SAVE_FAILED_PREFIX = "save failed: "
CONFLICT_MESSAGE = "config file changed on disk; reopen with --tui to reload"
INVALID_CONFIG_STATUS = "invalid config - fix the highlighted field, then save"
APPLE_MODEL_STATUS = "model is ignored while engine is apple"
IGNORED_APPLE = "ignored (apple)"
EMPTY_TEXT = "(empty)"
SYSTEM_DEFAULT = "(system default)"
TEXT_FACTS = (
    "default: built-in vocabulary prompt (901 chars)  empty disables the prompt"
)
TOO_SMALL_LINE1 = " too small: need at least {cols}x{rows}, have {w}x{h}"
TOO_SMALL_LINE2 = " enlarge the terminal, or press q to quit"

# Non-TUI diagnostics (`run_tui`), all sections of docs/ui/config-tui.md §10.
USAGE_HINT = "use -C/--edit-config to edit the file in $EDITOR"
ERROR_CURSES_MISSING = (
    "error: --tui is not available: the curses module is missing on this "
    "platform; " + USAGE_HINT
)
ERROR_TOMLKIT_MISSING = (
    "error: --tui is not available: the tomlkit module is missing; reinstall "
    "speakinput; " + USAGE_HINT
)
ERROR_TERM = (
    "error: --tui needs a working terminal (TERM is unset or dumb); "
    + USAGE_HINT
)
ERROR_TERMINAL_INIT = (
    "error: cannot initialise terminal: {detail}; " + USAGE_HINT
)

DIALOG_TITLE = "unsaved changes"
DIALOG_QUESTION = "Discard unsaved changes and quit?"
DIALOG_YES = " y  discard and quit"
DIALOG_NO = " n  keep editing"
DIALOG_ROWS = ("", DIALOG_QUESTION, "", DIALOG_YES, DIALOG_NO)

# Footer segments: (text, role).
FOOTER_NORMAL_FULL = (
    (" ", "base"),
    ("Up/Down", "strong"),
    (" ", "base"),
    ("move", "base"),
    ("  ", "base"),
    ("Left/Right", "strong"),
    (" ", "base"),
    ("change", "base"),
    ("  ", "base"),
    ("Enter", "strong"),
    (" ", "base"),
    ("open/edit", "base"),
    ("  ", "base"),
    ("Tab", "strong"),
    (" ", "base"),
    ("section", "base"),
    ("  ", "base"),
    ("s", "strong"),
    (" ", "base"),
    ("save", "base"),
    ("  ", "base"),
    ("q", "strong"),
    (" ", "base"),
    ("quit", "base"),
)
FOOTER_NORMAL_COMPACT = (
    (" ", "base"),
    ("^v", "strong"),
    (" ", "base"),
    ("move", "base"),
    ("  ", "base"),
    ("<>", "strong"),
    (" ", "base"),
    ("change", "base"),
    ("  ", "base"),
    ("Enter", "strong"),
    (" ", "base"),
    ("open", "base"),
    ("  ", "base"),
    ("Tab", "strong"),
    (" ", "base"),
    ("sect", "base"),
    ("  ", "base"),
    ("s", "strong"),
    (" ", "base"),
    ("save", "base"),
    ("  ", "base"),
    ("q", "strong"),
    (" ", "base"),
    ("quit", "base"),
)
FOOTER_PICKER = (
    (" ", "base"),
    ("Up/Down", "strong"),
    (" ", "base"),
    ("choose", "base"),
    ("  ", "base"),
    ("PgUp/PgDn", "strong"),
    (" ", "base"),
    ("page", "base"),
    ("  ", "base"),
    ("Enter", "strong"),
    (" ", "base"),
    ("accept", "base"),
    ("  ", "base"),
    ("Esc", "strong"),
    (" ", "base"),
    ("cancel", "base"),
)
FOOTER_EDIT = (
    (" ", "base"),
    ("Enter", "strong"),
    (" ", "base"),
    ("accept", "base"),
    ("  ", "base"),
    ("Esc", "strong"),
    (" ", "base"),
    ("cancel", "base"),
    ("  ", "base"),
    ("Left/Right", "strong"),
    (" ", "base"),
    ("cursor", "base"),
    ("  ", "base"),
    ("Ctrl-U", "strong"),
    (" ", "base"),
    ("clear", "base"),
)
FOOTER_DIALOG = (
    (" ", "base"),
    ("y", "strong"),
    (" discard and quit   ", "base"),
    ("n", "strong"),
    (" / ", "base"),
    ("Esc", "strong"),
    (" keep editing", "base"),
)

# --- static picker notes ---------------------------------------------------

_ENGINE_NOTES = {
    "whispercpp": "whisper.cpp (default)",
    "faster_whisper": "CTranslate2",
    "apple": "macOS SFSpeechRecognizer",
    "sherpa_onnx": "Qwen3-ASR, CPU only",
}
_KEY_NOTES = {
    "alt_r": "right Option",
    "ctrl_r": "right Ctrl",
    "cmd_r": "right Command / Super",
    "shift_r": "right Shift",
    "caps_lock": "Caps Lock",
    "f12": "F12",
}
_LANGUAGE_NOTES = {
    "auto": "detect per utterance",
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
}
_ZH_CONVERSION_NOTES = {
    "off": "leave text as-is",
    "simplified": "Traditional to Simplified",
    "traditional": "Simplified to Traditional",
}
_BACKEND_NOTES = {
    "auto": "platform-driven (recommended)",
    "pynput": "macOS / Windows / X11",
    "wtype": "wlroots Wayland",
    "ydotool": "Wayland (needs ydotoold)",
}
_USE_GPU_NOTES = {
    "auto": "use GPU if the wheel has one",
    "true": "force GPU on",
    "false": "force CPU",
}

# Standard ncurses KEY_* values, used without importing curses at module load.
_CURSES_KEY_DOWN = 258
_CURSES_KEY_UP = 259
_CURSES_KEY_LEFT = 260
_CURSES_KEY_RIGHT = 261
_CURSES_KEY_HOME = 262
_CURSES_KEY_BACKSPACE = 263
_CURSES_KEY_DC = 330
_CURSES_KEY_NPAGE = 338
_CURSES_KEY_PPAGE = 339
_CURSES_KEY_ENTER = 343
_CURSES_KEY_BTAB = 353
_CURSES_KEY_END = 360
_CURSES_KEY_RESIZE = 410

# Fallback attribute bits when curses is unavailable (standard ncurses values).
_FALLBACK_A_BOLD = 1 << 21
_FALLBACK_A_REVERSE = 1 << 18
_FALLBACK_A_UNDERLINE = 1 << 17


class FieldKind(enum.Enum):
    PICKER = "picker"
    TRI_STATE = "tri_state"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    TEXT = "text"
    OPT_INT = "opt_int"
    SECONDARY = "secondary"


@dataclass(frozen=True)
class FieldSpec:
    path: str
    section: str
    key: str
    kind: FieldKind
    label: str
    help: str
    choices: tuple[str, ...] = ()
    min_value: float | None = None
    max_value: float | None = None


def _fs(
    section: str,
    key: str,
    kind: FieldKind,
    help_text: str,
    choices: tuple[str, ...] = (),
    min_value: float | None = None,
    max_value: float | None = None,
) -> FieldSpec:
    return FieldSpec(
        path=f"{section}.{key}",
        section=section,
        key=key,
        kind=kind,
        label=key,
        help=help_text,
        choices=choices,
        min_value=min_value,
        max_value=max_value,
    )


_PROFILE_PRIMARY_SPECS = (
    _fs(
        SECTION_PRIMARY,
        "key",
        FieldKind.PICKER,
        "Hotkey held while speaking; release to type the transcript.",
        choices=VALID_HOTKEYS,
    ),
    _fs(
        SECTION_PRIMARY,
        "model",
        FieldKind.PICKER,
        "Speech model; must be valid for the engine on the Transcribe tab.",
    ),
    _fs(
        SECTION_PRIMARY,
        "language",
        FieldKind.PICKER,
        "Spoken language; auto detects each utterance, explicit skips detection.",
        choices=VALID_LANGUAGES,
    ),
    _fs(
        SECTION_PRIMARY,
        "beam_size",
        FieldKind.INT,
        "Decoder beam width: 1 = greedy (fastest), 2-10 = beam search.",
        min_value=1.0,
        max_value=10.0,
    ),
    _fs(
        SECTION_PRIMARY,
        "zh_conversion",
        FieldKind.PICKER,
        "OpenCC conversion applied when the text contains Chinese characters.",
        choices=VALID_ZH_CONVERSION,
    ),
    _fs(
        SECTION_PRIMARY,
        "initial_prompt",
        FieldKind.TEXT,
        "Vocabulary bias for the decoder; empty disables the prompt.",
    ),
)

_PROFILE_SECONDARY_SPECS = (
    _fs(
        SECTION_SECONDARY,
        "enabled",
        FieldKind.SECONDARY,
        "Add the secondary profile; off removes [profile.secondary] on save.",
    ),
    _fs(
        SECTION_SECONDARY,
        "key",
        FieldKind.PICKER,
        "Hotkey held while speaking; release to type the transcript.",
        choices=VALID_HOTKEYS,
    ),
    _fs(
        SECTION_SECONDARY,
        "model",
        FieldKind.PICKER,
        "Speech model; must be valid for the engine on the Transcribe tab.",
    ),
    _fs(
        SECTION_SECONDARY,
        "language",
        FieldKind.PICKER,
        "Spoken language; auto detects each utterance, explicit skips detection.",
        choices=VALID_LANGUAGES,
    ),
    _fs(
        SECTION_SECONDARY,
        "beam_size",
        FieldKind.INT,
        "Decoder beam width: 1 = greedy (fastest), 2-10 = beam search.",
        min_value=1.0,
        max_value=10.0,
    ),
    _fs(
        SECTION_SECONDARY,
        "zh_conversion",
        FieldKind.PICKER,
        "OpenCC conversion applied when the text contains Chinese characters.",
        choices=VALID_ZH_CONVERSION,
    ),
    _fs(
        SECTION_SECONDARY,
        "initial_prompt",
        FieldKind.TEXT,
        "Vocabulary bias for the decoder; empty disables the prompt.",
    ),
)

CATALOG: tuple[FieldSpec, ...] = (
    *_PROFILE_PRIMARY_SPECS,
    *_PROFILE_SECONDARY_SPECS,
    _fs(
        SECTION_AUDIO,
        "device",
        FieldKind.OPT_INT,
        "Input device index (speakinput --list-devices); empty = system default.",
        min_value=0.0,
        max_value=64.0,
    ),
    _fs(
        SECTION_AUDIO,
        "sample_rate",
        FieldKind.INT,
        "Input sample rate in Hz; whisper expects 16000.",
        min_value=8000.0,
        max_value=192000.0,
    ),
    _fs(
        SECTION_AUDIO,
        "silence_threshold",
        FieldKind.FLOAT,
        "RMS silence floor; 0 disables the gates and watchdog.",
        min_value=0.0,
        max_value=1.0,
    ),
    _fs(
        SECTION_AUDIO,
        "vad_noise_margin",
        FieldKind.FLOAT,
        "Speech gate: frame must exceed noise floor by this factor (2.0 = 6 dB).",
        min_value=1.0,
        max_value=20.0,
    ),
    _fs(
        SECTION_AUDIO,
        "vad_min_speech_ms",
        FieldKind.FLOAT,
        "Speech needed before transcribing, in ms; 0 accepts any frame.",
        min_value=0.0,
        max_value=5000.0,
    ),
    _fs(
        SECTION_AUDIO,
        "dead_mic_consecutive",
        FieldKind.INT,
        "Warn after this many silent recordings in a row; 0 disables.",
        min_value=0.0,
        max_value=100.0,
    ),
    _fs(
        SECTION_AUDIO,
        "auto_stop_seconds",
        FieldKind.FLOAT,
        "Auto-stop after this many silent seconds while held; 0 = release to stop.",
        min_value=0.0,
        max_value=600.0,
    ),
    _fs(
        SECTION_AUDIO,
        "prev_clip_window_seconds",
        FieldKind.FLOAT,
        "Reuse the last transcript as a prompt within this window; 0 disables.",
        min_value=0.0,
        max_value=3600.0,
    ),
    _fs(
        SECTION_AUDIO,
        "pause_media",
        FieldKind.BOOL,
        "Pause playing media while recording and resume on release.",
    ),
    _fs(
        SECTION_INJECT,
        "restore_clipboard_ms",
        FieldKind.INT,
        "Delay before restoring the clipboard (clipboard backends only).",
        min_value=0.0,
        max_value=5000.0,
    ),
    _fs(
        SECTION_INJECT,
        "trailing_space",
        FieldKind.BOOL,
        "Append one space after each transcript; turn off for code editors.",
    ),
    _fs(
        SECTION_INJECT,
        "backend",
        FieldKind.PICKER,
        "Output backend; auto picks one for the platform.",
        choices=VALID_INJECT_BACKENDS,
    ),
    _fs(
        SECTION_TRANSCRIBE,
        "engine",
        FieldKind.PICKER,
        "Engine for speech recognition; changing it may reset profile models.",
        choices=VALID_ENGINES,
    ),
    _fs(
        SECTION_TRANSCRIBE,
        "use_gpu",
        FieldKind.TRI_STATE,
        "GPU acceleration: auto uses the GPU if the wheel has one.",
    ),
    _fs(
        SECTION_TRANSCRIBE,
        "gpu_device",
        FieldKind.INT,
        "GPU index when several GPUs are present.",
        min_value=0.0,
        max_value=32.0,
    ),
    _fs(
        SECTION_TRANSCRIBE,
        "n_threads",
        FieldKind.INT,
        "CPU threads for the CPU path; 0 = auto (min(4, cores)).",
        min_value=0.0,
        max_value=256.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "transcribe_retries",
        FieldKind.INT,
        "Model reloads and retries when transcribe fails; 0 = no retry.",
        min_value=0.0,
        max_value=20.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "transcribe_backoff_s",
        FieldKind.FLOAT,
        "Seconds to wait between transcribe retries; 0 = retry immediately.",
        min_value=0.0,
        max_value=60.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "mic_failover_scan",
        FieldKind.BOOL,
        "Scan all input devices when the configured mic disappears.",
    ),
    _fs(
        SECTION_RECOVERY,
        "mic_open_retries",
        FieldKind.INT,
        "Retries to open the audio stream before the error is shown.",
        min_value=0.0,
        max_value=20.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "injector_fallback",
        FieldKind.BOOL,
        "Try the next backend in the chain when injection fails.",
    ),
    _fs(
        SECTION_RECOVERY,
        "listener_restart_min_interval_s",
        FieldKind.FLOAT,
        "Listener dying again within this many s is fatal; 0 = always restart.",
        min_value=0.0,
        max_value=3600.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "transcribe_timeout_s",
        FieldKind.FLOAT,
        "Abandon transcribe after this many seconds; 0 = no timeout.",
        min_value=0.0,
        max_value=3600.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "inject_timeout_s",
        FieldKind.FLOAT,
        "Abandon inject after this many seconds; 0 = no timeout.",
        min_value=0.0,
        max_value=3600.0,
    ),
    _fs(
        SECTION_RECOVERY,
        "busy_lock_timeout_s",
        FieldKind.FLOAT,
        "Release a stuck busy lock after this many seconds; 0 = off.",
        min_value=0.0,
        max_value=3600.0,
    ),
)

_CATALOG_BY_PATH = {spec.path: spec for spec in CATALOG}
_SECTION_ROWS = {
    section: tuple(spec for spec in CATALOG if spec.section == section)
    for section in SECTION_ORDER
}
_ENABLED_PATH = f"{SECTION_SECONDARY}.enabled"
_ENGINE_PATH = f"{SECTION_TRANSCRIBE}.engine"
_SECONDARY_DATA_PATHS = tuple(
    spec.path
    for spec in CATALOG
    if spec.section == SECTION_SECONDARY and spec.kind is not FieldKind.SECONDARY
)
_PROFILE_KEYS = ("key", "model", "language", "beam_size", "zh_conversion", "initial_prompt")
_DATA_PATHS_BY_LENGTH = tuple(
    sorted(
        (spec.path for spec in CATALOG if spec.kind is not FieldKind.SECONDARY),
        key=len,
        reverse=True,
    )
)


class Key(enum.Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    ENTER = "enter"
    ESC = "esc"
    TAB = "tab"
    BTAB = "btab"
    HOME = "home"
    END = "end"
    PGUP = "pgup"
    PGDN = "pgdn"
    BACKSPACE = "backspace"
    DELETE = "delete"
    CTRL_U = "ctrl_u"
    CTRL_C = "ctrl_c"
    RESIZE = "resize"
    IGNORED = "ignored"
    CHAR = "char"


class SaveKind(enum.Enum):
    SAVED = "saved"
    CLEAN = "clean"
    INVALID = "invalid"
    FAILED = "failed"


@dataclass(frozen=True)
class SaveOutcome:
    kind: SaveKind
    message: str
    field_path: str | None = None
    written: Path | None = None


class ConfigFileError(Exception):
    """Config file could not be read, parsed, or typed-checked for the editor."""


class _Mode(enum.Enum):
    NORMAL = "normal"
    PICKER = "picker"
    EDIT = "edit"
    DIALOG = "dialog"


class _StatusKind(enum.Enum):
    INFO = "info"
    DANGER = "danger"
    SAVED = "saved"


@dataclass(frozen=True)
class _Status:
    kind: _StatusKind
    text: str


@dataclass(frozen=True)
class _Columns:
    label_width: int
    value_column: int
    value_width: int


# --- pure helpers ----------------------------------------------------------


def _is_model_spec(spec: FieldSpec) -> bool:
    return (
        spec.kind is FieldKind.PICKER
        and spec.key == "model"
        and spec.section in (SECTION_PRIMARY, SECTION_SECONDARY)
    )


def _fmt_num(value: float | int) -> str:
    number = float(value)
    if math.isfinite(number):
        text = repr(number)
        if text.endswith(".0"):
            return text[:-2]
        return text
    return str(value)


def field_choices(spec: FieldSpec, config: Config) -> tuple[str, ...]:
    """Resolve the closed option list for a picker or tri-state row."""
    if spec.kind is FieldKind.TRI_STATE:
        return ("auto", "true", "false")
    if spec.kind is not FieldKind.PICKER:
        return ()
    if _is_model_spec(spec):
        engine = config.transcribe.engine
        if engine in ENGINES and engine != "apple":
            return models_for(engine)
        return ()
    return spec.choices


def field_default(spec: FieldSpec) -> object:
    """Value of the field in a default config."""
    if spec.kind is FieldKind.SECONDARY:
        return False
    if spec.section == SECTION_PRIMARY:
        return getattr(primary_profile(), spec.key)
    if spec.section == SECTION_SECONDARY:
        return getattr(secondary_profile(), spec.key)
    defaults: dict[str, Any] = {
        SECTION_AUDIO: AudioConfig(),
        SECTION_INJECT: InjectConfig(),
        SECTION_TRANSCRIBE: TranscribeConfig(),
        SECTION_RECOVERY: RecoveryConfig(),
    }
    return getattr(defaults[spec.section], spec.key)


def field_notes(
    spec: FieldSpec, config: Config
) -> tuple[tuple[str, str], ...]:
    """Option notes aligned to `field_choices` order."""
    if _is_model_spec(spec):
        engine = config.transcribe.engine
        if engine not in ENGINES or engine == "apple":
            return ()
        notes: list[tuple[str, str]] = []
        for name in models_for(engine):
            model_spec = get_spec(engine, name)
            if model_spec is not None and model_spec.english_only:
                note = "English-only"
            elif engine == "whispercpp" and (
                name.endswith("-q5_0") or name.endswith("-q8_0")
            ):
                note = "multilingual, quantised"
            elif engine == "sherpa_onnx":
                note = "multilingual"
            else:
                note = "multilingual"
            notes.append((name, note))
        return tuple(notes)
    if spec.kind is FieldKind.TRI_STATE:
        table = _USE_GPU_NOTES
        return tuple((opt, table.get(opt, "")) for opt in field_choices(spec, config))
    if spec.kind is not FieldKind.PICKER:
        return ()
    tables = {
        "engine": _ENGINE_NOTES,
        "key": _KEY_NOTES,
        "language": _LANGUAGE_NOTES,
        "zh_conversion": _ZH_CONVERSION_NOTES,
        "backend": _BACKEND_NOTES,
    }
    table = tables.get(spec.key)
    if table is None:
        return ()
    return tuple((opt, table.get(opt, "")) for opt in field_choices(spec, config))


def format_value(spec: FieldSpec, value: object, config: Config) -> str:
    """Display string for a stored value (raw; the view sanitizes)."""
    try:
        if _is_model_spec(spec) and config.transcribe.engine == "apple":
            return IGNORED_APPLE
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            return "[x]" if bool(value) else "[ ]"
        if spec.kind is FieldKind.TRI_STATE:
            if value is None:
                return "auto"
            if value is True:
                return "true"
            if value is False:
                return "false"
            return str(value)
        if spec.kind is FieldKind.OPT_INT:
            if value is None:
                return SYSTEM_DEFAULT
            return str(value)
        if spec.kind is FieldKind.FLOAT:
            try:
                text = repr(float(value))
            except (TypeError, ValueError):
                return str(value)
            if text.endswith(".0"):
                text = text[:-2]
            return text
        if spec.kind is FieldKind.TEXT:
            if value == "":
                return EMPTY_TEXT
            return str(value)
        if spec.kind is FieldKind.PICKER:
            return str(value)
        return str(value)
    except Exception:
        try:
            return str(value)
        except Exception:
            return "?"


def sanitize_display(text: str) -> str:
    """Map a dynamic string to printable ASCII, escaping tab/newline/CR."""
    out: list[str] = []
    for char in str(text):
        if char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        elif char == "\t":
            out.append("\\t")
        elif 0x20 <= ord(char) <= 0x7E:
            out.append(char)
        else:
            out.append("?")
    return "".join(out)


def parse_input(spec: FieldSpec, text: str) -> int | float | str | None:
    """Parse and bound-check an editor buffer on commit."""
    if spec.kind is FieldKind.INT:
        min_text = _fmt_num(spec.min_value if spec.min_value is not None else 0.0)
        max_text = _fmt_num(spec.max_value if spec.max_value is not None else 0.0)
        if not text or not text.isascii() or not text.isdigit():
            raise ValueError(
                f"enter a whole number from {min_text} to {max_text}"
            )
        value = int(text)
        if (spec.min_value is not None and value < spec.min_value) or (
            spec.max_value is not None and value > spec.max_value
        ):
            raise ValueError(
                f"enter a whole number from {min_text} to {max_text}"
            )
        return value
    if spec.kind is FieldKind.FLOAT:
        min_text = _fmt_num(spec.min_value if spec.min_value is not None else 0.0)
        max_text = _fmt_num(spec.max_value if spec.max_value is not None else 0.0)
        try:
            value_f = float(text)
        except (ValueError, OverflowError):
            raise ValueError(f"enter a number from {min_text} to {max_text}") from None
        if not math.isfinite(value_f):
            raise ValueError(f"enter a number from {min_text} to {max_text}")
        if (spec.min_value is not None and value_f < spec.min_value) or (
            spec.max_value is not None and value_f > spec.max_value
        ):
            raise ValueError(f"enter a number from {min_text} to {max_text}")
        return value_f
    if spec.kind is FieldKind.OPT_INT:
        min_text = _fmt_num(spec.min_value if spec.min_value is not None else 0.0)
        max_text = _fmt_num(spec.max_value if spec.max_value is not None else 64.0)
        stripped = text.strip()
        if stripped == "":
            return None
        if not stripped.isascii() or not stripped.isdigit():
            raise ValueError(
                f"enter a device index from {min_text} to {max_text}, "
                f"or leave empty for the system default"
            )
        value_i = int(stripped)
        if (spec.min_value is not None and value_i < spec.min_value) or (
            spec.max_value is not None and value_i > spec.max_value
        ):
            raise ValueError(
                f"enter a device index from {min_text} to {max_text}, "
                f"or leave empty for the system default"
            )
        return value_i
    if spec.kind is FieldKind.TEXT:
        return text
    raise ValueError(f"cannot parse {spec.kind.value} field {spec.path}")


def get_field(config: Config, path: str) -> object:
    """Read one catalog leaf from a config."""
    spec = _CATALOG_BY_PATH.get(path)
    if spec is None:
        raise ValueError(f"unknown field {path!r}")
    if spec.kind is FieldKind.SECONDARY:
        return config.secondary is not None
    if spec.section == SECTION_PRIMARY:
        return getattr(config.primary, spec.key)
    if spec.section == SECTION_SECONDARY:
        if config.secondary is None:
            return None
        return getattr(config.secondary, spec.key)
    section_values: dict[str, Any] = {
        SECTION_AUDIO: config.audio,
        SECTION_INJECT: config.inject,
        SECTION_TRANSCRIBE: config.transcribe,
        SECTION_RECOVERY: config.recovery,
    }
    return getattr(section_values[spec.section], spec.key)


def replace_field(config: Config, path: str, value: object) -> Config:
    """Return a copy of a config with one catalog leaf set."""
    spec = _CATALOG_BY_PATH.get(path)
    if spec is None:
        raise ValueError(f"unknown field {path!r}")
    if spec.kind is FieldKind.SECONDARY:
        if value:
            secondary = (
                config.secondary
                if config.secondary is not None
                else secondary_profile()
            )
        else:
            secondary = None
        return replace(config, secondary=secondary)
    if spec.section == SECTION_PRIMARY:
        return replace(
            config, primary=replace(config.primary, **{spec.key: value})
        )
    if spec.section == SECTION_SECONDARY:
        base = (
            config.secondary
            if config.secondary is not None
            else secondary_profile()
        )
        return replace(config, secondary=replace(base, **{spec.key: value}))
    attr = {
        SECTION_AUDIO: "audio",
        SECTION_INJECT: "inject",
        SECTION_TRANSCRIBE: "transcribe",
        SECTION_RECOVERY: "recovery",
    }[spec.section]
    section_obj = getattr(config, attr)
    return replace(config, **{attr: replace(section_obj, **{spec.key: value})})


def map_validation_error(message: str) -> str | None:
    """Map a `Config.validate()` message to the field to select."""
    for path in _DATA_PATHS_BY_LENGTH:
        if message.startswith(path + " "):
            return path
    if message.startswith("profile.primary: "):
        return f"{SECTION_PRIMARY}.language"
    if message.startswith("profile.secondary: "):
        return f"{SECTION_SECONDARY}.language"
    if message.startswith("primary and secondary profiles share the same key"):
        return f"{SECTION_SECONDARY}.key"
    return None


def describe_engine_change(before: Config, after: Config) -> str:
    """Exact status info after the engine picker changes the engine."""
    engine = after.transcribe.engine
    base = f"engine set to {engine}"
    changed: list[tuple[str, str]] = []
    if before.primary.model != after.primary.model:
        changed.append(("primary", after.primary.model))
    if after.secondary is not None and (
        before.secondary is None
        or before.secondary.model != after.secondary.model
    ):
        changed.append(("secondary", after.secondary.model))
    if not changed:
        return base
    names = ", ".join(f"{label}.model" for label, _ in changed)
    return f"{base}; reset {names} to {changed[0][1]}"


# --- editor ----------------------------------------------------------------


def _profile_from_values(values: dict[str, object], section: str) -> Any:
    base = primary_profile() if section == SECTION_PRIMARY else secondary_profile()
    return replace(
        base,
        **{
            key: values[f"{section}.{key}"]
            for key in _PROFILE_KEYS
        },
    )


def _build_config(values: dict[str, object]) -> Config:
    primary = _profile_from_values(values, SECTION_PRIMARY)
    secondary = (
        _profile_from_values(values, SECTION_SECONDARY)
        if values[_ENABLED_PATH]
        else None
    )
    audio = AudioConfig(
        **{
            spec.key: values[spec.path]
            for spec in _SECTION_ROWS[SECTION_AUDIO]
        }
    )
    inject = InjectConfig(
        **{
            spec.key: values[spec.path]
            for spec in _SECTION_ROWS[SECTION_INJECT]
        }
    )
    transcribe = TranscribeConfig(
        **{
            spec.key: values[spec.path]
            for spec in _SECTION_ROWS[SECTION_TRANSCRIBE]
        }
    )
    recovery = RecoveryConfig(
        **{
            spec.key: values[spec.path]
            for spec in _SECTION_ROWS[SECTION_RECOVERY]
        }
    )
    return Config(
        primary=primary,
        secondary=secondary,
        audio=audio,
        inject=inject,
        transcribe=transcribe,
        recovery=recovery,
    )


def _value_matches_kind(kind: FieldKind, value: object) -> bool:
    if kind in (FieldKind.PICKER, FieldKind.TEXT):
        return isinstance(value, str)
    if kind is FieldKind.BOOL:
        return isinstance(value, bool)
    if kind is FieldKind.INT:
        return isinstance(value, int) and not isinstance(value, bool)
    if kind is FieldKind.FLOAT:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if kind is FieldKind.OPT_INT:
        return value is None or (
            isinstance(value, int) and not isinstance(value, bool)
        )
    if kind is FieldKind.TRI_STATE:
        return value is None or isinstance(value, bool)
    return True


class ConfigEditor:
    """Headless editing state for the config TUI."""

    def __init__(
        self,
        *,
        path: Path,
        original_bytes: bytes,
        original_text: str,
        original: Config,
        values: dict[str, object],
        retained_secondary: Any,
        file_present: bool,
    ) -> None:
        self._path = path
        self._original_bytes = original_bytes
        self._original_text = original_text
        self._original = original
        self._values = values
        self._retained_secondary = retained_secondary
        self._file_present = file_present
        self._active_section = SECTION_PRIMARY
        self._active_path = CATALOG[0].path
        self._section_focus: dict[str, str] = {SECTION_PRIMARY: CATALOG[0].path}

    @classmethod
    def load(cls, path: Path) -> ConfigEditor:
        target = Path(path).expanduser()
        try:
            raw = target.read_bytes()
        except FileNotFoundError:
            raw = b""
        except OSError as exc:
            raise ConfigFileError(str(exc)) from exc
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConfigFileError(str(exc)) from exc
        if text.startswith("\ufeff"):
            raise ConfigFileError("UTF-8 BOM is not supported")
        try:
            data = {} if not text.strip() else tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigFileError(str(exc)) from exc
        try:
            config = Config.from_dict(data)
        except (TypeError, AttributeError, ValueError) as exc:
            raise ConfigFileError(str(exc)) from exc
        for spec in CATALOG:
            if spec.kind is FieldKind.SECONDARY:
                continue
            if spec.section == SECTION_SECONDARY and config.secondary is None:
                continue
            value = get_field(config, spec.path)
            if not _value_matches_kind(spec.kind, value):
                raise ConfigFileError(
                    f"{spec.path}: expected {spec.kind.value}, "
                    f"got {type(value).__name__} ({value!r})"
                )
        values: dict[str, object] = {}
        for spec in CATALOG:
            if spec.kind is FieldKind.SECONDARY:
                values[spec.path] = config.secondary is not None
            elif spec.section == SECTION_SECONDARY:
                source = (
                    config.secondary
                    if config.secondary is not None
                    else secondary_profile()
                )
                values[spec.path] = getattr(source, spec.key)
            else:
                value = get_field(config, spec.path)
                if spec.kind is FieldKind.FLOAT:
                    value = float(value)  # type: ignore[arg-type]
                values[spec.path] = value
        original = _build_config(values)
        return cls(
            path=target,
            original_bytes=raw,
            original_text=text,
            original=original,
            values=values,
            retained_secondary=original.secondary,
            file_present=bool(raw),
        )

    @property
    def path(self) -> Path:
        return self._path

    @property
    def original_bytes(self) -> bytes:
        return self._original_bytes

    @property
    def original_text(self) -> str:
        return self._original_text

    @property
    def original(self) -> Config:
        return self._original

    @property
    def config(self) -> Config:
        return _build_config(self._values)

    @property
    def dirty(self) -> bool:
        return self.config != self._original

    @property
    def active_section(self) -> str:
        return self._active_section

    @property
    def active_path(self) -> str:
        return self._active_path

    @property
    def file_present(self) -> bool:
        return self._file_present

    def spec(self, path: str) -> FieldSpec:
        spec = _CATALOG_BY_PATH.get(path)
        if spec is None:
            raise ValueError(f"unknown field {path!r}")
        return spec

    def draft_value(self, path: str) -> object:
        """Current per-field draft value, including disabled secondary rows."""
        self.spec(path)
        return self._values[path]

    def is_enabled(self, path: str) -> bool:
        spec = self.spec(path)
        if spec.kind is FieldKind.SECONDARY:
            return True
        if spec.section == SECTION_SECONDARY:
            return bool(self._values[_ENABLED_PATH])
        return True

    def focus(self, path: str) -> None:
        self.spec(path)
        target = path
        if not self.is_enabled(path):
            target = _ENABLED_PATH
        target_spec = self.spec(target)
        self._active_path = target
        self._active_section = target_spec.section
        self._section_focus[target_spec.section] = target

    def focus_section(self, section: str) -> None:
        if section not in SECTION_ORDER:
            raise ValueError(f"unknown section {section!r}")
        remembered = self._section_focus.get(section)
        if (
            remembered is None
            or not self.is_enabled(remembered)
            or self.spec(remembered).section != section
        ):
            remembered = None
            for spec in _SECTION_ROWS[section]:
                if self.is_enabled(spec.path):
                    remembered = spec.path
                    break
        if remembered is None:
            raise ValueError(f"no enabled field in section {section!r}")
        self.focus(remembered)

    def move_focus(self, delta: int) -> None:
        if delta == 0:
            return
        rows = [spec.path for spec in _SECTION_ROWS[self._active_section]]
        enabled = [path for path in rows if self.is_enabled(path)]
        if not enabled:
            return
        try:
            current = enabled.index(self._active_path)
        except ValueError:
            current = 0
        target = max(0, min(current + delta, len(enabled) - 1))
        self.focus(enabled[target])

    def _enabled_model_paths(self) -> tuple[str, ...]:
        paths: list[str] = []
        if self.is_enabled(f"{SECTION_PRIMARY}.model"):
            paths.append(f"{SECTION_PRIMARY}.model")
        if self.is_enabled(f"{SECTION_SECONDARY}.model"):
            paths.append(f"{SECTION_SECONDARY}.model")
        return tuple(paths)

    def next_value(self, path: str, delta: int) -> object:
        spec = self.spec(path)
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            return delta > 0
        if spec.kind in (FieldKind.PICKER, FieldKind.TRI_STATE):
            choices = field_choices(spec, self.config)
            if not choices:
                raise ValueError(f"no choices for {spec.path}")
            current = format_value(spec, self._values[path], self.config)
            if current in choices:
                index = (choices.index(current) + delta) % len(choices)
            else:
                index = 0 if delta > 0 else len(choices) - 1
            chosen = choices[index]
            if spec.kind is FieldKind.TRI_STATE:
                if chosen == "auto":
                    return None
                if chosen == "true":
                    return True
                return False
            return chosen
        raise ValueError(f"{spec.path} is not a cyclic field")

    def _normalise_value(self, spec: FieldSpec, value: object) -> object:
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            if not isinstance(value, bool):
                raise ValueError(f"{spec.path} expects a bool")
            return value
        if spec.kind is FieldKind.INT:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{spec.path} expects an int")
            if not _value_in_range(value, spec):
                raise ValueError(f"{spec.path} is out of range")
            return value
        if spec.kind is FieldKind.FLOAT:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{spec.path} expects a number")
            if not math.isfinite(value):
                raise ValueError(f"{spec.path} expects a finite number")
            if not _value_in_range(value, spec):
                raise ValueError(f"{spec.path} is out of range")
            return float(value)
        if spec.kind is FieldKind.TEXT:
            if not isinstance(value, str):
                raise ValueError(f"{spec.path} expects text")
            return value
        if spec.kind is FieldKind.OPT_INT:
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{spec.path} expects an int or None")
            if not _value_in_range(value, spec):
                raise ValueError(f"{spec.path} is out of range")
            return value
        if spec.kind is FieldKind.PICKER:
            if not isinstance(value, str):
                raise ValueError(f"{spec.path} expects a choice string")
            choices = field_choices(spec, self.config)
            if not choices or value not in choices:
                raise ValueError(f"{spec.path} value {value!r} is not allowed")
            return value
        if spec.kind is FieldKind.TRI_STATE:
            if not (value is None or isinstance(value, bool)):
                raise ValueError(f"{spec.path} expects None or a bool")
            return value
        raise ValueError(f"unhandled field kind {spec.kind}")

    def _apply_engine_rule(
        self,
        values: dict[str, object],
        engine: str,
        sections: tuple[str, ...] = (SECTION_PRIMARY, SECTION_SECONDARY),
    ) -> None:
        if engine not in ENGINES or engine == "apple":
            return
        allowed = models_for(engine)
        default = default_model_for(engine)
        for section in sections:
            if section == SECTION_SECONDARY and not values[_ENABLED_PATH]:
                continue
            model_path = f"{section}.model"
            if values[model_path] not in allowed:
                values[model_path] = default

    def set_value(self, path: str, value: object) -> None:
        spec = self.spec(path)
        normalised = self._normalise_value(spec, value)
        values = dict(self._values)
        values[path] = normalised
        retained = self._retained_secondary
        if path == _ENGINE_PATH:
            self._apply_engine_rule(values, str(normalised))
        elif path == _ENABLED_PATH:
            currently_enabled = bool(self._values[_ENABLED_PATH])
            if normalised is True:
                if not currently_enabled:
                    source = (
                        self._retained_secondary
                        if self._retained_secondary is not None
                        else secondary_profile()
                    )
                    for key in _PROFILE_KEYS:
                        values[f"{SECTION_SECONDARY}.{key}"] = getattr(source, key)
                    self._apply_engine_rule(
                        values,
                        str(values[_ENGINE_PATH]),
                        (SECTION_SECONDARY,),
                    )
            else:
                if currently_enabled:
                    retained = _profile_from_values(
                        self._values, SECTION_SECONDARY
                    )
                values[_ENABLED_PATH] = False
        self._values = values
        self._retained_secondary = retained
        if path == _ENABLED_PATH and normalised is False:
            if self._active_path in _SECONDARY_DATA_PATHS:
                self._active_section = SECTION_SECONDARY
                self._active_path = _ENABLED_PATH
                self._section_focus[SECTION_SECONDARY] = _ENABLED_PATH

    def validate_current(self) -> str | None:
        try:
            self.config.validate()
        except (ValueError, TypeError) as exc:
            return str(exc)
        return None

    def build_config(self) -> Config:
        cfg = self.config
        try:
            cfg.validate()
        except (ValueError, TypeError) as exc:
            raise ValueError(str(exc)) from None
        return cfg

    def initialize_view(self) -> str | None:
        message = self.validate_current()
        if message:
            mapped = map_validation_error(message)
            if mapped:
                self.focus(mapped)
        return message

    def save(self) -> SaveOutcome:
        try:
            cfg = self.build_config()
        except ValueError as exc:
            message = str(exc)
            return SaveOutcome(
                SaveKind.INVALID,
                message,
                map_validation_error(message),
                None,
            )
        if not self.dirty and self.path.exists():
            return SaveOutcome(SaveKind.CLEAN, NO_CHANGES_STATUS, None, None)
        try:
            disk = self.path.read_bytes()
        except FileNotFoundError:
            disk = b""
        except OSError:
            return SaveOutcome(
                SaveKind.FAILED, CONFLICT_MESSAGE, None, None
            )
        if disk != self._original_bytes:
            return SaveOutcome(SaveKind.FAILED, CONFLICT_MESSAGE, None, None)
        try:
            written = save_config_preserving(
                cfg, self.path, self._original_text
            )
        except (OSError, ValueError) as exc:
            return SaveOutcome(SaveKind.FAILED, str(exc), None, None)
        try:
            raw = self.path.read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return SaveOutcome(SaveKind.FAILED, str(exc), None, None)
        self._original = cfg
        self._original_bytes = raw
        self._original_text = text
        self._file_present = True
        if cfg.secondary is None:
            self._retained_secondary = None
        return SaveOutcome(
            SaveKind.SAVED, f"saved {written}", None, written
        )


def save_config_preserving(
    config: Config, path: Path, original_text: str
) -> Path:
    """Delegate to `speakinput.config.save_config_preserving`."""
    return _config.save_config_preserving(config, path, original_text)


def _value_in_range(value: float | int, spec: FieldSpec) -> bool:
    if spec.min_value is not None and value < spec.min_value:
        return False
    if spec.max_value is not None and value > spec.max_value:
        return False
    return True


# --- key normalization -----------------------------------------------------


_CURSES_INT_KEYS = {
    _CURSES_KEY_UP: Key.UP,
    _CURSES_KEY_DOWN: Key.DOWN,
    _CURSES_KEY_LEFT: Key.LEFT,
    _CURSES_KEY_RIGHT: Key.RIGHT,
    _CURSES_KEY_ENTER: Key.ENTER,
    _CURSES_KEY_HOME: Key.HOME,
    _CURSES_KEY_END: Key.END,
    _CURSES_KEY_PPAGE: Key.PGUP,
    _CURSES_KEY_NPAGE: Key.PGDN,
    _CURSES_KEY_BACKSPACE: Key.BACKSPACE,
    _CURSES_KEY_DC: Key.DELETE,
    _CURSES_KEY_BTAB: Key.BTAB,
    _CURSES_KEY_RESIZE: Key.RESIZE,
}


def normalize_key(raw: str | int) -> tuple[Key, str]:
    """Translate a `get_wch` result (or fake input) to a canonical key."""
    if isinstance(raw, str):
        if len(raw) != 1:
            return Key.IGNORED, ""
        char = raw
        if char == "\x03":
            return Key.CTRL_C, ""
        if char in ("\n", "\r"):
            return Key.ENTER, ""
        if char == "\x1b":
            return Key.ESC, ""
        if char == "\t":
            return Key.TAB, ""
        if char in ("\x7f", "\x08"):
            return Key.BACKSPACE, ""
        if char == "\x15":
            return Key.CTRL_U, ""
        if 0x20 <= ord(char) <= 0x7E:
            return Key.CHAR, char
        return Key.IGNORED, ""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return _CURSES_INT_KEYS.get(raw, Key.IGNORED), ""
    return Key.IGNORED, ""


# --- view helpers ----------------------------------------------------------


def init_colors(curses_mod: Any = None) -> dict[str, int]:
    """Build the seven role attributes; tolerate missing/uninitialised curses."""
    if curses_mod is None:
        try:
            import curses as curses_mod  # type: ignore[no-redef]
        except ImportError:
            curses_mod = None
    if curses_mod is not None:
        a_normal = getattr(curses_mod, "A_NORMAL", 0)
        a_bold = getattr(curses_mod, "A_BOLD", _FALLBACK_A_BOLD)
        a_reverse = getattr(curses_mod, "A_REVERSE", _FALLBACK_A_REVERSE)
        a_underline = getattr(curses_mod, "A_UNDERLINE", _FALLBACK_A_UNDERLINE)
    else:
        a_normal = 0
        a_bold = _FALLBACK_A_BOLD
        a_reverse = _FALLBACK_A_REVERSE
        a_underline = _FALLBACK_A_UNDERLINE
    use_color = False
    if curses_mod is not None:
        try:
            has_colors = getattr(curses_mod, "has_colors", None)
            if has_colors is not None and has_colors():
                curses_mod.start_color()
                use_default = getattr(curses_mod, "use_default_colors", None)
                if use_default is None:
                    raise RuntimeError("use_default_colors unavailable")
                use_default()
                curses_mod.init_pair(1, curses_mod.COLOR_RED, -1)
                curses_mod.init_pair(2, curses_mod.COLOR_GREEN, -1)
                use_color = True
        except Exception:
            use_color = False
    pair_danger = 0
    pair_ok = 0
    if use_color:
        pair_danger = _color_pair(curses_mod, 1)
        pair_ok = _color_pair(curses_mod, 2)
    return {
        "base": a_normal,
        "strong": a_bold,
        "selected": a_reverse | a_bold,
        "reverse": a_reverse,
        "edit": a_underline,
        "danger": pair_danger | a_bold,
        "ok": pair_ok | a_bold,
    }


def _color_pair(curses_mod: Any, number: int) -> int:
    color_pair = getattr(curses_mod, "color_pair", None)
    if color_pair is not None:
        try:
            return int(color_pair(number))
        except Exception:
            pass
    return number << 8


def _call_curses(curses_mod: Any, name: str, *args: object) -> None:
    func = getattr(curses_mod, name, None)
    if func is None:
        return
    try:
        func(*args)
    except Exception:
        return


def _call_screen_keypad(stdscr: Any, flag: bool) -> None:
    keypad = getattr(stdscr, "keypad", None)
    if keypad is None:
        return
    try:
        keypad(flag)
    except Exception:
        return


def _enter_terminal(stdscr: Any, curses_mod: Any) -> None:
    _call_curses(curses_mod, "set_escdelay", ESC_DELAY_MS)
    _call_curses(curses_mod, "raw")
    _call_curses(curses_mod, "noecho")
    _call_screen_keypad(stdscr, True)
    _call_curses(curses_mod, "curs_set", 0)


def _leave_terminal(stdscr: Any, curses_mod: Any) -> None:
    _call_curses(curses_mod, "noraw")
    _call_curses(curses_mod, "echo")
    _call_screen_keypad(stdscr, False)
    _call_curses(curses_mod, "curs_set", 1)


def _put(
    screen: Any,
    y: int,
    x: int,
    text: str,
    attr: int,
    width: int,
    height: int,
) -> None:
    text = sanitize_display(text)
    if not text or y < 0 or y >= height or x < 0 or x >= width:
        return
    limit = width - x
    if len(text) > limit:
        text = text[:limit]
    if y == height - 1:
        head_len = width - 1 - x
        if head_len > 0:
            head = text[:head_len]
            if head:
                screen.addstr(y, x, head, attr)
        if len(text) > max(head_len, 0):
            last = text[head_len : head_len + 1]
            if last:
                try:
                    screen.addstr(y, width - 1, last, attr)
                except Exception:
                    pass
    else:
        screen.addstr(y, x, text, attr)


def _home_shorten(path_text: str) -> str:
    home = str(Path.home())
    if path_text == home:
        return "~"
    prefix = home + os.sep
    if path_text.startswith(prefix):
        return "~" + path_text[len(home) :]
    return path_text


def _fit_display_path(path_text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    text = sanitize_display(_home_shorten(path_text))
    if len(text) <= budget:
        return text
    prefix = ".../"
    parts = text.split("/")
    for index in range(1, len(parts)):
        candidate = prefix + "/".join(parts[index:])
        if len(candidate) <= budget:
            return candidate
    if budget <= 3:
        return "..."[:budget]
    return "..." + text[-(budget - 3) :]


def _wrap_text(text: str, width: int, hang: int = 0) -> list[str]:
    if width <= 0:
        return []
    if not text:
        return []
    return textwrap.wrap(
        text,
        width=width,
        subsequent_indent=" " * hang,
        break_long_words=True,
        break_on_hyphens=False,
        replace_whitespace=False,
    )


def _mark_cut(line: str) -> str:
    if len(line) >= 2:
        return line[:-2] + ".."
    return line + "."


def _fit_value(text: str, width: int) -> str:
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width <= 2:
        return text[:width]
    return text[: width - 2] + ".."


def _fit_label(label: str, width: int) -> str:
    return _fit_value(label, width)


def _desc_height(height: int) -> int:
    if height >= 22:
        return 4
    if height >= 17:
        return 3
    if height >= 13:
        return 2
    return 1


def _columns(width: int) -> _Columns:
    if width >= WIDE_COLS:
        label_width = WIDE_LABEL_WIDTH
        value_column = WIDE_VALUE_COLUMN
        value_width = width - WIDE_VALUE_WIDTH_OFFSET
    else:
        label_width = NARROW_LABEL_WIDTH
        value_column = NARROW_VALUE_COLUMN
        value_width = width - NARROW_VALUE_WIDTH_OFFSET
    return _Columns(label_width, value_column, value_width)


def _adjust_edit_scroll(
    buffer_len: int, caret: int, scroll: int, width: int
) -> int:
    if width <= 0:
        return 0
    scroll = max(0, scroll)
    if caret < scroll:
        scroll = caret
    while True:
        left_clip = scroll > 0
        right_clip = scroll + width < buffer_len
        min_pos = scroll + (1 if left_clip else 0)
        max_pos = scroll + width - 1 - (1 if right_clip else 0)
        if caret < min_pos:
            scroll = max(0, caret - 1)
            continue
        if caret > max_pos:
            scroll += 1
            continue
        return scroll


def _value_in_bounds(spec: FieldSpec, value: object, config: Config) -> bool:
    if spec.kind is FieldKind.PICKER:
        if _is_model_spec(spec) and config.transcribe.engine == "apple":
            return True
        return value in field_choices(spec, config)
    if spec.kind is FieldKind.TRI_STATE:
        return value is None or isinstance(value, bool)
    if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
        return isinstance(value, bool)
    if spec.kind is FieldKind.INT:
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and _value_in_range(value, spec)
        )
    if spec.kind is FieldKind.FLOAT:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and _value_in_range(value, spec)
        )
    if spec.kind is FieldKind.OPT_INT:
        if value is None:
            return True
        return (
            isinstance(value, int)
            and not isinstance(value, bool)
            and _value_in_range(value, spec)
        )
    return True


# --- view ------------------------------------------------------------------


class _View:
    def __init__(self, stdscr: Any, editor: ConfigEditor, curses_mod: Any) -> None:
        self.stdscr = stdscr
        self.editor = editor
        self.curses_mod = curses_mod
        self.roles = init_colors(curses_mod)
        self.mode = _Mode.NORMAL
        self.error: str | None = None
        self.local_error: str | None = None
        self.status: _Status | None = None
        self.field_scroll: dict[str, int] = {}
        self.cursor_visible = False
        self._changed = False
        self._cursor_screen: tuple[int, int] | None = None
        # editor state
        self.edit_path: str | None = None
        self.edit_buf = ""
        self.edit_caret = 0
        self.edit_scroll = 0
        self.edit_dirty = False
        # picker state
        self.picker_path: str | None = None
        self.picker_options: tuple[str, ...] = ()
        self.picker_notes: dict[str, str] = {}
        self.picker_has_notes = False
        self.picker_cursor = 0
        self.picker_scroll = 0

    # status helpers

    def _clear_status(self) -> None:
        self.status = None

    def _set_info(self, text: str) -> None:
        self.status = _Status(_StatusKind.INFO, text)

    def _set_danger(self, text: str) -> None:
        self.status = _Status(_StatusKind.DANGER, text)

    def _set_saved(self, path_text: str) -> None:
        self.status = _Status(_StatusKind.SAVED, path_text)

    def _revalidate(self) -> None:
        self.error = self.editor.validate_current()

    # run loop

    def run(self) -> int:
        initial = self.editor.initialize_view()
        if initial:
            self.error = initial
            self._set_danger(INVALID_CONFIG_STATUS)
        self._draw()
        while True:
            raw = self.stdscr.get_wch()
            key, char = normalize_key(raw)
            if key is Key.CTRL_C:
                return 130
            if key is Key.RESIZE:
                self._draw()
                continue
            height, width = self.stdscr.getmaxyx()
            if width < MIN_COLS or height < MIN_ROWS:
                if key is Key.ESC:
                    return 0
                if key is Key.CHAR and char == "q":
                    return 0
                continue
            self._changed = False
            code = self._handle_key(key, char)
            if code is not None:
                return code
            if self._changed:
                self._draw()

    def _handle_key(self, key: Key, char: str) -> int | None:
        if self.mode is _Mode.NORMAL:
            return self._handle_normal(key, char)
        if self.mode is _Mode.PICKER:
            return self._handle_picker(key, char)
        if self.mode is _Mode.EDIT:
            return self._handle_edit(key, char)
        return self._handle_dialog(key, char)

    # normal-mode keys

    def _handle_normal(self, key: Key, char: str) -> int | None:
        if key is Key.UP or (key is Key.CHAR and char == "k"):
            self._move_focus(-1)
            return None
        if key is Key.DOWN or (key is Key.CHAR and char == "j"):
            self._move_focus(1)
            return None
        if key is Key.LEFT or (key is Key.CHAR and char == "h"):
            self._change_value(-1)
            return None
        if key is Key.RIGHT or (key is Key.CHAR and char == "l"):
            self._change_value(1)
            return None
        if key is Key.ENTER:
            self._activate()
            return None
        if key is Key.CHAR and char == " ":
            self._space_toggle()
            return None
        if key is Key.TAB:
            self._switch_section(1)
            return None
        if key is Key.BTAB:
            self._switch_section(-1)
            return None
        if key is Key.CHAR and char in "123456":
            self._jump_section(int(char) - 1)
            return None
        if key is Key.CHAR and char == "s":
            self._save()
            return None
        if (key is Key.CHAR and char == "q") or key is Key.ESC:
            return self._request_quit()
        return None

    def _request_quit(self) -> int | None:
        if self.editor.dirty:
            self.mode = _Mode.DIALOG
            self._clear_status()
            self._changed = True
            return None
        return 0

    def _move_focus(self, delta: int) -> None:
        previous = self.editor.active_path
        self.editor.move_focus(delta)
        if self.editor.active_path != previous:
            self._clear_status()
            self._changed = True

    def _switch_section(self, delta: int) -> None:
        index = SECTION_ORDER.index(self.editor.active_section)
        section = SECTION_ORDER[(index + delta) % len(SECTION_ORDER)]
        self.editor.focus_section(section)
        self._clear_status()
        self._changed = True

    def _jump_section(self, index: int) -> None:
        if index < 0 or index >= len(SECTION_ORDER):
            return
        self.editor.focus_section(SECTION_ORDER[index])
        self._clear_status()
        self._changed = True

    def _change_value(self, delta: int) -> None:
        spec = self.editor.spec(self.editor.active_path)
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            target = delta > 0
            if self.editor.draft_value(spec.path) == target:
                return
            self._commit_value(spec.path, target)
            return
        if spec.kind in (FieldKind.PICKER, FieldKind.TRI_STATE):
            if (
                _is_model_spec(spec)
                and self.editor.config.transcribe.engine == "apple"
            ):
                self._set_info(APPLE_MODEL_STATUS)
                self._changed = True
                return
            choices = field_choices(spec, self.editor.config)
            if not choices:
                return
            try:
                target_value = self.editor.next_value(spec.path, delta)
            except ValueError:
                return
            if self.editor.draft_value(spec.path) == target_value:
                return
            self._commit_value(spec.path, target_value)

    def _activate(self) -> None:
        spec = self.editor.spec(self.editor.active_path)
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            target = not bool(self.editor.draft_value(spec.path))
            self._commit_value(spec.path, target)
            return
        if spec.kind is FieldKind.PICKER:
            if (
                _is_model_spec(spec)
                and self.editor.config.transcribe.engine == "apple"
            ):
                self._set_info(APPLE_MODEL_STATUS)
                self._changed = True
                return
            choices = field_choices(spec, self.editor.config)
            if not choices:
                return
            self._open_picker(spec, choices)
            return
        if spec.kind is FieldKind.TRI_STATE:
            choices = field_choices(spec, self.editor.config)
            if not choices:
                return
            self._open_picker(spec, choices)
            return
        if spec.kind in (
            FieldKind.INT,
            FieldKind.FLOAT,
            FieldKind.OPT_INT,
            FieldKind.TEXT,
        ):
            self._start_edit(spec)

    def _space_toggle(self) -> None:
        spec = self.editor.spec(self.editor.active_path)
        if spec.kind not in (FieldKind.BOOL, FieldKind.SECONDARY):
            return
        target = not bool(self.editor.draft_value(spec.path))
        self._commit_value(spec.path, target)

    def _commit_value(self, path: str, value: object) -> bool:
        before = self.editor.config if path == _ENGINE_PATH else None
        try:
            self.editor.set_value(path, value)
        except ValueError:
            return False
        if path == _ENGINE_PATH and before is not None:
            self._set_info(
                describe_engine_change(before, self.editor.config)
            )
        else:
            self._clear_status()
        self._revalidate()
        self._changed = True
        return True

    def _save(self) -> None:
        outcome = self.editor.save()
        if outcome.kind is SaveKind.INVALID:
            self.error = outcome.message
            if outcome.field_path is not None:
                self.editor.focus(outcome.field_path)
            self._set_danger(REFUSED_STATUS)
        elif outcome.kind is SaveKind.CLEAN:
            self._set_info(outcome.message)
        elif outcome.kind is SaveKind.FAILED:
            self._set_danger(SAVE_FAILED_PREFIX + outcome.message)
        elif outcome.kind is SaveKind.SAVED:
            self.error = None
            written = outcome.written if outcome.written is not None else self.editor.path
            self._set_saved(str(written))
        self._changed = True

    # picker mode

    def _open_picker(self, spec: FieldSpec, choices: tuple[str, ...]) -> None:
        notes_pairs = field_notes(spec, self.editor.config)
        self.picker_notes = dict(notes_pairs)
        self.picker_has_notes = bool(notes_pairs)
        self.picker_options = tuple(choices)
        self.picker_path = spec.path
        current = format_value(
            spec, self.editor.draft_value(spec.path), self.editor.config
        )
        try:
            self.picker_cursor = choices.index(current)
        except ValueError:
            self.picker_cursor = 0
        self.picker_scroll = 0
        self.mode = _Mode.PICKER
        self._clear_status()
        self._changed = True

    def _close_picker(self) -> None:
        self.mode = _Mode.NORMAL
        self.picker_path = None
        self.picker_options = ()
        self.picker_notes = {}
        self.picker_has_notes = False
        self.picker_cursor = 0
        self.picker_scroll = 0
        self._changed = True

    def _picker_visible_rows(self) -> int:
        height, _ = self.stdscr.getmaxyx()
        return max(1, min(len(self.picker_options), height - PICKER_TOP_OFFSET))

    def _handle_picker(self, key: Key, char: str) -> int | None:
        if key is Key.UP or (key is Key.CHAR and char == "k"):
            self._move_picker_cursor(self.picker_cursor - 1)
            return None
        if key is Key.DOWN or (key is Key.CHAR and char == "j"):
            self._move_picker_cursor(self.picker_cursor + 1)
            return None
        if key is Key.PGUP:
            self._move_picker_cursor(
                self.picker_cursor - self._picker_visible_rows()
            )
            return None
        if key is Key.PGDN:
            self._move_picker_cursor(
                self.picker_cursor + self._picker_visible_rows()
            )
            return None
        if key is Key.HOME:
            self._move_picker_cursor(0)
            return None
        if key is Key.END:
            self._move_picker_cursor(len(self.picker_options) - 1)
            return None
        if key is Key.ESC:
            self._close_picker()
            return None
        if key is Key.ENTER:
            if self.picker_path is None or not self.picker_options:
                return None
            path = self.picker_path
            spec = self.editor.spec(path)
            option = self.picker_options[self.picker_cursor]
            value = _option_to_value(spec, option)
            same = self.editor.draft_value(path) == value
            self._close_picker()
            if not same:
                self._commit_value(path, value)
            return None
        return None

    def _move_picker_cursor(self, target: int) -> None:
        if not self.picker_options:
            return
        target = max(0, min(target, len(self.picker_options) - 1))
        if target != self.picker_cursor:
            self.picker_cursor = target
            self._changed = True

    # edit mode

    def _start_edit(self, spec: FieldSpec) -> None:
        value = self.editor.draft_value(spec.path)
        if spec.kind is FieldKind.TEXT:
            buffer = sanitize_display(value if isinstance(value, str) else str(value))
        elif spec.kind is FieldKind.OPT_INT:
            buffer = "" if value is None else str(value)
        else:
            buffer = format_value(spec, value, self.editor.config)
        self.edit_path = spec.path
        self.edit_buf = buffer
        self.edit_caret = len(buffer)
        self.edit_scroll = 0
        self.edit_dirty = False
        self.local_error = None
        self.mode = _Mode.EDIT
        self._clear_status()
        self._changed = True

    def _close_edit(self) -> None:
        self.mode = _Mode.NORMAL
        self.edit_path = None
        self.edit_buf = ""
        self.edit_caret = 0
        self.edit_scroll = 0
        self.edit_dirty = False
        self.local_error = None
        self._changed = True

    def _handle_edit(self, key: Key, char: str) -> int | None:
        if self.edit_path is None:
            return None
        spec = self.editor.spec(self.edit_path)
        if key is Key.ESC:
            self._close_edit()
            return None
        if key is Key.ENTER:
            self._accept_edit(spec)
            return None
        if key is Key.LEFT:
            self._set_edit_caret(self.edit_caret - 1)
            return None
        if key is Key.RIGHT:
            self._set_edit_caret(self.edit_caret + 1)
            return None
        if key is Key.HOME:
            self._set_edit_caret(0)
            return None
        if key is Key.END:
            self._set_edit_caret(len(self.edit_buf))
            return None
        if key is Key.BACKSPACE:
            if self.edit_caret > 0:
                caret = self.edit_caret
                self.edit_buf = self.edit_buf[: caret - 1] + self.edit_buf[caret:]
                self.edit_caret = caret - 1
                self.edit_dirty = True
                self.local_error = None
                self._changed = True
            return None
        if key is Key.DELETE:
            if self.edit_caret < len(self.edit_buf):
                caret = self.edit_caret
                self.edit_buf = self.edit_buf[:caret] + self.edit_buf[caret + 1 :]
                self.edit_dirty = True
                self.local_error = None
                self._changed = True
            return None
        if key is Key.CTRL_U:
            changed = bool(self.edit_buf) or self.local_error is not None
            self.edit_buf = ""
            self.edit_caret = 0
            self.edit_scroll = 0
            if changed:
                self.edit_dirty = True
                self.local_error = None
                self._changed = True
            return None
        if key is Key.CHAR:
            if not _edit_char_allowed(spec, char):
                return None
            if (
                spec.kind is FieldKind.FLOAT
                and len(self.edit_buf) >= FLOAT_EDITOR_MAX_LEN
            ):
                return None
            caret = self.edit_caret
            self.edit_buf = self.edit_buf[:caret] + char + self.edit_buf[caret:]
            self.edit_caret = caret + 1
            self.edit_dirty = True
            self.local_error = None
            self._changed = True
        return None

    def _set_edit_caret(self, target: int) -> None:
        target = max(0, min(len(self.edit_buf), target))
        if target != self.edit_caret:
            self.edit_caret = target
            self._changed = True

    def _accept_edit(self, spec: FieldSpec) -> None:
        if spec.kind is FieldKind.TEXT and not self.edit_dirty:
            self._close_edit()
            return
        try:
            parsed = parse_input(spec, self.edit_buf)
        except ValueError as exc:
            self.local_error = str(exc)
            self._changed = True
            return
        path = self.edit_path
        try:
            self.editor.set_value(path, parsed)
        except ValueError as exc:
            self.local_error = str(exc)
            self._changed = True
            return
        self._close_edit()
        self._revalidate()

    # dialog mode

    def _handle_dialog(self, key: Key, char: str) -> int | None:
        if key is Key.CHAR and char in ("y", "Y"):
            return 0
        if (
            key in (Key.ESC, Key.ENTER)
            or (key is Key.CHAR and char in ("n", "N"))
        ):
            self.mode = _Mode.NORMAL
            self._changed = True
        return None

    # drawing

    def _draw(self) -> None:
        height, width = self.stdscr.getmaxyx()
        self.stdscr.erase()
        self._cursor_screen = None
        if width < MIN_COLS or height < MIN_ROWS:
            self._draw_too_small(width, height)
            self._update_cursor(False, None, None)
            self.stdscr.refresh()
            return
        desc_height = _desc_height(height)
        field_rows = height - 5 - desc_height
        rule_row = 2 + field_rows
        self._draw_header(width, height)
        self._draw_tabs(width, height)
        self._draw_field_list(width, height, field_rows)
        self._draw_rule(width, height, rule_row)
        self._draw_desc(width, height, rule_row, desc_height)
        if self.mode is _Mode.PICKER:
            self._draw_picker(width, height)
        elif self.mode is _Mode.DIALOG:
            self._draw_dialog(width, height)
        self._draw_status(width, height)
        self._draw_footer(width, height)
        if self.mode is _Mode.EDIT and self._cursor_screen is not None:
            row, col = self._cursor_screen
            self._update_cursor(True, row, col)
        else:
            self._update_cursor(False, None, None)
        self.stdscr.refresh()

    def _update_cursor(
        self, visible: bool, row: int | None, col: int | None
    ) -> None:
        if visible != self.cursor_visible:
            _call_curses(self.curses_mod, "curs_set", 1 if visible else 0)
            self.cursor_visible = visible
        if visible and row is not None and col is not None:
            try:
                self.stdscr.move(row, col)
            except Exception:
                pass

    def _draw_too_small(self, width: int, height: int) -> None:
        line1 = sanitize_display(
            TOO_SMALL_LINE1.format(
                cols=MIN_COLS, rows=MIN_ROWS, w=width, h=height
            )
        )
        _put(
            self.stdscr,
            0,
            0,
            line1,
            self.roles["strong"],
            width,
            height,
        )
        if height >= 2:
            _put(
                self.stdscr,
                1,
                0,
                sanitize_display(TOO_SMALL_LINE2),
                self.roles["base"],
                width,
                height,
            )

    def _draw_header(self, width: int, height: int) -> None:
        if self.editor.dirty:
            _put(
                self.stdscr,
                0,
                1,
                "*",
                self.roles["strong"],
                width,
                height,
            )
        _put(
            self.stdscr,
            0,
            3,
            HEADER_TITLE,
            self.roles["strong"],
            width,
            height,
        )
        budget = width - HEADER_PATH_RESERVED
        path_text = _fit_display_path(str(self.editor.path), budget)
        start = width - 1 - len(path_text)
        if start >= 0:
            _put(
                self.stdscr,
                0,
                start,
                path_text,
                self.roles["base"],
                width,
                height,
            )

    def _draw_tabs(self, width: int, height: int) -> None:
        labels = (
            _TAB_LABELS_FULL if width >= TABS_FULL_COLS else _TAB_LABELS_COMPACT
        )
        active = self.editor.active_section
        x = 1
        for index, section in enumerate(SECTION_ORDER):
            label = labels[index]
            attr = (
                self.roles["selected"]
                if section == active
                else self.roles["base"]
            )
            _put(self.stdscr, 1, x, label, attr, width, height)
            x += len(label) + 2

    def _draw_field_list(
        self, width: int, height: int, field_rows: int
    ) -> None:
        columns = _columns(width)
        rows = list(_SECTION_ROWS[self.editor.active_section])
        if not rows:
            return
        focus_path = self.editor.active_path
        try:
            focus_index = next(
                index
                for index, spec in enumerate(rows)
                if spec.path == focus_path
            )
        except StopIteration:
            focus_index = 0
        scroll = self.field_scroll.get(self.editor.active_section, 0)
        if len(rows) <= field_rows:
            scroll = 0
        else:
            if focus_index < scroll:
                scroll = focus_index
            elif focus_index >= scroll + field_rows:
                scroll = focus_index - field_rows + 1
            scroll = max(0, min(scroll, len(rows) - field_rows))
        self.field_scroll[self.editor.active_section] = scroll
        error_path = (
            map_validation_error(self.error) if self.error is not None else None
        )
        visible = rows[scroll : scroll + field_rows]
        for offset, spec in enumerate(visible):
            y = 2 + offset
            self._draw_field_row(
                spec,
                y,
                spec.path == focus_path,
                self.editor.is_enabled(spec.path),
                error_path,
                columns,
                width,
                height,
            )
        if scroll > 0:
            _put(
                self.stdscr,
                2,
                width - 1,
                "^",
                self.roles["strong"],
                width,
                height,
            )
        if scroll + field_rows < len(rows):
            last_y = 2 + field_rows - 1
            _put(
                self.stdscr,
                last_y,
                width - 1,
                "v",
                self.roles["strong"],
                width,
                height,
            )

    def _draw_field_row(
        self,
        spec: FieldSpec,
        y: int,
        focused: bool,
        enabled: bool,
        error_path: str | None,
        columns: _Columns,
        width: int,
        height: int,
    ) -> None:
        label = spec.label
        label_fitted = _fit_label(label, columns.label_width)
        value = self.editor.draft_value(spec.path)
        safe = sanitize_display(
            format_value(spec, value, self.editor.config)
        )
        invalid = (
            enabled
            and (
                not _value_in_bounds(spec, value, self.editor.config)
                or error_path == spec.path
            )
        )
        if self.mode is _Mode.EDIT and spec.path == self.edit_path:
            self._draw_editing_row(spec, y, columns, width, height)
            return
        if focused:
            padded_label = label_fitted.ljust(columns.label_width)
            if invalid:
                value_text = _fit_value(safe, columns.value_width - 2)
                content = (
                    "> "
                    + padded_label
                    + "  ! "
                    + value_text
                )
            else:
                value_text = _fit_value(safe, columns.value_width)
                content = "> " + padded_label + "  " + value_text
            bar = content[:width].ljust(width)
            _put(
                self.stdscr,
                y,
                0,
                bar,
                self.roles["selected"],
                width,
                height,
            )
            return
        if enabled:
            _put(
                self.stdscr,
                y,
                2,
                label_fitted,
                self.roles["base"],
                width,
                height,
            )
            if invalid:
                value_text = _fit_value(safe, columns.value_width - 2)
                _put(
                    self.stdscr,
                    y,
                    columns.value_column,
                    "! ",
                    self.roles["danger"],
                    width,
                    height,
                )
                _put(
                    self.stdscr,
                    y,
                    columns.value_column + 2,
                    value_text,
                    self.roles["base"],
                    width,
                    height,
                )
            else:
                value_text = _fit_value(safe, columns.value_width)
                _put(
                    self.stdscr,
                    y,
                    columns.value_column,
                    value_text,
                    self.roles["base"],
                    width,
                    height,
                )
            return
        _put(
            self.stdscr,
            y,
            0,
            "-",
            self.roles["base"],
            width,
            height,
        )
        _put(
            self.stdscr,
            y,
            2,
            label_fitted,
            self.roles["base"],
            width,
            height,
        )
        value_text = _fit_value(safe, columns.value_width)
        _put(
            self.stdscr,
            y,
            columns.value_column,
            value_text,
            self.roles["base"],
            width,
            height,
        )

    def _draw_editing_row(
        self,
        spec: FieldSpec,
        y: int,
        columns: _Columns,
        width: int,
        height: int,
    ) -> None:
        _put(
            self.stdscr,
            y,
            0,
            ">",
            self.roles["strong"],
            width,
            height,
        )
        _put(
            self.stdscr,
            y,
            2,
            _fit_label(spec.label, columns.label_width),
            self.roles["strong"],
            width,
            height,
        )
        buffer = self.edit_buf
        scroll = _adjust_edit_scroll(
            len(buffer), self.edit_caret, self.edit_scroll, columns.value_width
        )
        self.edit_scroll = scroll
        for offset in range(columns.value_width):
            abs_index = scroll + offset
            if offset == 0 and scroll > 0:
                char = "<"
                attr = self.roles["base"]
            elif (
                offset == columns.value_width - 1
                and scroll + columns.value_width < len(buffer)
            ):
                char = ">"
                attr = self.roles["base"]
            elif abs_index == self.edit_caret:
                char = buffer[self.edit_caret] if self.edit_caret < len(buffer) else " "
                attr = self.roles["reverse"]
            else:
                char = buffer[abs_index] if abs_index < len(buffer) else " "
                attr = self.roles["edit"]
            _put(
                self.stdscr,
                y,
                columns.value_column + offset,
                char,
                attr,
                width,
                height,
            )
        self._cursor_screen = (
            y,
            columns.value_column + (self.edit_caret - scroll),
        )

    def _draw_rule(self, width: int, height: int, rule_row: int) -> None:
        _put(
            self.stdscr,
            rule_row,
            0,
            "-" * width,
            self.roles["base"],
            width,
            height,
        )

    def _draw_desc(
        self, width: int, height: int, rule_row: int, desc_height: int
    ) -> None:
        path = self.editor.active_path
        spec = self.editor.spec(path)
        if not self.editor.is_enabled(path):
            for candidate in _SECTION_ROWS[spec.section]:
                if self.editor.is_enabled(candidate.path):
                    spec = candidate
                    break
        description = sanitize_display(spec.help)
        facts = sanitize_display(self._facts_line(spec, self.editor.config))
        error_text = (
            self.local_error
            if self.mode is _Mode.EDIT and self.local_error is not None
            else self.error
        )
        text_width = max(1, width - 2)
        if error_text:
            error_lines = _wrap_text(
                sanitize_display("! " + error_text), text_width, hang=2
            )
            if desc_height == 1:
                error_rows = 1
            else:
                error_rows = min(len(error_lines), desc_height - 1)
            desc_budget = desc_height - error_rows
        else:
            error_lines = []
            error_rows = 0
            desc_budget = desc_height
        desc_lines = _wrap_text(description, text_width)
        desc_take = min(len(desc_lines), desc_budget)
        facts_budget = desc_budget - desc_take
        facts_lines = _wrap_text(facts, text_width)
        facts_take = min(len(facts_lines), facts_budget)
        row = rule_row + 1
        for index in range(desc_take):
            line = desc_lines[index]
            if index == desc_take - 1 and len(desc_lines) > desc_take:
                line = _mark_cut(line)
            _put(
                self.stdscr,
                row,
                0,
                line,
                self.roles["base"],
                width,
                height,
            )
            row += 1
        for index in range(facts_take):
            line = facts_lines[index]
            if index == facts_take - 1 and len(facts_lines) > facts_take:
                line = _mark_cut(line)
            _put(
                self.stdscr,
                row,
                0,
                line,
                self.roles["base"],
                width,
                height,
            )
            row += 1
        for index in range(error_rows):
            _put(
                self.stdscr,
                row,
                0,
                error_lines[index],
                self.roles["danger"],
                width,
                height,
            )
            row += 1

    def _facts_line(self, spec: FieldSpec, config: Config) -> str:
        default = field_default(spec)
        if spec.kind in (FieldKind.PICKER, FieldKind.TRI_STATE):
            if (
                _is_model_spec(spec)
                and config.transcribe.engine == "apple"
            ):
                return (
                    f"default: {default}  values: {IGNORED_APPLE}"
                )
            choices = field_choices(spec, config)
            default_text = format_value(spec, default, config)
            return (
                f"default: {default_text}  values: "
                + " | ".join(choices)
            )
        if spec.kind in (FieldKind.BOOL, FieldKind.SECONDARY):
            return "default: on" if bool(default) else "default: off"
        if spec.kind is FieldKind.OPT_INT:
            default_text = format_value(spec, default, config)
            min_text = _fmt_num(spec.min_value if spec.min_value is not None else 0.0)
            max_text = _fmt_num(spec.max_value if spec.max_value is not None else 0.0)
            return (
                f"default: {default_text}  range: {min_text}..{max_text} or empty"
            )
        if spec.kind in (FieldKind.INT, FieldKind.FLOAT):
            default_text = format_value(spec, default, config)
            min_text = _fmt_num(spec.min_value if spec.min_value is not None else 0.0)
            max_text = _fmt_num(spec.max_value if spec.max_value is not None else 0.0)
            return f"default: {default_text}  range: {min_text}..{max_text}"
        if spec.kind is FieldKind.TEXT:
            return TEXT_FACTS
        return ""

    def _draw_picker(self, width: int, height: int) -> None:
        if self.picker_path is None or not self.picker_options:
            return
        spec = self.editor.spec(self.picker_path)
        title = sanitize_display(spec.label)
        options = self.picker_options
        notes_map = self.picker_notes
        has_notes = self.picker_has_notes
        name_width = max(len(option) for option in options)
        if has_notes:
            longest_note = max(
                len(notes_map.get(option, "")) for option in options
            )
            inner = max(
                len(title), 2 + name_width + 2 + longest_note
            )
        else:
            inner = max(len(title), 2 + name_width)
        popup_width = inner + 4
        visible_rows = max(
            1, min(len(options), height - PICKER_TOP_OFFSET)
        )
        popup_height = visible_rows + 2
        left = (width - popup_width) // 2
        top = (height - popup_height) // 2
        if self.picker_cursor < self.picker_scroll:
            self.picker_scroll = self.picker_cursor
        elif self.picker_cursor >= self.picker_scroll + visible_rows:
            self.picker_scroll = self.picker_cursor - visible_rows + 1
        max_scroll = max(0, len(options) - visible_rows)
        self.picker_scroll = max(0, min(self.picker_scroll, max_scroll))
        self._draw_popup_frame(
            left,
            top,
            popup_width,
            popup_height,
            title,
            inner,
            width,
            height,
        )
        for offset in range(visible_rows):
            option_index = self.picker_scroll + offset
            if option_index >= len(options):
                break
            y = top + 1 + offset
            option = options[option_index]
            marker = "> " if option_index == self.picker_cursor else "  "
            content = marker + option.ljust(name_width)
            if has_notes:
                content += "  " + notes_map.get(option, "")
            inner_row = " " + content.ljust(inner) + " "
            attr = (
                self.roles["selected"]
                if option_index == self.picker_cursor
                else self.roles["base"]
            )
            _put(
                self.stdscr,
                y,
                left + 1,
                inner_row,
                attr,
                width,
                height,
            )
            if offset == 0 and self.picker_scroll > 0:
                _put(
                    self.stdscr,
                    y,
                    left + popup_width - 2,
                    "^",
                    attr,
                    width,
                    height,
                )
            if (
                offset == visible_rows - 1
                and self.picker_scroll + visible_rows < len(options)
            ):
                _put(
                    self.stdscr,
                    y,
                    left + popup_width - 2,
                    "v",
                    attr,
                    width,
                    height,
                )
        self._draw_popup_sides(
            left, top, popup_width, popup_height, width, height
        )

    def _draw_dialog(self, width: int, height: int) -> None:
        title = DIALOG_TITLE
        body = DIALOG_ROWS
        inner = max(len(title), max(len(row) for row in body))
        popup_width = inner + 4
        popup_height = len(body) + 2
        left = (width - popup_width) // 2
        top = (height - popup_height) // 2
        self._draw_popup_frame(
            left,
            top,
            popup_width,
            popup_height,
            title,
            inner,
            width,
            height,
        )
        for offset, content in enumerate(body):
            y = top + 1 + offset
            inner_row = " " + content.ljust(inner) + " "
            _put(
                self.stdscr,
                y,
                left + 1,
                inner_row,
                self.roles["base"],
                width,
                height,
            )
            key_char = ""
            if content == DIALOG_YES:
                key_char = "y"
            elif content == DIALOG_NO:
                key_char = "n"
            if key_char:
                col = content.index(key_char)
                _put(
                    self.stdscr,
                    y,
                    left + 2 + col,
                    key_char,
                    self.roles["strong"],
                    width,
                    height,
                )
        self._draw_popup_sides(
            left, top, popup_width, popup_height, width, height
        )

    def _draw_popup_frame(
        self,
        left: int,
        top: int,
        popup_width: int,
        popup_height: int,
        title: str,
        inner: int,
        width: int,
        height: int,
    ) -> None:
        base = self.roles["base"]
        for y in range(top, top + popup_height):
            if 0 <= y < height:
                _put(
                    self.stdscr,
                    y,
                    left,
                    " " * popup_width,
                    base,
                    width,
                    height,
                )
        dashes = max(0, inner - len(title))
        _put(self.stdscr, top, left, "+", base, width, height)
        _put(self.stdscr, top, left + 1, " ", base, width, height)
        _put(
            self.stdscr,
            top,
            left + 2,
            title,
            self.roles["strong"],
            width,
            height,
        )
        _put(
            self.stdscr,
            top,
            left + 2 + len(title),
            " ",
            base,
            width,
            height,
        )
        if dashes:
            _put(
                self.stdscr,
                top,
                left + 3 + len(title),
                "-" * dashes,
                base,
                width,
                height,
            )
        _put(
            self.stdscr,
            top,
            left + popup_width - 1,
            "+",
            base,
            width,
            height,
        )
        bottom = top + popup_height - 1
        _put(self.stdscr, bottom, left, "+", base, width, height)
        if popup_width > 2:
            _put(
                self.stdscr,
                bottom,
                left + 1,
                "-" * (popup_width - 2),
                base,
                width,
                height,
            )
        _put(
            self.stdscr,
            bottom,
            left + popup_width - 1,
            "+",
            base,
            width,
            height,
        )

    def _draw_popup_sides(
        self,
        left: int,
        top: int,
        popup_width: int,
        popup_height: int,
        width: int,
        height: int,
    ) -> None:
        base = self.roles["base"]
        for row in range(top + 1, top + popup_height - 1):
            _put(self.stdscr, row, left, "|", base, width, height)
            _put(
                self.stdscr,
                row,
                left + popup_width - 1,
                "|",
                base,
                width,
                height,
            )

    def _draw_status(self, width: int, height: int) -> None:
        y = height - 2
        if y < 0:
            return
        if self.mode is _Mode.EDIT and self.edit_path is not None:
            spec = self.editor.spec(self.edit_path)
            if spec.kind is FieldKind.TEXT:
                text = f"editing {spec.label} - {len(self.edit_buf)} chars"
            elif spec.kind is FieldKind.OPT_INT:
                min_text = _fmt_num(
                    spec.min_value if spec.min_value is not None else 0.0
                )
                max_text = _fmt_num(
                    spec.max_value if spec.max_value is not None else 0.0
                )
                text = (
                    f"editing {spec.label} - range {min_text}..{max_text}, "
                    f"empty = system default"
                )
            else:
                min_text = _fmt_num(
                    spec.min_value if spec.min_value is not None else 0.0
                )
                max_text = _fmt_num(
                    spec.max_value if spec.max_value is not None else 0.0
                )
                text = f"editing {spec.label} - range {min_text}..{max_text}"
            _put(
                self.stdscr,
                y,
                1,
                _fit_value(text, max(0, width - 2)),
                self.roles["base"],
                width,
                height,
            )
            return
        if self.status is None:
            if self.editor.dirty:
                _put(
                    self.stdscr,
                    y,
                    1,
                    _fit_value(DIRTY_STATUS, max(0, width - 2)),
                    self.roles["strong"],
                    width,
                    height,
                )
            return
        if self.status.kind is _StatusKind.INFO:
            _put(
                self.stdscr,
                y,
                1,
                _fit_value(
                    sanitize_display(self.status.text), max(0, width - 2)
                ),
                self.roles["base"],
                width,
                height,
            )
            return
        if self.status.kind is _StatusKind.DANGER:
            _put(
                self.stdscr,
                y,
                1,
                "! ",
                self.roles["danger"],
                width,
                height,
            )
            _put(
                self.stdscr,
                y,
                3,
                _fit_value(
                    sanitize_display(self.status.text), max(0, width - 4)
                ),
                self.roles["danger"],
                width,
                height,
            )
            return
        if self.status.kind is _StatusKind.SAVED:
            _put(
                self.stdscr,
                y,
                1,
                "+",
                self.roles["ok"],
                width,
                height,
            )
            _put(
                self.stdscr,
                y,
                3,
                SAVED_WORD,
                self.roles["ok"],
                width,
                height,
            )
            if width >= SAVED_REMINDER_COLS:
                budget = width - SAVED_REMINDER_OFFSET
            else:
                budget = width - SAVED_PATH_OFFSET
            path_text = _fit_display_path(self.status.text, budget)
            _put(
                self.stdscr,
                y,
                9,
                path_text,
                self.roles["base"],
                width,
                height,
            )
            if width >= SAVED_REMINDER_COLS:
                start = width - 1 - len(SAVED_REMINDER)
                _put(
                    self.stdscr,
                    y,
                    start,
                    SAVED_REMINDER,
                    self.roles["base"],
                    width,
                    height,
                )

    def _draw_footer(self, width: int, height: int) -> None:
        if self.mode is _Mode.PICKER:
            segments = FOOTER_PICKER
        elif self.mode is _Mode.EDIT:
            segments = FOOTER_EDIT
        elif self.mode is _Mode.DIALOG:
            segments = FOOTER_DIALOG
        else:
            segments = (
                FOOTER_NORMAL_FULL
                if width >= FOOTER_FULL_COLS
                else FOOTER_NORMAL_COMPACT
            )
        y = height - 1
        if y < 0:
            return
        x = 0
        for text, role in segments:
            if x >= width:
                break
            _put(
                self.stdscr,
                y,
                x,
                text,
                self.roles[role],
                width,
                height,
            )
            x += len(text)


def _edit_char_allowed(spec: FieldSpec, char: str) -> bool:
    if spec.kind is FieldKind.TEXT:
        return True
    if spec.kind in (FieldKind.INT, FieldKind.OPT_INT):
        return char.isascii() and char.isdigit()
    if spec.kind is FieldKind.FLOAT:
        return char.isascii() and (char.isdigit() or char == ".")
    return False


def _option_to_value(spec: FieldSpec, option: str) -> object:
    if spec.kind is FieldKind.TRI_STATE:
        if option == "auto":
            return None
        if option == "true":
            return True
        return False
    return option


def _run_view(stdscr: Any, editor: ConfigEditor) -> int:
    """Curses event loop; `stdscr` is the window supplied by curses.wrapper."""
    import curses as curses_mod

    _enter_terminal(stdscr, curses_mod)
    try:
        return _View(stdscr, editor, curses_mod).run()
    finally:
        _leave_terminal(stdscr, curses_mod)


def run_tui(
    target: Path | None, seed_example: Callable[[Path], None]
) -> int:
    """Own startup guards, seeding, load, the curses session and exit code."""
    try:
        import curses
    except ImportError:
        print(ERROR_CURSES_MISSING, file=sys.stderr)
        return 1
    try:
        import tomlkit  # noqa: F401
    except ImportError:
        print(ERROR_TOMLKIT_MISSING, file=sys.stderr)
        return 1
    term = os.environ.get("TERM")
    if not term or term == "dumb":
        print(ERROR_TERM, file=sys.stderr)
        return 1
    path = (
        Path(target).expanduser()
        if target is not None
        else default_config_path().expanduser()
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            seed_example(path)
    except OSError as exc:
        print(f"config error: cannot create {path}: {exc}", file=sys.stderr)
        print(USAGE_HINT, file=sys.stderr)
        return 1
    try:
        editor = ConfigEditor.load(path)
    except ConfigFileError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        print(USAGE_HINT, file=sys.stderr)
        return 1
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass
    try:
        return curses.wrapper(_run_view, editor)
    except curses.error as exc:
        print(
            ERROR_TERMINAL_INIT.format(detail=exc),
            file=sys.stderr,
        )
        try:
            curses.endwin()
        except Exception:
            pass
        return 1
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
