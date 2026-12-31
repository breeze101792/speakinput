"""Configuration loading.

The program ships with `config.example.toml` in the project root as
documentation. The user copies that to their user config dir on first
run (or `start.sh` does it for them) and edits as needed. If the file
is missing, the program uses hard-coded defaults — every value in
`config.example.toml` is the same as the dataclass default.

A `Config` holds two profiles (primary and optional secondary). Each
profile binds one hotkey to one STT setup (model + language + prompt).
A typical setup is alt_r for English and cmd_r for Chinese, but both
keys and both languages are user-configurable. The secondary profile
is optional; when omitted only the primary key is wired.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from platformdirs import user_config_dir

from speakinput.languages import VALID_LANGUAGES
from speakinput.models import (
    APP_NAME,
    ENGINES,
    ModelNotFoundError,
    get_spec,
    models_for,
)
VALID_HOTKEYS = ("alt_r", "ctrl_r", "cmd_r", "shift_r", "caps_lock", "f12")
VALID_ZH_CONVERSION = ("off", "simplified", "traditional")
_PROFILE_FIELDS = (
    "key",
    "model",
    "language",
    "beam_size",
    "zh_conversion",
    "initial_prompt",
)
_SECTION_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("profile.primary", ("profile", "primary"), _PROFILE_FIELDS),
    ("profile.secondary", ("profile", "secondary"), _PROFILE_FIELDS),
    (
        "audio",
        ("audio",),
        (
            "device",
            "sample_rate",
            "silence_threshold",
            "vad_noise_margin",
            "vad_min_speech_ms",
            "dead_mic_consecutive",
            "auto_stop_seconds",
            "prev_clip_window_seconds",
            "pause_media",
        ),
    ),
    ("inject", ("inject",), ("restore_clipboard_ms", "trailing_space", "backend")),
    (
        "transcribe",
        ("transcribe",),
        ("engine", "use_gpu", "gpu_device", "n_threads"),
    ),
    (
        "recovery",
        ("recovery",),
        (
            "transcribe_retries",
            "transcribe_backoff_s",
            "mic_failover_scan",
            "mic_open_retries",
            "injector_fallback",
            "listener_restart_min_interval_s",
            "transcribe_timeout_s",
            "inject_timeout_s",
            "busy_lock_timeout_s",
        ),
    ),
)
_FLOAT_FIELDS = frozenset(
    {
        "silence_threshold",
        "vad_noise_margin",
        "vad_min_speech_ms",
        "auto_stop_seconds",
        "prev_clip_window_seconds",
        "transcribe_backoff_s",
        "listener_restart_min_interval_s",
        "transcribe_timeout_s",
        "inject_timeout_s",
        "busy_lock_timeout_s",
    }
)


# --- embedded-software-engineer lexical bias -------------------------------
# Whisper's initial_prompt is tokenized once and used to bias the decoder at
# the start of every transcription. The default below biases toward common
# embedded firmware vocabulary: C/C++, RTOS terms, MCU peripherals, debug
# tools, and common acronyms. No product names (STM32, ESP32) and no `_t`
# type suffixes — those would pollute the BPE tokenizer with tokens the user
# is unlikely to actually say. Override per-profile or set to "" to disable.
_EMBEDDED_PROMPT = (
    # Languages + RTOSes
    "C, C++, Rust, assembly, embedded, firmware, kernel, driver, "
    "RTOS, FreeRTOS, Zephyr, syscall, callback, "
    # MCU / SoC (no product names)
    "microcontroller, ARM Cortex, RISC-V, register, peripheral, "
    "clock, PLL, prescaler, watchdog, "
    # Memory
    "ROM, RAM, flash, EEPROM, heap, stack, allocator, "
    # Interrupts / concurrency
    "interrupt, ISR, IRQ, exception, fault, hardfault, "
    "scheduler, mutex, semaphore, spinlock, atomic, preemptive, "
    # Communication peripherals (no product names)
    "GPIO, UART, SPI, I2C, I2S, CAN, USB, Ethernet, "
    "ADC, DAC, PWM, timer, DMA, FIFO, "
    # Protocols / data concepts
    "ack, nack, CRC, checksum, parity, packet, frame, payload, "
    "endian, alignment, bitfield, "
    # Storage
    "block, sector, page, erase, program, mount, "
    # Build / toolchain
    "gcc, clang, cmake, ninja, linker, cross-compile, "
    "elf, hex, optimization, "
    # Debug / analysis
    "GDB, OpenOCD, JTAG, SWD, trace, profiler, "
    "core dump, stack trace, backtrace, "
    # Language idioms
    "volatile, const, static, inline, extern, weak, packed, "
    "typedef, struct, union, enum, macro, pragma, "
    "void, NULL, nullptr, true, false, "
    "printf, sprintf, malloc, free, memcpy, memset, strlen"
)


def _default_primary_key() -> str:
    """Pick a hotkey that fits the platform's keyboard conventions.

    On macOS, Right Option (`alt_r`) is the canonical push-to-talk key —
    most users have it free, it sits under the right thumb, and it
    doesn't conflict with the common Cmd-based shortcuts.

    On Linux/Windows, Alt is heavily used for menu mnemonics in many
    desktop apps, so we default to Right Ctrl (`ctrl_r`) instead. PC
    keyboards also tend to have a larger Right Ctrl than Mac keyboards
    have Right Option, making it easier to find by feel.

    Override in config.toml with [profile.primary] key = "...".
    """
    if sys.platform == "darwin":
        return "alt_r"
    return "ctrl_r"


def _default_secondary_key() -> str:
    """Default key for the second language profile.

    The user asked for Right Cmd (`cmd_r`) on macOS. On Linux/Windows
    there is no Right Cmd key on most keyboards, so we still default to
    `cmd_r` — `pynput` maps it to the Super key on those platforms, which
    is a reasonable "second modifier under the thumb" position. Override
    in config.toml with [profile.secondary] key = "...".
    """
    return "cmd_r"


@dataclass(frozen=True)
class Profile:
    """One hotkey + one STT setup.

    A profile pairs a key with everything needed to transcribe speech
    captured while that key is held: the model, the language hint, beam
    size, and an initial_prompt. Two profiles can share the same model
    file (the App caches transcribers by model path) — the typical
    English/Chinese setup uses `small` for both.

    Construct via the `primary_profile()` and `secondary_profile()`
    factory functions below — those set the right default key. The
    dataclass defaults are placeholders that are overridden in
    `Config.from_dict` and the factory functions.
    """

    key: str = "alt_r"
    model: str = "small"
    language: str = "auto"
    beam_size: int = 1
    initial_prompt: str = _EMBEDDED_PROMPT
    zh_conversion: str = "traditional"


def primary_profile() -> Profile:
    """Default primary profile: platform-aware hotkey, multilingual small,
    language=auto, embedded-vocab prompt."""
    return Profile(key=_default_primary_key())


def secondary_profile() -> Profile:
    """Default secondary profile: cmd_r (or Super on Linux/Windows),
    multilingual small, language=zh, embedded-vocab prompt."""
    return Profile(
        key=_default_secondary_key(),
        language="zh",
    )


@dataclass(frozen=True)
class AudioConfig:
    device: int | None = None
    sample_rate: int = 16000
    # Audio whose RMS is below this floor is treated as silence. Two
    # related things use it:
    #   1. The pre-transcribe gate: if the whole buffer's RMS is below
    #      this, skip whisper entirely. Stops whisper from hallucinating
    #      on near-empty recordings (e.g. user pressed the hotkey by
    #      accident). 0 disables.
    #   2. The auto-stop watchdog: while the key is held, if `auto_stop_seconds`
    #      of sub-threshold audio passes in a row, the watchdog
    #      synthesizes a release so the user doesn't have to time it
    #      themselves. Trailing silence is also trimmed from the
    #      buffer before transcribe.
    silence_threshold: float = 0.005
    # Speech gate. After a buffer clears `silence_threshold`, it is
    # framed into 20ms frames and each frame's RMS is compared against
    # a noise floor estimated from the buffer itself. This is what
    # rejects a press that captured only room tone, a fan, or a
    # keyboard click — a whole-buffer RMS lets those through, and
    # whisper then invents text.
    #
    # How far above the estimated noise floor a frame must be to count
    # as speech. 2.0 is 6dB; speech peaks sit 10-20dB above room tone.
    # Raise it in a noisy room (fewer false accepts, more lost quiet
    # syllables); lower it toward 1.5 for a very quiet, hot mic.
    vad_noise_margin: float = 2.0
    # Minimum accumulated speech needed before transcribing. A click
    # or a tap is one or two 20ms frames; below ~100ms whisper has no
    # context to decode anyway. 0 accepts any single frame above the
    # floor.
    vad_min_speech_ms: float = 80.0
    # A recording whose RMS is below `silence_threshold` counts as
    # "silent" for the dead-mic detector (see `dead_mic_consecutive`).
    # This is the same floor the silence gate and auto-stop watchdog
    # use, so "no signal" is judged consistently everywhere.
    #
    # How many consecutive *held* recordings must come back below
    # `silence_threshold` before speakinput shows a "microphone
    # detected but no audio" warning. The key is being held for a real
    # press while you speak, but nothing is captured — the classic
    # dead-mic symptom (device streams but the analog stage is silent).
    # A single near-silent recording is normal (accidental tap, a
    # pause); N in a row means the mic is broken/muted/mis-routed.
    # Any loud recording resets the counter. 0 disables the detector.
    dead_mic_consecutive: int = 3
    # Seconds of consecutive sub-threshold audio that triggers an
    # auto-stop while the key is held. 0 disables the watchdog entirely
    # (the old "release the key yourself" behavior). Default 0 — by
    # default the user releases the key themselves; raise it to a
    # typical end-of-sentence pause (e.g. 0.8) to enable the chunked
    # auto-stop behavior.
    auto_stop_seconds: float = 0
    # Window in seconds during which the most recent transcription is
    # reused as a continuity hint for the NEXT press. When a new press
    # starts and the previous clip's text is younger than this window,
    # the program appends it to `initial_prompt` so whisper doesn't
    # "reset" the topic between sentences.
    #
    # Two layers of context feed the prompt at transcribe time:
    #   1. The per-profile `initial_prompt` (lexical bias — vocabulary
    #      names, jargon, style hints). Static; never changes.
    #   2. The most recent transcript from a previous press, when its
    #      age is under this window. Across-press continuity only.
    #   3. Within a single press, the previous auto-stopped chunk's
    #      text is ALWAYS used — that is not gated by this window.
    #
    # The order in the final prompt is (1) + (2) + (3), so the static
    # vocabulary bias wins, then the across-press topic, then the
    # within-press sentence-level context. 0 disables the across-press
    # hint entirely (within-press still flows).
    prev_clip_window_seconds: float = 30.0
    # Pause any playing media (music, video) when the hotkey is pressed
    # and resume it when the key is released. On Linux requires
    # `playerctl` (MPRIS); on macOS prefers `nowplaying-cli` (all apps via
    # the system Now Playing service) and falls back to osascript
    # (Spotify/Music.app only); on Windows uses PowerShell SMTC. No-op
    # when no backend is found.
    pause_media: bool = True


@dataclass(frozen=True)
class InjectConfig:
    restore_clipboard_ms: int = 50
    trailing_space: bool = True
    # Output backend. One of:
    #   "auto"    — platform-driven selection (default)
    #   "pynput"  — pynput (macOS / Windows / X11 Linux)
    #   "wtype"   — wtype (wlroots Wayland, daemon-free)
    #   "ydotool" — ydotool (Wayland fallback, needs ydotoold running)
    # `auto` resolves at App construction time: macOS/Windows→pynput;
    # Linux+Wayland→wtype→ydotool→pynput; Linux+X11→pynput.
    backend: str = "auto"


VALID_INJECT_BACKENDS = ("auto", "pynput", "wtype", "ydotool")

VALID_ENGINES = ENGINES


@dataclass(frozen=True)
class TranscribeConfig:
    # STT engine. "whispercpp" is the default (pywhispercpp). The
    # other engines are loaded lazily and fall back to whispercpp
    # if their package isn't installed. See transcriber.py for the
    # engine registry.
    engine: str = "whispercpp"
    # GPU use. `None` means "auto-detect from the loaded pywhispercpp
    # wheel" — use GPU if the wheel was built with a GPU backend
    # (CUDA/Vulkan/Metal), else stay on CPU. `True` forces GPU on
    # (with a stderr warning if the wheel is CPU-only). `False`
    # forces CPU. The TOML "auto" string is normalized to `None`
    # at load time.
    use_gpu: bool | None = None
    gpu_device: int = 0
    # Number of CPU threads for the CPU path. 0 = pywhispercpp's
    # default (min(4, hardware_concurrency())). Bump this on big
    # x86 boxes (16+ cores) where the default leaves cores idle.
    n_threads: int = 0


@dataclass(frozen=True)
class RecoveryConfig:
    """Configurable auto-recovery for every component that can fail at
    runtime. Each section controls a different failure domain; all
    default to the aggressive self-healing behavior the app already
    had (so existing configs are unchanged). Set any of these to 0 to
    disable that recovery path — useful when you'd rather see the
    failure than have it masked.

    The goal: every error — hardware removal, model crash, injector
    wedge — is recovered by the program itself. The user should never
    have to restart speakinput to get a working hotkey again.
    """

    # Transcriber: when transcribe() raises, reload the model and
    # retry up to this many times before giving up on this chunk.
    # 0 = no retry (old behavior: log and drop the audio).
    # 1 = one reload+retry. 2+ = reload, retry, reload, retry, ...
    transcribe_retries: int = 2
    # Seconds to wait between transcribe retries (backoff). 0 = retry
    # immediately; 1.0 = wait 1s between attempts. Keeps a wedged
    # model from spamming reloads.
    transcribe_backoff_s: float = 0.5

    # Microphone: when the configured audio device disappears (USB
    # unplug, Bluetooth disconnect), re-enumerate and try the next
    # available input device instead of falling back to system
    # default only. 0 = system-default fallback only (old behavior).
    # 1 = scan all input devices and pick a working one.
    mic_failover_scan: bool = True
    # When a press fails because the mic is gone, how many times to
    # retry opening a stream (with the fallback device) before
    # surfacing the error to the user. 0 = fail immediately on the
    # first press after a disconnect (the release path shows 'error').
    mic_open_retries: int = 2

    # Injector: when the selected output backend fails at runtime
    # (wtype returns non-zero, ydotool socket vanished, pynput
    # wedged), try the next backend in the chain instead of just
    # logging. 0 = no fallback (old behavior). 1 = try all available
    # backends.
    injector_fallback: bool = True

    # Listener: the liveness watcher already restarts dead listeners.
    # This controls the backoff window (seconds) — a listener that
    # dies again within this window is considered unrecoverable and
    # the user is warned instead of flapping. 0 = always try to
    # restart (may flap forever on a permission revocation).
    listener_restart_min_interval_s: float = 60.0

    # Transcribe timeout: if transcribe() takes longer than this many
    # seconds, abandon it (the native call is wedged — GPU hang,
    # CUDA OOM recovery, Vulkan device-lost, Metal command buffer
    # stuck). The transcriber instance is poisoned either way; the
    # next press reloads a fresh one. 0 = no timeout (old behavior:
    # a hang here holds the event worker and the busy lock forever,
    # every later press is ignored as "already busy"). Default 30s
    # is well above the slowest healthy transcribe (a 30s clip on a
    # CPU-only small model is ~10s) but short enough that a wedged
    # GPU recovers within half a minute instead of requiring a
    # manual restart.
    transcribe_timeout_s: float = 30.0

    # Inject timeout: if injector.inject() takes longer than this many
    # seconds, abandon it (pynput's HID event system wedged after
    # sleep, the focused app is unresponsive, the clipboard paste is
    # stuck). The subprocess-based backends (wtype, ydotool, pbcopy)
    # are already bounded by their own _SUBPROCESS_TIMEOUT_S; this
    # covers the pynput path which has no internal timeout. 0 = no
    # timeout (old behavior: a hang here holds the event worker and
    # the busy lock forever). Default 10s is generous for a normal
    # inject (sub-100ms) but short enough that a wedged HID path
    # recovers quickly.
    inject_timeout_s: float = 10.0

    # Busy-lock watchdog: if the busy lock has been held continuously
    # for longer than this many seconds, fire _abort_press to release
    # it. This is the universal backstop for ANY hang in the
    # processing pipeline — a transcribe hang, an inject hang, a
    # model reload hang, or any future code path that holds the lock
    # too long. Without it, a stuck press makes every later press
    # silently ignored as "already busy" and the only way out is a
    # manual restart. 0 = disable the watchdog (old behavior).
    # Default 120s is well above the slowest healthy press+transcribe
    # +inject cycle (a 30s clip + 10s transcribe + 1s inject = ~41s)
    # but short enough that a truly wedged press recovers within two
    # minutes instead of never.
    busy_lock_timeout_s: float = 120.0


@dataclass(frozen=True)
class Config:
    primary: Profile = field(default_factory=primary_profile)
    secondary: Profile | None = None
    audio: AudioConfig = field(default_factory=AudioConfig)
    inject: InjectConfig = field(default_factory=InjectConfig)
    transcribe: TranscribeConfig = field(default_factory=TranscribeConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)

    @classmethod
    def from_toml(cls, path: Path) -> "Config":
        with path.open("rb") as f:
            data = tomllib.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        profiles_raw = data.get("profile", {})
        primary_raw = profiles_raw.get("primary", {})
        primary = Profile(
            key=primary_raw.get("key", _default_primary_key()),
            model=primary_raw.get("model", "small"),
            language=primary_raw.get("language", "auto"),
            beam_size=primary_raw.get("beam_size", 1),
            initial_prompt=primary_raw.get("initial_prompt", _EMBEDDED_PROMPT),
            zh_conversion=primary_raw.get("zh_conversion", "traditional"),
        )
        secondary_raw = profiles_raw.get("secondary")
        if secondary_raw is None:
            secondary = None
        else:
            secondary = Profile(
                key=secondary_raw.get("key", _default_secondary_key()),
                model=secondary_raw.get("model", "small"),
                language=secondary_raw.get("language", "zh"),
                beam_size=secondary_raw.get("beam_size", 1),
                initial_prompt=secondary_raw.get("initial_prompt", _EMBEDDED_PROMPT),
                zh_conversion=secondary_raw.get("zh_conversion", "traditional"),
            )
        audio_raw = dict(data.get("audio", {}))
        # `device` is intentionally optional in the TOML file (it has no null
        # literal). If absent, the dataclass default of None wins.
        if "device" in audio_raw and audio_raw["device"] is None:
            audio_raw["device"] = None
        audio = AudioConfig(**audio_raw)
        inject = InjectConfig(**data.get("inject", {}))
        transcribe_raw = dict(data.get("transcribe", {}))
        # TOML has no `null` literal in this config; the string "auto"
        # is the user-facing way to say "let the app decide" and maps
        # to the Python `None` auto-detect sentinel.
        if isinstance(transcribe_raw.get("use_gpu"), str):
            ug = transcribe_raw["use_gpu"].strip().lower()
            if ug in ("auto", ""):
                transcribe_raw["use_gpu"] = None
            elif ug in ("true", "yes", "1"):
                transcribe_raw["use_gpu"] = True
            elif ug in ("false", "no", "0"):
                transcribe_raw["use_gpu"] = False
            # else: leave the bool as-is; validate() will catch garbage
        transcribe = TranscribeConfig(**transcribe_raw)
        recovery = RecoveryConfig(**data.get("recovery", {}))
        return cls(
            primary=primary,
            secondary=secondary,
            audio=audio,
            inject=inject,
            transcribe=transcribe,
            recovery=recovery,
        )

    def validate(self) -> None:
        if self.transcribe.engine not in VALID_ENGINES:
            raise ValueError(
                f"transcribe.engine must be one of {VALID_ENGINES}, "
                f"got {self.transcribe.engine!r}"
            )
        engine = self.transcribe.engine
        for label, profile in (("primary", self.primary), ("secondary", self.secondary)):
            if profile is None:
                continue
            spec = None
            if engine != "apple":
                try:
                    spec = get_spec(engine, profile.model)
                except ModelNotFoundError:
                    raise ValueError(
                        f"profile.{label}.model must be one of {models_for(engine)} "
                        f"with engine={engine!r}, got {profile.model!r}"
                    ) from None
            if profile.language not in VALID_LANGUAGES:
                raise ValueError(
                    f"profile.{label}.language must be one of {VALID_LANGUAGES}, "
                    f"got {profile.language!r}"
                )
            if (
                spec is not None
                and spec.english_only
                and profile.language not in ("auto", "en")
            ):
                raise ValueError(
                    f"profile.{label}: model {profile.model!r} is English-only; "
                    f"set language to 'en' or 'auto', or pick a multilingual model."
                )
            if profile.key not in VALID_HOTKEYS:
                raise ValueError(
                    f"profile.{label}.key must be one of {VALID_HOTKEYS}, "
                    f"got {profile.key!r}"
                )
            if not 1 <= profile.beam_size <= 10:
                raise ValueError(
                    f"profile.{label}.beam_size must be in [1, 10], "
                    f"got {profile.beam_size}"
                )
            if profile.zh_conversion not in VALID_ZH_CONVERSION:
                raise ValueError(
                    f"profile.{label}.zh_conversion must be one of {VALID_ZH_CONVERSION}, "
                    f"got {profile.zh_conversion!r}"
                )
        if (
            self.secondary is not None
            and self.primary.key == self.secondary.key
        ):
            raise ValueError(
                f"primary and secondary profiles share the same key "
                f"({self.primary.key!r}); pick distinct keys"
            )
        if self.audio.sample_rate <= 0:
            raise ValueError("audio.sample_rate must be positive")
        if self.audio.silence_threshold < 0:
            raise ValueError("audio.silence_threshold must be >= 0 (0 disables)")
        if self.audio.vad_noise_margin < 1 or not math.isfinite(
            self.audio.vad_noise_margin
        ):
            raise ValueError(
                "audio.vad_noise_margin must be a finite number >= 1 "
                "(1 means 'any frame above the noise floor is speech')"
            )
        if self.audio.vad_min_speech_ms < 0 or not math.isfinite(
            self.audio.vad_min_speech_ms
        ):
            raise ValueError("audio.vad_min_speech_ms must be finite and >= 0")
        if self.audio.dead_mic_consecutive < 0:
            raise ValueError(
                "audio.dead_mic_consecutive must be >= 0 (0 disables the dead-mic detector)"
            )
        if self.audio.auto_stop_seconds < 0:
            raise ValueError("audio.auto_stop_seconds must be >= 0 (0 disables)")
        if self.audio.prev_clip_window_seconds < 0:
            raise ValueError(
                "audio.prev_clip_window_seconds must be >= 0 (0 disables across-press hint)"
            )
        if self.inject.backend not in VALID_INJECT_BACKENDS:
            raise ValueError(
                f"inject.backend must be one of {VALID_INJECT_BACKENDS}, "
                f"got {self.inject.backend!r}"
            )
        if not isinstance(self.transcribe.use_gpu, (bool, type(None))):
            raise ValueError(
                f"transcribe.use_gpu must be a bool or 'auto', "
                f"got {self.transcribe.use_gpu!r}"
            )
        if self.transcribe.gpu_device < 0:
            raise ValueError(
                f"transcribe.gpu_device must be >= 0, "
                f"got {self.transcribe.gpu_device}"
            )
        if self.transcribe.n_threads < 0:
            raise ValueError(
                f"transcribe.n_threads must be >= 0 (0 = auto), "
                f"got {self.transcribe.n_threads}"
            )
        if self.recovery.transcribe_retries < 0:
            raise ValueError(
                f"recovery.transcribe_retries must be >= 0, "
                f"got {self.recovery.transcribe_retries}"
            )
        if self.recovery.transcribe_backoff_s < 0:
            raise ValueError(
                f"recovery.transcribe_backoff_s must be >= 0, "
                f"got {self.recovery.transcribe_backoff_s}"
            )
        if self.recovery.mic_open_retries < 0:
            raise ValueError(
                f"recovery.mic_open_retries must be >= 0, "
                f"got {self.recovery.mic_open_retries}"
            )
        if self.recovery.listener_restart_min_interval_s < 0:
            raise ValueError(
                f"recovery.listener_restart_min_interval_s must be >= 0, "
                f"got {self.recovery.listener_restart_min_interval_s}"
            )
        if self.recovery.transcribe_timeout_s < 0:
            raise ValueError(
                f"recovery.transcribe_timeout_s must be >= 0 (0 disables), "
                f"got {self.recovery.transcribe_timeout_s}"
            )
        if self.recovery.inject_timeout_s < 0:
            raise ValueError(
                f"recovery.inject_timeout_s must be >= 0 (0 disables), "
                f"got {self.recovery.inject_timeout_s}"
            )
        if self.recovery.busy_lock_timeout_s < 0:
            raise ValueError(
                f"recovery.busy_lock_timeout_s must be >= 0 (0 disables), "
                f"got {self.recovery.busy_lock_timeout_s}"
            )

    def to_toml(self) -> str:
        """Serialize this effective config to TOML (no comments preserved)."""
        lines = [
            "# Speak Input configuration",
            "# Saved by `speakinput --save-config`.",
            "",
        ]

        def _append_table(table: str, obj: Any) -> None:
            lines.append(f"[{table}]")
            for f in fields(obj):
                value = getattr(obj, f.name)
                if table == "transcribe" and f.name == "use_gpu" and value is None:
                    lines.append('use_gpu = "auto"')
                    continue
                if value is None:
                    continue
                lines.append(f"{f.name} = {_toml_value(value)}")
            lines.append("")

        _append_table("profile.primary", self.primary)
        if self.secondary is not None:
            _append_table("profile.secondary", self.secondary)
        _append_table("audio", self.audio)
        _append_table("inject", self.inject)
        _append_table("transcribe", self.transcribe)
        _append_table("recovery", self.recovery)
        return "\n".join(lines).rstrip() + "\n"

    def with_overrides(self, **overrides: Any) -> "Config":
        """Return a copy with select fields overridden (used by CLI flags).

        All overrides apply to the primary profile only. The secondary
        profile is meant to be configured via config.toml; the CLI does
        not expose per-profile flags. Pass `secondary=...` to replace
        the entire secondary profile object, or `secondary=None` to
        disable it.
        """
        primary_keys = set(Profile.__annotations__)
        if any(k in primary_keys for k in overrides):
            primary = replace(
                self.primary,
                **{k: v for k, v in overrides.items() if k in primary_keys},
            )
            overrides = {k: v for k, v in overrides.items() if k not in primary_keys}
        else:
            primary = self.primary
        audio_keys = set(AudioConfig.__annotations__)
        if any(k in audio_keys for k in overrides):
            audio = replace(
                self.audio,
                **{k: v for k, v in overrides.items() if k in audio_keys},
            )
            overrides = {k: v for k, v in overrides.items() if k not in audio_keys}
        else:
            audio = self.audio
        inject_keys = set(InjectConfig.__annotations__)
        if any(k in inject_keys for k in overrides):
            inject = replace(
                self.inject,
                **{k: v for k, v in overrides.items() if k in inject_keys},
            )
            overrides = {k: v for k, v in overrides.items() if k not in inject_keys}
        else:
            inject = self.inject
        transcribe_keys = set(TranscribeConfig.__annotations__)
        if any(k in transcribe_keys for k in overrides):
            transcribe = replace(
                self.transcribe,
                **{k: v for k, v in overrides.items() if k in transcribe_keys},
            )
            overrides = {k: v for k, v in overrides.items() if k not in transcribe_keys}
        else:
            transcribe = self.transcribe
        recovery_keys = set(RecoveryConfig.__annotations__)
        if any(k in recovery_keys for k in overrides):
            recovery = replace(
                self.recovery,
                **{k: v for k, v in overrides.items() if k in recovery_keys},
            )
            overrides = {k: v for k, v in overrides.items() if k not in recovery_keys}
        else:
            recovery = self.recovery
        secondary = overrides.pop("secondary", self.secondary)
        return Config(
            primary=primary,
            secondary=secondary,
            audio=audio,
            inject=inject,
            transcribe=transcribe,
            recovery=recovery,
        )


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    raise TypeError(f"cannot serialize value of type {type(value).__name__} to TOML")


def default_config_path() -> Path:
    return Path(user_config_dir(APP_NAME, appauthor=False)) / "config.toml"


def _atomic_write(path: Path, text: str) -> Path:
    """Atomically write `text` to `path`, preserving symlinks and mode.

    Returns the expanded path as supplied (not the resolved symlink target).
    """
    path = Path(path).expanduser()
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            mode = stat.S_IMODE(target.stat().st_mode)
        else:
            mode = 0o600
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def save_config(config: Config, path: Path) -> Path:
    """Atomically write `config` as TOML to `path`."""
    return _atomic_write(path, config.to_toml())


def _lookup_table(doc: Any, keys: tuple[str, ...]) -> Any:
    node: Any = doc
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None


def _field_value_equal(name: str, target: Any, orig: Any) -> bool:
    if name in _FLOAT_FIELDS:
        if isinstance(target, bool) or isinstance(orig, bool):
            return False
        if isinstance(target, (int, float)) and isinstance(orig, (int, float)):
            return float(target) == float(orig)
        return False
    if isinstance(target, bool) != isinstance(orig, bool):
        return False
    return bool(target == orig)


def _uses_crlf(text: str) -> bool:
    return "\r\n" in text and "\n" not in text.replace("\r\n", "")


def _new_section_table(
    tomlkit_module: Any, section: str, field_names: tuple[str, ...], obj: Any
) -> Any:
    table = tomlkit_module.table()
    for name in field_names:
        value = getattr(obj, name)
        if section == "audio" and name == "device" and value is None:
            continue
        if section == "transcribe" and name == "use_gpu" and value is None:
            value = "auto"
        elif name in _FLOAT_FIELDS:
            value = float(value)
        table[name] = value
    return table


def _attach_table(doc: Any, keys: tuple[str, ...], table: Any, tomlkit_module: Any) -> None:
    if keys[0] == "profile":
        if "profile" not in doc:
            doc["profile"] = tomlkit_module.table()
        doc["profile"][keys[1]] = table
    else:
        doc[keys[0]] = table


def save_config_preserving(config: Config, path: Path, original_text: str) -> Path:
    """Apply `config` to `original_text` in place, preserving comments.

    Only keys whose target value differs from the loaded value are rewritten;
    missing tables for present sections are created. The result is re-parsed
    and must equal `config` before the file is replaced atomically.
    """
    import tomlkit

    if original_text.strip():
        doc = tomlkit.parse(original_text)
        orig = Config.from_dict(tomllib.loads(original_text))
    else:
        doc = tomlkit.document()
        orig = Config()

    for section, keys, field_names in _SECTION_SPECS:
        target_obj = getattr(config, keys[-1])
        table = _lookup_table(doc, keys)
        if target_obj is None:
            if table is not None:
                parent: Any = doc
                for key in keys[:-1]:
                    parent = parent[key]
                del parent[keys[-1]]
            continue
        if table is None:
            new_table = _new_section_table(tomlkit, section, field_names, target_obj)
            _attach_table(doc, keys, new_table, tomlkit)
            continue
        orig_obj = getattr(orig, keys[-1])
        for name in field_names:
            target_value = getattr(target_obj, name)
            orig_value = getattr(orig_obj, name) if orig_obj is not None else None
            if _field_value_equal(name, target_value, orig_value):
                continue
            if section == "audio" and name == "device" and target_value is None:
                if name in table:
                    del table[name]
                continue
            if section == "transcribe" and name == "use_gpu" and target_value is None:
                table[name] = "auto"
                continue
            if name in _FLOAT_FIELDS:
                target_value = float(target_value)
            table[name] = target_value

    # tomlkit emits LF for lines it creates even when the file is CRLF, so
    # normalise the whole body and drop trailing whitespace-only lines.
    uses_crlf = _uses_crlf(original_text)
    out = re.sub(r"(?:\n[ \t]*)+\Z", "", tomlkit.dumps(doc).replace("\r\n", "\n"))
    if uses_crlf:
        out = out.replace("\n", "\r\n") + "\r\n"
    else:
        out += "\n"
    if Config.from_dict(tomllib.loads(out)) != config:
        raise ValueError("internal error: preserved write did not round-trip")
    return _atomic_write(path, out)


def load_config(path: Path | None = None) -> tuple["Config", Path | None]:
    """Load config from `path`, falling back to the user config dir.

    Returns ``(config, source_path)``. If the resolved file is missing,
    returns ``(Config(), None)`` — the dataclass defaults. The program
    does not auto-write a config file; the user runs `./start.sh` (which
    copies the example on first run) or
    `cp config.example.toml ~/.config/speakinput/config.toml`.

    The returned `source_path` is non-None when a user-edited file was
    read, None when the program is running on its baked-in defaults.
    """
    resolved = path or default_config_path()
    if not resolved.exists():
        return Config(), None
    cfg = Config.from_toml(resolved)
    cfg.validate()
    return cfg, resolved
