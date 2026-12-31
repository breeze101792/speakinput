"""Command-line interface."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from speakinput.config import (
    VALID_ENGINES,
    VALID_LANGUAGES,
    Config,
    Profile,
    default_config_path,
    load_config,
    save_config,
)
from speakinput.languages import LANGUAGES
from speakinput.models import (
    CATALOG,
    ENGINES,
    ModelDownloadError,
    ModelNotFoundError,
    all_model_names,
    default_model_for,
    engine_for_model,
    models_for,
)
from speakinput.singleinstance import acquire as acquire_instance_lock


def App(*args, **kwargs):
    """Lazy shim for `speakinput.app.App` (keeps `--tui` headless)."""
    from speakinput.app import App as _App

    return _App(*args, **kwargs)


def list_input_devices():
    """Lazy shim for `speakinput.audio.list_input_devices`."""
    from speakinput.audio import list_input_devices as _list_input_devices

    return _list_input_devices()


def _model_sections() -> list[list[str]]:
    """Per-engine model listing lines, shared by `-L` and `--help`."""
    sections: list[list[str]] = []
    for engine in ENGINES:
        if engine == "sherpa_onnx":
            lines = ['sherpa_onnx (install with: pip install -e ".[sherpa]"):']
        else:
            lines = [f"{engine}:"]
        if engine == "apple":
            lines.append("  (model ignored; uses macOS SFSpeechRecognizer)")
            sections.append(lines)
            continue
        for name, spec in CATALOG[engine].items():
            if engine == "sherpa_onnx":
                size_mib = round(spec.size / (1024 * 1024))
                note = f"# multilingual (en, zh, ja), {size_mib} MiB download, CPU only"
            elif spec.english_only:
                note = "# English-only"
            elif "turbo-" in name:
                note = "# multilingual, quantised"
            else:
                note = "# multilingual"
            lines.append(f"  {name:<20} {note}")
        sections.append(lines)
    return sections


def _model_listing_text(header: str) -> str:
    body = "\n\n".join("\n".join(section) for section in _model_sections())
    return f"{header}\n\n{body}"


def _language_listing_text() -> str:
    lines = ["supported language codes (-g / profile.*.language):"]
    for code, spec in LANGUAGES.items():
        whisper = spec.whisper or "detect"
        sherpa = spec.sherpa or "detect"
        apple = spec.apple or "system"
        note = f"  # fallback: {spec.fallback}" if spec.fallback else ""
        lines.append(
            f"  {code:<5} whisper={whisper:<7} sherpa_onnx={sherpa:<9} "
            f"apple={apple:<7}{note}".rstrip()
        )
    lines.append(
        "  auto = detect per utterance; explicit codes skip detection. "
        "zh/ja need a multilingual Whisper model or sherpa_onnx Qwen3-ASR."
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speakinput",
        description="Push-to-talk voice transcription typed into the focused field.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            _model_listing_text("supported engines and models:")
            + "\n\n"
            + _language_listing_text()
        ),
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"Path to config.toml (default: {default_config_path()})",
    )
    parser.add_argument(
        "-C",
        "--edit-config",
        action="store_true",
        help=(
            f"Open the config file in $VISUAL (else $EDITOR, else vi) and exit. "
            f"Uses --config if given, otherwise {default_config_path()}. "
            f"Seeds the file from config.example.toml if it doesn't exist yet."
        ),
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help=(
            f"Open a terminal UI to edit the config file and exit. "
            f"Uses --config if given, otherwise {default_config_path()}. "
            f"Seeds the file from config.example.toml if it doesn't exist yet. "
            f"Needs an interactive terminal."
        ),
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Save the effective settings (including --engine/--model/--language "
        "and other overrides) to the config file and exit. Uses --config if "
        "given, otherwise the default user config path.",
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=all_model_names(),
        default=None,
        metavar="NAME",
        help="Override the primary profile's model; see -L for the models "
        "each engine accepts. A model valid for another engine switches to "
        "that engine automatically (default: small)",
    )
    parser.add_argument(
        "--engine",
        choices=VALID_ENGINES,
        default=None,
        metavar="NAME",
        help="Override the STT engine for this run (whispercpp | faster_whisper | "
        "apple | sherpa_onnx); profiles whose model is invalid for the new "
        "engine are remapped to that engine's default model",
    )
    parser.add_argument(
        "-l",
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit",
    )
    parser.add_argument(
        "-L",
        "--list-models",
        action="store_true",
        help="List available models by engine and exit",
    )
    parser.add_argument(
        "-g",
        "--language",
        choices=VALID_LANGUAGES,
        default=None,
        help="Override the primary profile's language (auto | en | zh | ja). "
        "'auto' detects per utterance; explicit values skip the language "
        "ID pass. Secondary profile's language is configured in config.toml.",
    )
    parser.add_argument(
        "-D",
        "--diagnose",
        action="store_true",
        help="Record for 2s and print the audio RMS without injecting text",
    )
    parser.add_argument(
        "--check-deps",
        action="store_true",
        help="Check that every required runtime package is installed and "
        "usable, then exit (0 = ok, 1 = dependency failed, 2 = config error)",
    )
    parser.add_argument(
        "-n",
        "--no-inject",
        action="store_true",
        help="In dry-run mode, print transcribed text to stderr instead of typing it",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="Log every key event and transcript to stderr (useful for permission issues)",
    )
    parser.add_argument(
        "-t",
        "--trailing-space",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Append a single space after each transcript (default: on; override with -T / --no-trailing-space)",
    )
    # Register the short form of the negation. BooleanOptionalAction only
    # attaches a short flag to the positive form; we mirror it here.
    parser.add_argument(
        "-T",
        action="store_false",
        dest="trailing_space",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        dest="use_gpu",
        default=None,
        help="Force GPU acceleration on. If the pywhispercpp wheel is "
        "CPU-only, logs a warning and falls back to CPU. See README "
        "→ 'GPU acceleration' for the wheel rebuild instructions.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_false",
        dest="use_gpu",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--gpu-device",
        type=int,
        default=None,
        metavar="N",
        help="GPU device index when multiple GPUs are present (default: 0)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help="Number of CPU threads for the CPU path (default: 0 = auto, "
        "min(4, hardware_concurrency()))",
    )
    parser.add_argument(
        "-S",
        "--silence-threshold",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Skip transcribe when audio RMS is below this floor (0 disables, default: 0.005)",
    )
    parser.add_argument(
        "-A",
        "--auto-stop-seconds",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Auto-stop after this many seconds of consecutive silence while the "
        "key is held (0 disables, default: 0). Trailing silence is also "
        "trimmed from the buffer before transcribe.",
    )
    parser.add_argument(
        "-P",
        "--initial-prompt",
        type=str,
        default=None,
        metavar="TEXT",
        help='Override the primary profile\'s whisper initial_prompt — '
        'bias the decoder toward specific vocabulary (e.g. names, jargon, '
        'acronyms). Empty for no prompt. Secondary profile is configured '
        'via config.toml.',
    )
    parser.add_argument(
        "--pause-media",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pause playing media on hotkey press, resume on release "
        "(default: on; override with --no-pause-media)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def _list_devices() -> int:
    try:
        devices = list_input_devices()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not devices:
        print("no input devices found", file=sys.stderr)
        return 1
    print(f"{'idx':>4}  {'channels':>8}  {'rate':>8}  name")
    for d in devices:
        print(
            f"{d['index']:>4}  {d['max_input_channels']:>8}  "
            f"{d['default_samplerate']:>8.0f}  {d['name']}"
        )
    return 0


def _list_models() -> int:
    """List curated models grouped by engine (no config/package/download)."""
    print(_model_listing_text("curated models by engine:"))
    return 0


def _check_deps(args) -> int:
    """Run the preflight dependency check.

    Exit 0 when every required check passed (warnings allowed), 1 when a
    required check failed, 2 on a config error (not a package problem).
    """
    from speakinput.preflight import format_check, required_ok, run_preflight

    try:
        config, _ = load_config(args.config)
    except Exception as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.engine is not None:
        config = _apply_engine_override(config, args.engine)
    if args.model:
        cur_engine = config.transcribe.engine
        if cur_engine != "apple" and args.model not in models_for(cur_engine):
            inferred = engine_for_model(args.model)
            if inferred is not None and inferred != cur_engine:
                config = _apply_engine_override(config, inferred)
    checks = run_preflight(config)
    for check in checks:
        for line in format_check(check):
            print(line)
    return 0 if required_ok(checks) else 1


def _apply_engine_override(config: Config, engine: str) -> Config:
    """Return `config` with `engine` and any incompatible profile models remapped."""
    from dataclasses import replace

    def _remap(profile: Profile | None) -> Profile | None:
        if profile is None or engine == "apple":
            return profile
        if profile.model in models_for(engine):
            return profile
        fallback = default_model_for(engine)
        if fallback is None:
            return profile
        return replace(profile, model=fallback)

    return replace(
        config,
        transcribe=replace(config.transcribe, engine=engine),
        primary=_remap(config.primary),
        secondary=_remap(config.secondary),
    )


def _example_config_path() -> Path | None:
    """Locate the bundled config.example.toml.

    Resolves in this order:
      1. Relative to the installed `speakinput` package (editable install
         puts the example at the repo root, two levels above `__init__.py`).
      2. CWD-relative — useful for `python -m speakinput` runs from the
         repo checkout.

    Returns None if neither exists; the caller surfaces a clear error.
    """
    try:
        import speakinput

        pkg = Path(speakinput.__file__).resolve().parent
        candidates = [pkg.parent.parent / "config.example.toml", pkg / "config.example.toml"]
    except Exception:
        candidates = []
    candidates.append(Path.cwd() / "config.example.toml")
    for c in candidates:
        if c.is_file():
            return c
    return None


def _resolve_config_target(arg: Path | None) -> Path:
    """Pick which config file `-C` should open.

    Honors an explicit `--config` if given; otherwise uses
    `default_config_path()`. The directory is created on demand so the
    first run of `-C` doesn't fail with "No such file or directory".
    """
    target = arg if arg is not None else default_config_path()
    target = target.expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _seed_example(target: Path) -> None:
    """Copy the bundled example config to `target` if it's missing.

    Mirrors what start.sh does on first run, so `-C` "just works" the
    first time a user wants to customize. Skips silently if the
    example can't be located (pip installs without package data), so
    `-C` on a missing config still tries to open a blank file.
    """
    if target.exists():
        return
    example = _example_config_path()
    if example is None:
        # No example bundled — fall through; the editor will open an
        # empty file. Better than hard-failing for a missing data file.
        return
    shutil.copyfile(example, target)


def _edit_config(target: Path | None) -> int:
    """Open the resolved config in the user's editor and return 0/non-zero.

    Editor selection matches the Unix convention: `$VISUAL` (GUI editor
    like VS Code / Sublime) → `$EDITOR` (terminal editor) → `vi` as a
    last resort. We launch via subprocess.run(check=True) so an editor
    that can't be found (ENOENT) or returns non-zero bubbles up as a
    proper exit code rather than masquerading as success.
    """
    path = _resolve_config_target(target)
    _seed_example(path)
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    print(f"opening {path} in {editor}", file=sys.stderr, flush=True)
    try:
        result = subprocess.run([editor, str(path)], check=False)
    except FileNotFoundError:
        print(
            f"error: editor {editor!r} not found on PATH "
            f"(set $VISUAL or $EDITOR to your editor of choice)",
            file=sys.stderr,
        )
        return 1
    return result.returncode


def _tui_config(target: Path | None) -> int:
    """Open the interactive config editor and return its exit code."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "error: --tui needs an interactive terminal; "
            "use -C/--edit-config to edit the file in $EDITOR",
            file=sys.stderr,
        )
        return 1
    from speakinput.tui import run_tui

    return run_tui(target, _seed_example)


def _diagnose(config: Config) -> int:
    import time

    import numpy as np

    from speakinput.app import _build_transcribers
    from speakinput.audio import AudioRecorder
    from speakinput.silence import analyse_speech, trim_trailing_silence

    # Bootstrap the primary profile's model the same way the live app
    # does, so a misconfigured `profile.primary.model` surfaces here
    # rather than at first transcribe(). We build transcribers for all
    # profiles so a secondary-only misconfiguration also surfaces (the
    # `_build_transcribers` helper applies the same auto-upgrade path).
    try:
        transcribers = _build_transcribers(
            [config.primary] + ([config.secondary] if config.secondary else []),
            engine=config.transcribe.engine,
            use_gpu=config.transcribe.use_gpu,
            gpu_device=config.transcribe.gpu_device,
            n_threads=config.transcribe.n_threads,
        )
    except ModelNotFoundError as exc:
        print(f"model error: {exc}", file=sys.stderr)
        return 2
    except ModelDownloadError as exc:
        print(f"model error: {exc}", file=sys.stderr)
        return 2

    print("loading model into memory...", file=sys.stderr)
    transcriber = transcribers[config.primary.key]
    # Force a warmup pass so the user can see if the model actually works.
    transcriber.transcribe(
        np.zeros(1600, dtype=np.float32),
        16000,
        language=config.primary.language,
    )
    print("model loaded", file=sys.stderr)

    print("recording 2s of audio...", file=sys.stderr)
    recorder = AudioRecorder(
        sample_rate=config.audio.sample_rate,
        device=config.audio.device,
        mic_failover_scan=config.recovery.mic_failover_scan,
        mic_open_retries=config.recovery.mic_open_retries,
    )
    recorder.start()
    time.sleep(2.0)
    audio = recorder.stop()
    if audio.size == 0:
        print("no audio captured (device=)", file=sys.stderr)
        return 1
    threshold = config.audio.silence_threshold
    # Trim exactly like the app does, so the numbers printed here are
    # the numbers the press path would compute.
    if threshold > 0 and audio.size:
        audio = trim_trailing_silence(audio, config.audio.sample_rate, threshold)
    rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
    print(
        f"captured {audio.size} samples ({audio.size / config.audio.sample_rate:.2f}s) rms={rms:.4f}"
    )
    if threshold > 0 and rms < threshold:
        print(
            f"warning: rms is below the silence_threshold ({threshold:.4f}). "
            "The mic device streams but little/no audio is reaching it — "
            "it may be muted or switched off, or the audio driver is "
            "wedged. See README → Troubleshooting → 'Microphone produces "
            "no sound even though it's detected'.",
            file=sys.stderr,
        )
    elif threshold > 0:
        # The buffer cleared the absolute floor — say whether the speech
        # gate would have let it through, so "nothing gets typed" can be
        # traced to the gate rather than to the mic or the model.
        stats = analyse_speech(
            audio,
            config.audio.sample_rate,
            threshold,
            noise_margin=config.audio.vad_noise_margin,
            min_speech_ms=config.audio.vad_min_speech_ms,
        )
        verdict = (
            "audio would reach whisper"
            if stats.has_speech
            else "audio would be dropped"
        )
        print(
            f"speech gate: noise_floor={stats.noise_floor:.4f}, "
            f"speech={stats.speech_ms:.0f}ms "
            f"(min {config.audio.vad_min_speech_ms:.0f}ms) — {verdict}. "
            f"Speak a few words during the recording to compare.",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose or args.debug else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )

    if args.list_devices:
        return _list_devices()
    if args.list_models:
        return _list_models()
    if args.check_deps:
        return _check_deps(args)
    # `-C` is an independent action — it must NOT acquire the single-
    # instance lock (we're not running the app) and must NOT load the
    # config (we're about to open it in an editor, not parse it).
    # Short-circuit ahead of both.
    if args.edit_config:
        return _edit_config(args.config)
    if args.tui:
        return _tui_config(args.config)

    # Acquire the single-instance lock before any heavy work. If another
    # speakinput is already running, this exits 3 immediately. The fd is
    # intentionally held for the rest of the process lifetime so the OS
    # releases the lock when we exit (or crash). `--save-config` is a
    # one-shot file action like -C and must work while the app is running.
    if not args.save_config:
        acquire_instance_lock()

    try:
        config, config_source = load_config(args.config)
    except Exception as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    if args.engine is not None:
        config = _apply_engine_override(config, args.engine)
    if args.model:
        cur_engine = config.transcribe.engine
        if (
            cur_engine != "apple"
            and args.model not in models_for(cur_engine)
        ):
            inferred = engine_for_model(args.model)
            if inferred is not None and inferred != cur_engine:
                config = _apply_engine_override(config, inferred)
        config = config.with_overrides(model=args.model)
    if args.language:
        config = config.with_overrides(language=args.language)
    if args.trailing_space is not None:
        config = config.with_overrides(trailing_space=args.trailing_space)
    if args.pause_media is not None:
        config = config.with_overrides(pause_media=args.pause_media)
    if args.silence_threshold is not None:
        config = config.with_overrides(silence_threshold=args.silence_threshold)
    if args.auto_stop_seconds is not None:
        config = config.with_overrides(auto_stop_seconds=args.auto_stop_seconds)
    if args.initial_prompt is not None:
        config = config.with_overrides(initial_prompt=args.initial_prompt)
    if args.use_gpu is not None:
        config = config.with_overrides(use_gpu=args.use_gpu)
    if args.gpu_device is not None:
        config = config.with_overrides(gpu_device=args.gpu_device)
    if args.threads is not None:
        config = config.with_overrides(n_threads=args.threads)

    try:
        config.validate()
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 1

    if args.save_config:
        target = args.config if args.config is not None else default_config_path()
        try:
            saved = save_config(config, target)
        except OSError as exc:
            print(f"config error: cannot save {target}: {exc}", file=sys.stderr)
            return 1
        print(f"config saved: {saved}", file=sys.stderr)
        return 0

    if args.diagnose:
        return _diagnose(config)

    app = App(
        config,
        dry_run=args.no_inject,
        debug=args.debug,
        config_source=config_source,
    )
    # `app.run()` installs its own SIGINT handler that sets the
    # shutdown event and lets the `finally` block in `run()` call
    # `app.shutdown()`. Python's `signal.signal` replaces the
    # default SIGINT handler that would have raised
    # `KeyboardInterrupt`, so a plain `except KeyboardInterrupt`
    # here would never fire — it just looked like a second layer
    # of defense. The previous shape is replaced with a direct
    # call so the program's behavior on Ctrl-C is documented in
    # exactly one place (app.py:run()).
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
