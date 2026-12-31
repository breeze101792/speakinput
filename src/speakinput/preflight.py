"""Startup dependency sanity check.

Every check imports the module and exercises the code path the app
depends on, so a package that is installed but broken is reported the
same way as a missing one. Must stay import-light: `--check-deps` runs
before install and `--tui` must not pull these modules in.

A failed check with `required=False` is reported as `warn`: the app
still runs (the engine falls back to whispercpp) and `--check-deps`
exits 0.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass

from speakinput.config import Config

CORE_MODULES: tuple[str, ...] = (
    "numpy",
    "sounddevice",
    "pyperclip",
    "platformdirs",
    "pynput",
)
LINUX_ONLY_MODULES: tuple[str, ...] = ("evdev",)
INSTALL_REMEDY = './start.sh (or pip install -e ".[menu]")'
SHERPA_REMEDY = 'pip install -e ".[sherpa]"'
ENGINE_REMEDY = {
    "sherpa_onnx": SHERPA_REMEDY,
    "faster_whisper": "pip install faster-whisper",
    "apple": "run on macOS, or configure another engine",
}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    remedy: str = ""
    required: bool = True


def format_check(check: Check) -> list[str]:
    """Render one check as `[deps]` lines (fix line only on failure)."""
    if check.ok:
        status = "ok"
    elif check.required:
        status = "FAIL"
    else:
        status = "warn"
    lines = [f"[deps] {status:4} {check.name}: {check.detail}"]
    if not check.ok and check.remedy:
        lines.append(f"[deps]      fix: {check.remedy}")
    return lines


def required_ok(checks: list[Check]) -> bool:
    """True when no required check failed (warnings do not count)."""
    return all(check.ok or not check.required for check in checks)


def _import_module(name: str):
    return importlib.import_module(name)


def _import_check(module: str) -> Check:
    try:
        _import_module(module)
    except Exception as exc:
        return Check(module, False, f"{type(exc).__name__}: {exc}", INSTALL_REMEDY)
    return Check(module, True, "imported")


def _engine_check(config: Config) -> Check:
    engine = config.transcribe.engine
    name = f"engine:{engine}"
    remedy = ENGINE_REMEDY.get(engine, INSTALL_REMEDY)
    required = engine == "whispercpp"
    try:
        module = _import_module("speakinput.transcriber")
        ok, reason = module.engine_available(engine)
    except Exception as exc:
        return Check(
            name, False, f"{type(exc).__name__}: {exc}", remedy, required
        )
    if ok:
        return Check(name, True, "available")
    detail = reason or "not available"
    if not required:
        detail += " (app falls back to whispercpp)"
    return Check(name, False, detail, remedy, required)


def _opencc_check(config: Config) -> Check:
    profiles = [config.primary]
    if config.secondary is not None:
        profiles.append(config.secondary)
    directions: set[str] = set()
    for profile in profiles:
        if profile.zh_conversion == "traditional":
            directions.add("s2t")
        elif profile.zh_conversion == "simplified":
            directions.add("t2s")
    if not directions:
        return Check("opencc", True, "not needed (zh_conversion=off)")
    try:
        module = _import_module("opencc")
    except Exception as exc:
        return Check("opencc", False, f"{type(exc).__name__}: {exc}", INSTALL_REMEDY)
    for direction in sorted(directions):
        try:
            module.OpenCC(direction)
        except Exception as exc:
            return Check(
                "opencc",
                False,
                f"OpenCC({direction!r}) failed: {type(exc).__name__}: {exc}",
                INSTALL_REMEDY,
            )
    return Check("opencc", True, f"ready ({', '.join(sorted(directions))})")


def run_preflight(config: Config) -> list[Check]:
    """Return one Check per runtime dependency, in stable order."""
    modules = CORE_MODULES + (LINUX_ONLY_MODULES if sys.platform == "linux" else ())
    checks = [_import_check(module) for module in modules]
    checks.append(_engine_check(config))
    checks.append(_opencc_check(config))
    return checks
