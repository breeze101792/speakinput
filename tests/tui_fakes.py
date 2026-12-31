"""Fake curses screen and driver helpers for the config TUI tests."""

from __future__ import annotations

import sys
import types
from collections import deque
from pathlib import Path

from speakinput import config as config_mod
from speakinput import tui


KEY_RESIZE = 410


class Resize:
    """Fake input item that resizes the screen then yields KEY_RESIZE."""

    def __init__(self, height: int, width: int) -> None:
        self.height = height
        self.width = width


class StopView(Exception):
    """Raised by the fake screen to freeze a mid-session screen snapshot."""


class FakeScreen:
    """Minimal curses-window fake for `_run_view`."""

    def __init__(self, height: int = 24, width: int = 80, keys=()) -> None:
        self.height = height
        self.width = width
        self.keys = deque(keys)
        self.addstr_calls: list[tuple[int, int, str, int]] = []
        self.refresh_count = 0
        self.erase_count = 0
        self.move_calls: list[tuple[int, int]] = []
        self.keypad_calls: list[bool] = []
        self._reset_grid()

    def _reset_grid(self) -> None:
        self.grid = [[" "] * self.width for _ in range(self.height)]
        self.attrs = [[0] * self.width for _ in range(self.height)]

    def getmaxyx(self) -> tuple[int, int]:
        return (self.height, self.width)

    def erase(self) -> None:
        self._reset_grid()
        self.erase_count += 1

    def addstr(self, y: int, x: int, text: str, attr: int = 0) -> None:
        text = str(text)
        if not text:
            return
        if y < 0 or y >= self.height or x < 0 or x >= self.width:
            raise AssertionError(
                f"addstr out of range: y={y} x={x} size={self.height}x"
                f"{self.width} text={text!r}"
            )
        if x + len(text) > self.width:
            raise AssertionError(
                f"addstr overflows row: y={y} x={x} len={len(text)} "
                f"width={self.width} text={text!r}"
            )
        self.addstr_calls.append((y, x, text, attr))
        for offset, char in enumerate(text):
            col = x + offset
            self.grid[y][col] = char
            self.attrs[y][col] = attr

    def refresh(self) -> None:
        self.refresh_count += 1

    def move(self, y: int, x: int) -> None:
        self.move_calls.append((y, x))

    def get_wch(self):
        if not self.keys:
            raise AssertionError("fake screen input exhausted")
        item = self.keys.popleft()
        if isinstance(item, Resize):
            self.height, self.width = item.height, item.width
            self._reset_grid()
            return KEY_RESIZE
        if isinstance(item, BaseException):
            raise item
        return item

    def keypad(self, flag: bool) -> None:
        self.keypad_calls.append(flag)

    def set_size(self, height: int, width: int) -> None:
        self.height, self.width = height, width
        self._reset_grid()

    def line(self, y: int) -> str:
        return "".join(self.grid[y])

    def lines(self) -> list[str]:
        return [self.line(y) for y in range(self.height)]

    def text_at(self, y: int, x: int, length: int) -> str:
        return self.line(y)[x : x + length]

    def cell_attr(self, y: int, x: int) -> int:
        return self.attrs[y][x]

    def drawn_text(self) -> str:
        return "\n".join(self.addstr_calls_text())

    def addstr_calls_text(self) -> list[str]:
        return [call[2] for call in self.addstr_calls]


def make_fake_curses(
    screen: FakeScreen,
    *,
    has_colors: bool = False,
    wrapper=None,
    endwin_raises: bool = False,
    events: list[str] | None = None,
) -> types.ModuleType:
    """Build a stand-in `curses` module that records calls."""
    mod = types.ModuleType("curses")

    class error(Exception):
        pass

    mod.error = error
    mod.A_NORMAL = 0
    mod.A_BOLD = 1 << 21
    mod.A_REVERSE = 1 << 18
    mod.A_UNDERLINE = 1 << 17
    mod.COLOR_RED = 1
    mod.COLOR_GREEN = 2
    calls: list[tuple[str, tuple, dict]] = []
    mod.calls = calls

    def _record(name: str):
        def fn(*args, **kwargs):
            calls.append((name, args, kwargs))

        return fn

    for name in (
        "set_escdelay",
        "raw",
        "noecho",
        "noraw",
        "echo",
        "curs_set",
        "start_color",
        "use_default_colors",
        "init_pair",
    ):
        setattr(mod, name, _record(name))
    mod.has_colors = lambda: has_colors
    mod.color_pair = lambda number: number << 8

    def endwin() -> None:
        calls.append(("endwin", (), {}))
        if events is not None:
            events.append("endwin")
        if endwin_raises:
            raise error("endwin failed")

    mod.endwin = endwin

    def default_wrapper(func, *args, **kwargs):
        calls.append(("wrapper", args, kwargs))
        try:
            return func(screen, *args, **kwargs)
        finally:
            endwin()

    mod.wrapper = wrapper if wrapper is not None else default_wrapper
    return mod


def drive_view(
    monkeypatch,
    editor,
    keys=(),
    *,
    height: int = 24,
    width: int = 80,
    has_colors: bool = False,
    screen: FakeScreen | None = None,
    stop: bool = False,
):
    """Run `_run_view` with a fake curses module and fake screen.

    With `stop=True`, append a sentinel exception so the screen can be
    inspected mid-session; the returned code is None in that case.
    """
    key_list = list(keys)
    if stop:
        key_list.append(StopView())
    if screen is None:
        screen = FakeScreen(height, width, key_list)
    else:
        screen.keys.extend(key_list)
    fake_curses = make_fake_curses(screen, has_colors=has_colors)
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    try:
        code = tui._run_view(screen, editor)
    except StopView:
        code = None
    return code, screen, fake_curses


def run_tui_fake(
    monkeypatch,
    target,
    seed,
    keys=(),
    *,
    height: int = 24,
    width: int = 80,
    has_colors: bool = False,
    wrapper=None,
    endwin_raises: bool = False,
    events: list[str] | None = None,
):
    """Run `run_tui` with a fake curses module.

    The default wrapper calls `_run_view` with the fake screen.
    """
    screen = FakeScreen(height, width, keys)
    fake_curses = make_fake_curses(
        screen,
        has_colors=has_colors,
        wrapper=wrapper,
        endwin_raises=endwin_raises,
        events=events,
    )
    monkeypatch.setitem(sys.modules, "curses", fake_curses)
    code = tui.run_tui(target, seed)
    return code, screen, fake_curses


def example_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config.example.toml"


def example_text() -> str:
    return example_path().read_text(encoding="utf-8")


def freeze_platform_defaults(
    monkeypatch, primary: str = "alt_r", secondary: str = "cmd_r"
) -> None:
    monkeypatch.setattr(config_mod, "_default_primary_key", lambda: primary)
    monkeypatch.setattr(config_mod, "_default_secondary_key", lambda: secondary)


def write_editor(
    tmp_path: Path,
    text: str,
    *,
    name: str = "config.toml",
    monkeypatch=None,
):
    """Write `text` to a file and return a loaded `ConfigEditor`."""
    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return tui.ConfigEditor.load(target)
