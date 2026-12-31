"""CLI tests for `--tui`: parsing, guards, seeding and non-interference.

Covers T-0039..T-0045.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from speakinput import cli
from speakinput import tui
from speakinput.config import Config, default_config_path
from tui_fakes import (
    FakeScreen,
    example_path,
    example_text,
    make_fake_curses,
)


class Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def run_cli(monkeypatch, argv, *, stdin_tty=True, stdout_tty=True):
    out = Stream(stdout_tty)
    err = Stream(False)
    inp = Stream(stdin_tty)
    monkeypatch.setattr(sys, "stdin", inp)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    try:
        rc = cli.main(list(argv))
    except SystemExit as exc:
        return exc.code, out.getvalue(), err.getvalue()
    return rc, out.getvalue(), err.getvalue()


def _capture_wrapper(store, target=None):
    def wrapper(func, editor):
        store["editor"] = editor
        store["called"] = True
        if target is not None:
            store["bytes"] = target.read_bytes()
        return 0

    return wrapper


def _install_fake_curses(monkeypatch, wrapper=None):
    screen = FakeScreen()
    fake = make_fake_curses(screen, wrapper=wrapper)
    monkeypatch.setitem(sys.modules, "curses", fake)
    return screen, fake


def _valid_text() -> str:
    return Config(
        secondary=None,
    ).to_toml()


# --- T-0039: flag, precedence and main() short-circuit --------------------


def test_tui_flag_parses_long_only_and_help_lists_it():
    parser = cli._build_parser()
    assert parser.parse_args(["--tui"]).tui is True
    assert parser.parse_args([]).tui is False
    actions = [a for a in parser._actions if a.dest == "tui"]
    assert len(actions) == 1
    assert actions[0].option_strings == ["--tui"]
    help_text = parser.format_help()
    assert "--tui" in help_text
    assert "terminal UI" in help_text

    assert parser.parse_args(["-T"]).trailing_space is False
    args = parser.parse_args(["--tui", "-T"])
    assert args.tui is True
    assert args.trailing_space is False


def test_one_shot_precedence_l_list_L_edit_config_over_tui(monkeypatch):
    calls: list[str] = []

    def make(name, code):
        def fn(*args, **kwargs):
            calls.append(name)
            return code

        return fn

    monkeypatch.setattr(cli, "_list_devices", make("list_devices", 11))
    monkeypatch.setattr(cli, "_list_models", make("list_models", 12))
    monkeypatch.setattr(cli, "_edit_config", make("edit_config", 13))
    monkeypatch.setattr(cli, "_tui_config", make("tui_config", 14))

    rc, _out, _err = run_cli(monkeypatch, ["--tui", "-l"])
    assert rc == 11 and calls == ["list_devices"]
    calls.clear()
    rc, _out, _err = run_cli(monkeypatch, ["--tui", "-L"])
    assert rc == 12 and calls == ["list_models"]
    calls.clear()
    rc, _out, _err = run_cli(monkeypatch, ["--tui", "-C"])
    assert rc == 13 and calls == ["edit_config"]
    calls.clear()
    rc, _out, _err = run_cli(monkeypatch, ["--tui"])
    assert rc == 14 and calls == ["tui_config"]


def test_tui_short_circuits_before_lock_load_and_app(monkeypatch):
    from speakinput import tui as tui_mod

    captured = {}

    def fake_run_tui(target, seed):
        captured["target"] = target
        captured["seed"] = seed
        return 0

    monkeypatch.setattr(tui_mod, "run_tui", fake_run_tui)

    def explode(*args, **kwargs):
        raise AssertionError("not reached by --tui")

    monkeypatch.setattr(cli, "acquire_instance_lock", explode)
    monkeypatch.setattr(cli, "load_config", explode)
    monkeypatch.setattr(cli, "App", explode)
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "--engine", "apple", "-m", "small"]
    )
    assert rc == 0
    assert err == ""
    assert captured["target"] is None
    assert callable(captured["seed"])
    assert captured["seed"] is cli._seed_example


def test_tui_ignores_save_config_flag(monkeypatch, tmp_path):
    from speakinput import tui as tui_mod

    captured = {}

    def fake_run_tui(target, seed):
        captured["target"] = target
        return 0

    monkeypatch.setattr(tui_mod, "run_tui", fake_run_tui)

    def explode(*args, **kwargs):
        raise AssertionError("save_config must not run with --tui")

    monkeypatch.setattr(cli, "save_config", explode)
    target = tmp_path / "newdir" / "config.toml"
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "--save-config", "-c", str(target)]
    )
    assert rc == 0
    assert captured["target"] == target
    assert not target.exists()
    assert not target.parent.exists()


@pytest.mark.parametrize("code", [0, 1, 130])
def test_tui_returns_run_tui_exit_code_unchanged(monkeypatch, code):
    from speakinput import tui as tui_mod

    monkeypatch.setattr(
        tui_mod, "run_tui", lambda target, seed: code
    )
    rc, _out, _err = run_cli(monkeypatch, ["--tui"])
    assert rc == code


def test_tui_passes_relative_config_path_to_run_tui(monkeypatch):
    from speakinput import tui as tui_mod

    captured = {}

    def fake_run_tui(target, seed):
        captured["target"] = target
        return 0

    monkeypatch.setattr(tui_mod, "run_tui", fake_run_tui)
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", "rel.toml"]
    )
    assert rc == 0
    assert captured["target"] == Path("rel.toml")


def test_tui_expands_home_in_target(monkeypatch, tmp_path):
    home = tmp_path / "home"
    nested = home / "nested" / "config.toml"
    nested.parent.mkdir(parents=True)
    nested.write_text(_valid_text(), encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store, nested))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", "~/nested/config.toml"]
    )
    assert rc == 0
    assert store["called"] is True
    assert store["editor"].path == nested


# --- T-0040: TTY guard ----------------------------------------------------


def _import_attempts_module(
    attempts: list[tuple[str, tuple[str, ...]]], module: str
) -> bool:
    parent, _, leaf = module.rpartition(".")
    for name, fromlist in attempts:
        if name == module or name.startswith(module + "."):
            return True
        if parent and name == parent and leaf in fromlist:
            return True
    return False


@pytest.mark.parametrize(
    "stdin_tty,stdout_tty",
    [(False, True), (True, False), (False, False)],
)
def test_tui_non_tty_prints_error_creates_nothing_and_imports_no_curses(
    monkeypatch, tmp_path, stdin_tty, stdout_tty
):
    seen_imports: list[tuple[str, tuple[str, ...]]] = []
    real_import = builtins.__import__

    def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
        seen_imports.append((name, tuple(fromlist or ())))
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", recording_import)
    target = tmp_path / "newdir" / "config.toml"
    rc, _out, err = run_cli(
        monkeypatch,
        ["--tui", "-c", str(target)],
        stdin_tty=stdin_tty,
        stdout_tty=stdout_tty,
    )
    assert rc == 1
    assert "needs an interactive terminal" in err
    assert "-C" in err
    assert not target.exists()
    assert not target.parent.exists()
    for module in ("curses", "tomlkit", "speakinput.tui"):
        assert not _import_attempts_module(seen_imports, module), (
            module,
            seen_imports,
        )


def test_tui_non_tty_guard_runs_in_fresh_process_without_importing_tui(
    tmp_path,
):
    target = tmp_path / "newdir" / "config.toml"
    script = (
        "import sys\n"
        "import speakinput.cli as cli\n"
        "real_out = sys.stdout\n"
        "class S:\n"
        "    def __init__(self, tty): self._tty = tty\n"
        "    def isatty(self): return self._tty\n"
        "    def write(self, text): return len(text)\n"
        "    def flush(self): pass\n"
        "sys.stdin = S(False); sys.stdout = S(False); sys.stderr = S(False)\n"
        "rc = cli.main(['--tui', '-c', sys.argv[1]])\n"
        "from pathlib import Path\n"
        "real_out.write(f'{rc} {\"speakinput.tui\" in sys.modules} "
        "{\"curses\" in sys.modules} {\"tomlkit\" in sys.modules} "
        "{Path(sys.argv[1]).parent.exists()}\\n')\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script, str(target)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "1 False False False False"
    assert not target.exists()
    assert not target.parent.exists()


# --- T-0041: module, TERM and terminal-init guards ------------------------


def test_tui_missing_curses_prints_error_and_creates_nothing(
    monkeypatch, tmp_path
):
    real_import = builtins.__import__

    def block_curses(name, *args, **kwargs):
        if name == "curses":
            raise ImportError("curses unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_curses)
    monkeypatch.setenv("TERM", "xterm-256color")
    target = tmp_path / "guarded" / "config.toml"
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 1
    assert "curses" in err and "-C" in err
    assert not target.exists()
    assert not target.parent.exists()


def test_tui_missing_tomlkit_prints_error_and_creates_nothing(
    monkeypatch, tmp_path
):
    _install_fake_curses(monkeypatch)
    real_import = builtins.__import__

    def block_tomlkit(name, *args, **kwargs):
        if name == "tomlkit":
            raise ImportError("tomlkit unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_tomlkit)
    monkeypatch.setenv("TERM", "xterm-256color")
    target = tmp_path / "guarded" / "config.toml"
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 1
    assert "tomlkit" in err and "-C" in err
    assert not target.exists()
    assert not target.parent.exists()


@pytest.mark.parametrize("term", [None, "dumb"])
def test_tui_bad_term_prints_terminal_error_before_path_touch(
    monkeypatch, tmp_path, term
):
    _install_fake_curses(monkeypatch)
    if term is None:
        monkeypatch.delenv("TERM", raising=False)
    else:
        monkeypatch.setenv("TERM", term)
    target = tmp_path / "guarded" / "config.toml"
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 1
    assert "terminal" in err and "-C" in err
    assert not target.exists()
    assert not target.parent.exists()


@pytest.mark.parametrize("endwin_raises", [False, True])
def test_tui_terminal_init_error_endwin_best_effort(
    monkeypatch, tmp_path, endwin_raises
):
    target = tmp_path / "config.toml"
    target.write_text(_valid_text(), encoding="utf-8")
    before = target.read_bytes()
    screen = FakeScreen()
    fake = make_fake_curses(screen, endwin_raises=endwin_raises)

    def failing_initscr():
        raise fake.error("init failed")

    fake.initscr = failing_initscr

    def fail_wrapper(func, *args):
        fake.initscr()

    fake.wrapper = fail_wrapper
    monkeypatch.setitem(sys.modules, "curses", fake)
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, err = run_cli(
        monkeypatch,
        ["--tui", "-c", str(target)],
    )
    assert rc == 1
    assert "cannot initialise terminal" in err
    assert "init failed" in err
    assert "-C/--edit-config" in err
    assert target.read_bytes() == before
    assert "endwin" in [name for name, _a, _k in fake.calls]


# --- T-0042: seeding, missing example and seed failure --------------------


def test_tui_seeds_missing_target_from_example_before_view(
    monkeypatch, tmp_path
):
    target = tmp_path / "a" / "b" / "config.toml"
    assert not target.parent.exists()
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store, target))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 0
    assert store["called"] is True
    assert store["bytes"] == example_path().read_bytes()
    assert target.exists()
    assert target.read_bytes() == example_path().read_bytes()
    assert store["editor"].path == target
    assert store["editor"].file_present is True


def test_tui_without_bundled_example_opens_defaults_and_first_save_creates_file(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(cli, "_example_config_path", lambda: None)
    target = tmp_path / "new" / "config.toml"
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 0
    assert store["called"] is True
    editor = store["editor"]
    assert editor.file_present is False
    assert editor.config == Config()
    assert not target.exists()

    outcome = editor.save()
    assert outcome.kind is tui.SaveKind.SAVED
    assert target.exists()
    assert Config.from_toml(target) == Config()


def test_tui_seed_that_copies_nothing_opens_defaults_without_file(
    monkeypatch, tmp_path
):
    target = tmp_path / "new" / "config.toml"
    monkeypatch.setattr(cli, "_seed_example", lambda path: None)
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 0
    assert store["called"] is True
    assert store["editor"].file_present is False
    assert store["editor"].config == Config()
    assert not target.exists()


def test_tui_no_config_flag_uses_default_config_path(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_config"))
    monkeypatch.setattr(cli, "_example_config_path", lambda: None)
    expected = default_config_path().expanduser()
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(monkeypatch, ["--tui"])
    assert rc == 0
    assert store["called"] is True
    assert store["editor"].path == expected


def test_tui_seed_oserror_prints_config_error_and_never_enters_view(
    monkeypatch, tmp_path
):
    target = tmp_path / "new" / "config.toml"
    store: dict = {}

    def failing_seed(path):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "_seed_example", failing_seed)
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 1
    assert "config error: cannot create" in err
    assert str(target) in err
    assert "use -C/--edit-config to edit the file in $EDITOR" in err
    assert "called" not in store
    assert not target.exists()


# --- T-0043: load errors and typed-load rejections via the CLI ------------


BAD_FILES = [
    ("syntax", b"[audio]\nbroken = \n"),
    ("unknown-audio", b"[audio]\nunknown_audio_key = 1\n"),
    ("unknown-inject", b"[inject]\nunknown_inject_key = 1\n"),
    ("unknown-transcribe", b"[transcribe]\nunknown_transcribe_key = 1\n"),
    ("unknown-recovery", b"[recovery]\nunknown_recovery_key = 1\n"),
    ("bad-utf8", b"\xff\xfe\x00"),
    ("bom", b"\xef\xbb\xbf[audio]\n"),
    ("beam-size-string", b'[profile.primary]\nbeam_size = "x"\n'),
    ("sample-rate-string", b'[audio]\nsample_rate = "x"\n'),
    ("pause-media-int", b"[audio]\npause_media = 1\n"),
    ("device-string", b'[audio]\ndevice = "2"\n'),
    ("model-list", b"[profile.primary]\nmodel = []\n"),
    ("use-gpu-maybe", b'[transcribe]\nuse_gpu = "maybe"\n'),
    ("silence-nan", b"[audio]\nsilence_threshold = nan\n"),
]


@pytest.mark.parametrize(
    "payload", [payload for _name, payload in BAD_FILES],
    ids=[name for name, _payload in BAD_FILES],
)
def test_tui_bad_file_prints_config_error_without_entering_curses(
    monkeypatch, tmp_path, payload
):
    target = tmp_path / "config.toml"
    target.write_bytes(payload)
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 1
    assert "config error:" in err
    assert "use -C/--edit-config to edit the file in $EDITOR" in err
    assert "called" not in store
    assert target.read_bytes() == payload


def test_tui_unreadable_config_prints_config_error(monkeypatch, tmp_path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores file permission bits")
    target = tmp_path / "config.toml"
    payload = _valid_text().encode("utf-8")
    target.write_bytes(payload)
    os.chmod(target, 0)
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    try:
        rc, _out, err = run_cli(
            monkeypatch, ["--tui", "-c", str(target)]
        )
    finally:
        os.chmod(target, 0o600)
    assert rc == 1
    assert "config error:" in err
    assert "use -C/--edit-config to edit the file in $EDITOR" in err
    assert "called" not in store
    assert target.read_bytes() == payload


def test_tui_unknown_profile_and_top_level_table_preserved(
    monkeypatch, tmp_path
):
    original = """[profile.primary]
key = "alt_r"
model = "small"
language = "auto"
beam_size = 1
zh_conversion = "traditional"
initial_prompt = ""
unknown_profile_key = "keep"

[unknown_table]
foo = 1
"""
    target = tmp_path / "config.toml"
    target.write_text(original, encoding="utf-8")
    store: dict = {}
    _install_fake_curses(monkeypatch, _capture_wrapper(store))
    monkeypatch.setenv("TERM", "xterm-256color")
    rc, _out, _err = run_cli(
        monkeypatch, ["--tui", "-c", str(target)]
    )
    assert rc == 0
    editor = store["editor"]
    editor.set_value("profile.primary.beam_size", 2)
    assert editor.save().kind is tui.SaveKind.SAVED
    out = target.read_text(encoding="utf-8")
    assert 'unknown_profile_key = "keep"' in out
    assert "[unknown_table]" in out
    assert "foo = 1" in out


# --- T-0045: non-interference, shims and lock independence ----------------


def test_cli_app_and_list_input_devices_shims_resolve(monkeypatch):
    assert callable(cli.App)
    assert callable(cli.list_input_devices)
    recorded: dict = {}

    class FakeApp:
        def __init__(self, *args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs

    fake_app = types.ModuleType("speakinput.app")
    fake_app.App = FakeApp
    fake_audio = types.ModuleType("speakinput.audio")
    fake_audio.list_input_devices = lambda: [{"index": 3}]
    monkeypatch.setitem(sys.modules, "speakinput.app", fake_app)
    monkeypatch.setitem(sys.modules, "speakinput.audio", fake_audio)

    instance = cli.App("cfg", dry_run=True)
    assert isinstance(instance, FakeApp)
    assert recorded["args"] == ("cfg",)
    assert recorded["kwargs"] == {"dry_run": True}
    assert cli.list_input_devices() == [{"index": 3}]

    patched = object()
    monkeypatch.setattr(cli, "App", lambda *a, **k: patched)
    assert cli.App() is patched
    monkeypatch.setattr(cli, "list_input_devices", lambda: "devices")
    assert cli.list_input_devices() == "devices"


def test_tui_works_while_another_process_holds_the_lock(
    monkeypatch, tmp_path
):
    env = os.environ.copy()
    home = tmp_path / "home"
    runtime = tmp_path / "runtime"
    home.mkdir()
    runtime.mkdir()
    env.update(
        {
            "HOME": str(home),
            "XDG_RUNTIME_DIR": str(runtime),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg_config"),
            "XDG_CACHE_HOME": str(tmp_path / "xdg_cache"),
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    for key, value in env.items():
        if key in (
            "HOME",
            "XDG_RUNTIME_DIR",
            "XDG_CONFIG_HOME",
            "XDG_CACHE_HOME",
            "PYTHONPATH",
            "PYTHONDONTWRITEBYTECODE",
        ):
            monkeypatch.setenv(key, value)
    target = tmp_path / "config.toml"
    target.write_text(example_text(), encoding="utf-8")

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from speakinput.singleinstance import acquire; import time; "
            "acquire(); print('locked', flush=True); time.sleep(60)",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = holder.stdout.readline()
        assert line.strip() == "locked"
        from speakinput import tui as tui_mod

        captured = {}

        def fake_run_tui(target_arg, seed):
            captured["target"] = target_arg
            return 0

        monkeypatch.setattr(tui_mod, "run_tui", fake_run_tui)
        rc, _out, _err = run_cli(
            monkeypatch, ["--tui", "-c", str(target)]
        )
        assert rc == 0
        assert captured["target"] == target
        assert holder.poll() is None
    finally:
        holder.terminate()
        try:
            holder.wait(timeout=5)
        except subprocess.TimeoutExpired:
            holder.kill()
            holder.wait(timeout=5)


AUDIT_SCRIPT = r'''
import builtins, json, os, socket, subprocess, sys, types
from pathlib import Path

real_stdout = sys.stdout

FORBIDDEN = (
    "pywhispercpp", "sherpa_onnx", "faster_whisper", "sounddevice",
    "pynput", "evdev", "pyperclip", "opencc", "numpy",
    "speakinput.app", "speakinput.transcriber", "speakinput.audio",
    "speakinput.injector", "speakinput.silence", "speakinput.hotkey",
    "speakinput.media",
)
seen_imports = []
real_import = builtins.__import__

def hook(name, globals=None, locals=None, fromlist=(), level=0):
    if name in FORBIDDEN or any(
        name == f or name.startswith(f + ".") for f in FORBIDDEN
    ):
        seen_imports.append(name)
        raise ImportError("forbidden import " + name)
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = hook
result = {"ok": False}
try:
    import speakinput.cli as cli
    result["cli_imported"] = True

    class Stream:
        def __init__(self, tty):
            self._tty = tty
        def isatty(self):
            return self._tty
        def write(self, text):
            return len(text)
        def flush(self):
            pass

    keys = ["j", "j", "j", "\n", "\x15", "2", "\n", "s", "q"]

    class Screen:
        def __init__(self):
            self.h = 24
            self.w = 80
            self.keys = list(keys)
        def getmaxyx(self):
            return (self.h, self.w)
        def erase(self):
            pass
        def addstr(self, y, x, text, attr=0):
            pass
        def refresh(self):
            pass
        def move(self, y, x):
            pass
        def get_wch(self):
            return self.keys.pop(0)
        def keypad(self, flag):
            pass

    screen = Screen()
    curses_mod = types.ModuleType("curses")

    class CursesError(Exception):
        pass

    curses_mod.error = CursesError
    curses_mod.A_NORMAL = 0
    curses_mod.A_BOLD = 1 << 21
    curses_mod.A_REVERSE = 1 << 18
    curses_mod.A_UNDERLINE = 1 << 17
    def noop(*a, **k):
        pass
    for name in (
        "set_escdelay", "raw", "noecho", "noraw", "echo", "curs_set",
        "endwin",
    ):
        setattr(curses_mod, name, noop)
    def wrapper(func, editor):
        try:
            return func(screen, editor)
        finally:
            curses_mod.endwin()
    curses_mod.wrapper = wrapper
    sys.modules["curses"] = curses_mod
    sys.stdin = Stream(True)
    sys.stdout = Stream(True)
    sys.stderr = Stream(False)

    def boom(*a, **k):
        raise AssertionError("forbidden side effect")

    socket.socket = boom
    subprocess.Popen = boom
    cli.acquire_instance_lock = boom

    import speakinput.config as config_mod
    target = Path(os.environ["AUDIT_TARGET"])
    replace_seen = {"temp_count": None, "during": None}
    real_replace = config_mod.os.replace

    def watch_replace(src, dst):
        entries = sorted(p.name for p in target.parent.iterdir())
        replace_seen["during"] = entries
        replace_seen["temp_count"] = len(
            [n for n in entries if n != target.name]
        )
        return real_replace(src, dst)

    config_mod.os.replace = watch_replace
    rc = cli.main(["--tui", "--config", str(target)])
    result["rc"] = rc
    result["replace_seen"] = replace_seen
    result["target_exists"] = target.exists()
    import tomllib
    if target.exists():
        data = tomllib.loads(target.read_text())
        result["target_beam"] = data["profile"]["primary"]["beam_size"]
    result["ok"] = True
except BaseException as exc:
    result["error"] = repr(exc)
finally:
    builtins.__import__ = real_import
    result["seen_imports"] = seen_imports
    result["loaded_forbidden"] = [
        name for name in FORBIDDEN if name in sys.modules
    ]
    target_path = Path(os.environ["AUDIT_TARGET"])
    result["final_target_exists"] = target_path.exists()
    real_stdout.write("AUDIT_JSON=" + json.dumps(result) + "\n")
    real_stdout.flush()
'''


def test_tui_non_interference_audit_from_cli_main(tmp_path):
    workspace = tmp_path / "audit"
    home = workspace / "home"
    cache = workspace / "cache"
    runtime = workspace / "runtime"
    cwd = workspace / "cwd"
    target_dir = workspace / "target"
    for directory in (home, cache, runtime, cwd, target_dir):
        directory.mkdir(parents=True)
    target = target_dir / "config.toml"
    repo_src = Path(__file__).resolve().parent.parent / "src"
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(cache),
            "XDG_RUNTIME_DIR": str(runtime),
            "XDG_DATA_HOME": str(workspace / "data"),
            "AUDIT_TARGET": str(target),
            "TERM": "xterm-256color",
            "PYTHONPATH": str(repo_src),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )

    def snapshot() -> dict[str, bytes]:
        files = {}
        for path in workspace.rglob("*"):
            if path.is_file():
                files[str(path.relative_to(workspace))] = path.read_bytes()
        return files

    before = snapshot()
    proc = subprocess.run(
        [sys.executable, "-c", AUDIT_SCRIPT],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    line = next(
        line
        for line in proc.stdout.splitlines()
        if line.startswith("AUDIT_JSON=")
    )
    result = json.loads(line[len("AUDIT_JSON=") :])
    assert result["ok"] is True, result.get("error")
    assert result["rc"] == 0
    assert result["cli_imported"] is True
    assert result["seen_imports"] == []
    assert result["loaded_forbidden"] == []
    assert result["replace_seen"]["temp_count"] == 1
    assert target.name in result["replace_seen"]["during"]
    assert result["target_beam"] == 2
    assert result["final_target_exists"] is True

    after = snapshot()
    changed = {
        name
        for name in set(before) | set(after)
        if before.get(name) != after.get(name)
    }
    assert changed == {"target/config.toml"}
    assert [p.name for p in target_dir.iterdir()] == ["config.toml"]
    assert not any(p.name.startswith(".") for p in target_dir.iterdir())
