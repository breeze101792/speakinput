# config-tui — `speakinput --tui` config editor

Screen spec for the curses editor that edits `config.toml` and exits. Tokens
(colour roles, attributes, glyphs, grid, states) live in
[guidelines.md](guidelines.md); this file uses them and adds nothing new.
State boards: [parts/config-tui.html](parts/config-tui.html) (dark and
light) and [mockup/config-tui.html](mockup/config-tui.html). Board numbers
`01`–`12` below refer to those boards.

All strings in code fences are exact, including spaces and prefixes. The
TUI is ASCII only and draws on the terminal's default colours.

## 1. Entry, startup and exit

### 1.1 Flag

`--tui` is a store-true flag with no short form.

```python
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
```

`--help` renders it as:

```
  --tui                 Open a terminal UI to edit the config file and exit.
                        Uses --config if given, otherwise
                        /home/<user>/.config/speakinput/config.toml. Seeds
                        the file from config.example.toml if it doesn't
                        exist yet. Needs an interactive terminal.
```

`--tui` is a one-shot file action like `-C`:

- It is handled in `main()` right after the `if args.edit_config:` branch
  (so `-C` wins if both are given) and before the single-instance lock and
  `load_config`.
- It does not acquire the single-instance lock, does not start the app,
  does not load a speech model and does not touch the network.
- Other flags (`--engine`, `-m`, `-g`, `--save-config`, …) are ignored.

### 1.2 Startup sequence and non-interactive failures

All non-interactive diagnostics go to stderr and exit `1`. The suggestion
line is shared by every failure:

```
use -C/--edit-config to edit the file in $EDITOR
```

1. **Not a TTY** — `not (sys.stdin.isatty() and sys.stdout.isatty())`:

   ```
   error: --tui needs an interactive terminal; use -C/--edit-config to edit the file in $EDITOR
   ```

2. **Terminal capability check** — `TERM` unset or `dumb`, checked before
   the target path is touched (no directory or file created):

   ```
   error: --tui needs a working terminal (TERM is unset or dumb); use -C/--edit-config to edit the file in $EDITOR
   ```

   **`curses` missing** — `import curses` raises `ImportError` (Windows,
   stripped Python). The import happens after the TTY check:

   ```
   error: --tui is not available: the curses module is missing on this platform; use -C/--edit-config to edit the file in $EDITOR
   ```

   **`tomlkit` missing** — `import tomlkit` raises `ImportError` (broken
   install). Checked at the same point, before the target path is touched:

   ```
   error: --tui is not available: the tomlkit module is missing; reinstall speakinput; use -C/--edit-config to edit the file in $EDITOR
   ```

3. **Target path** — `args.config` if given, else `default_config_path()`,
   then `expanduser()`.

4. **Missing file** — copy the bundled `config.example.toml` to the target
   first (same lookup as `-C`: package-relative, then CWD). If the copy
   fails:

   ```
   config error: cannot create <path>: <reason>
   use -C/--edit-config to edit the file in $EDITOR
   ```

   If no example file is bundled, open the editor on the built-in defaults
   without creating a file; the file is created on the first save.

5. **Parse, type or BOM error** — the file starts with a UTF-8 BOM, the
   TOML does not parse, `Config.from_dict` rejects a key, or a field fails
   the typed-load check (e.g. `beam_size = "x"`, `sample_rate = "x"`, a
   non-finite float, `model = []`). Print the message and exit without
   entering curses:

   ```
   config error: <msg>
   use -C/--edit-config to edit the file in $EDITOR
   ```

6. **Parses, but fails `Config.validate()`** — the editor opens on the
   parsed draft with the error visible:
   - the mapped field is selected (config-tui.md §7.2),
   - the desc-pane error block shows `! <validate message>`,
   - the status row shows `! invalid config - fix the highlighted field, then save`,
   - pressing `s` re-validates and refuses until the error is gone.

   Changing any field re-runs validation silently: the error clears as
   soon as the config validates, and the text is refreshed otherwise,
   without moving the selection.

### 1.3 Exit

| Exit | Meaning |
|---|---|
| `0` | quit normally, or confirmed discard of unsaved changes |
| `130` | `Ctrl-C` (immediate, discards unsaved edits silently, no dialog) |
| `1` | a §1.2 startup failure |

The terminal is always restored (`endwin`) in a `finally` block; `Ctrl-C`
never prints a traceback. Keys `q` and `Esc` quit from normal mode: with
unsaved changes they open the confirm-discard dialog (§6.2), otherwise
they exit `0`.

## 2. Screen layout

### 2.1 Regions and row budget

```
 row  0        header        " * speakinput config" ... config path, right-aligned
 row  1        tabs           1 Primary  2 Secondary  3 Audio  4 Inject  5 Transcribe  6 Recovery
 rows 2..16    field list    "  key                               alt_r"
                              "> model                             small"
                              ... (one field per row)
 row 17        rule          80 "-" characters
 rows 18..21   desc pane     description / facts / error block
 row 22        status        standing or transient message
 row 23        footer         Up/Down move  Left/Right change  Enter open/edit  Tab section  s save  q quit
```

Fixed regions: header (1 row), tabs (1 row), rule (1 row), desc pane
(`D` rows), status (1 row), footer (1 row). The field list gets the rest.

| H | D | Field rows `H − 5 − D` | Rule row | Desc rows | Status | Footer |
|---|---|---|---|---|---|---|
| H ≥ 22 | 4 | H − 9 | 2 + field rows | rule + 1 … rule + D | H − 2 | H − 1 |
| 17 ≤ H ≤ 21 | 3 | H − 8 | | | | |
| 13 ≤ H ≤ 16 | 2 | H − 7 | | | | |
| 10 ≤ H ≤ 12 | 1 | H − 6 | | | | |

Concrete: **80×24** → 15 field rows (2–16), rule 17, desc 18–21, status
22, footer 23. **80×10** → 4 field rows (2–5), rule 6, desc 7, status 8,
footer 9. **60×10** → same rows, narrow columns (board 10).

Horizontal bands (guidelines.md §6.1):

| Band | W ≥ 72 | 60 ≤ W < 72 |
|---|---|---|
| Gutter (cursor / disabled marker, then space) | cols 0–1 | cols 0–1 |
| Field label | cols 2–33 (32) | cols 2–27 (26) |
| Gap | cols 34–35 | cols 28–29 |
| Value | cols 36–78 (43) | cols 30..W−2 (29 at W = 60) |
| Right margin (`^` / `v`) | col 79 | col W−1 |

A label longer than the label column is cut to the column width with `..`
as its last two cells (only `listener_restart_min_interval_s` can trigger
this, at W < 72).

### 2.2 Header (row 0)

- Col 0: blank. Col 1: `*` in `strong` when the draft differs from the
  loaded/saved config, else blank. Col 2: blank. Cols 3–19: `speakinput
  config` in `strong` (17 cells). The left block always ends at col 19 and
  at least one blank cell separates it from the path.
- Config path: the resolved target path with a leading home directory
  replaced by `~`, right-aligned to end at col W−2, in `base`. Budget
  `N = W − 22` cells (58 at W = 80, 38 at W = 60).
- Fitting rule for any displayed path of budget `N`: if the home-shortened
  path is longer than `N`, show the longest tail of complete path
  components that fits when prefixed with `.../` (`~/Library/Application
  Support/speakinput/config.toml` → `.../speakinput/config.toml` at N = 32).
  If even `.../<basename>` does not fit, show `...` followed by the last
  `N − 3` characters of the path.

### 2.3 Tabs (row 1)

- Order and labels: full (`1 Primary`, `2 Secondary`, `3 Audio`,
  `4 Inject`, `5 Transcribe`, `6 Recovery`) at W ≥ 70; compact (`1 Prim`,
  `2 Sec`, `3 Audio`, `4 Inject`, `5 Transc`, `6 Recov`) at 60 ≤ W < 70.
- Layout: one leading blank at col 0, tokens separated by exactly 2
  spaces, starting at col 1. Full total 68 cells; compact 52.
- Active tab: its whole token (number included) in `selected` (reverse +
  bold). Inactive tabs: `base`. Tabs have no other states and no dirty
  markers.

### 2.4 Field list

One field per row, no blank rows. Each row is exactly:

```
cols: 0        1  2 … 2+LW-1         gap 2     VCOL … W-2          W-1
      gutter  sp  label (LW cells)   spaces    value (VW cells)    margin
```

with `LW` = 32 / 26 and `VCOL` = 2 + LW + 2 as in §2.1.

Row states (guidelines.md §7). Let `lbl` be the label padded to `LW` with
spaces and `val` the formatted value (§5.1) padded to `VW`:

| State | Cells |
|---|---|
| normal | col 0 blank, col 2.. `lbl` base, `val` base at `VCOL` |
| focused | `"> " + lbl + "  " + val + " "` — exactly W cells, all in `selected` |
| editing | col 0 `>` in `strong`; `lbl` in `strong`; value area drawn by the editor (§5.6) — the `selected` bar is **not** used |
| disabled | col 0 `-`, `lbl` base, `val` base (retained draft) |
| invalid (not focused) | col 0 blank, `lbl` base, `VCOL..VCOL+1` = `! ` in `danger`, value text from `VCOL+2` in `base` |
| invalid + focused | the focused bar text is `"> " + lbl + "  " + "! " + value + " "` (no colour inside the bar) |

- Focused means the single selected row; there is at most one per screen.
- Disabled rows are skipped by Up/Down, ignored by Left/Right/Enter/Space.
- **Invalid** on a row means the draft value fails validation: either a
  stored value from a hand-edited file that is outside the widget's
  allowed set/range, or a field that carries the active validation error
  (§7.2). A local editor refusal (§5.4) does not mark the row.

Scrolling: the field list shows `field rows` consecutive fields. The
focused field is always inside the window; the window moves the minimum
number of rows needed. If rows are hidden above, `^` is drawn in `strong`
at col W−1 of the first visible field row; if rows are hidden below, `v`
at col W−1 of the last visible field row. With at most 9 fields per
section, no scroll arrows appear at 80×24.

### 2.5 Description pane

`D` rows at rows `rule + 1 … rule + D`, starting at col 0, wrapped at
`W − 2` cells, right margin blank. The pane always describes the focused
field (during editing: the field being edited). Three content blocks:

1. **Description** — the field's one-line help from §4 (`base`). Every
   help line is ≤ 76 characters, so it occupies exactly one row at W = 80
   and may wrap to two at narrower widths.
2. **Facts** — one derived line (`base`):
   - picker: `default: <default>  values: <v1> | <v2> | …` in option
     order (§4 gives the order); for `model` with `engine = apple`:
     `default: small  values: ignored (apple)`;
   - bool: `default: on` or `default: off`;
   - int / float: `default: <d>  range: <min>..<max>`;
   - optional int (`device`): `default: (system default)  range: 0..64 or empty`;
   - text (`initial_prompt`): `default: built-in vocabulary prompt (901 chars)  empty disables the prompt`.
   - `enabled`: `default: off`.
   - The two parts are separated by two spaces.
3. **Error block** — present while an error is active for the screen (a
   validation error, or the local refusal of the editor being used):
   `! <message>` in `danger`, wrapped at `W − 2` with a 2-space hanging
   indent on continuation rows.

Allocation of the `D` rows, top to bottom (description, then facts, then
error block at the bottom):

```
if error:
    e = wrap("! " + error, W-2, hang=2)
    e_rows   = 1 if D == 1 else min(len(e), D-1)
    d_budget = D - e_rows
else:
    e = []; e_rows = 0; d_budget = D
d = wrap(description, W-2)
d_take = min(len(d), d_budget)          # last shown row ends ".." if len(d) > d_take
f_budget = d_budget - d_take
f = wrap(facts, W-2)
f_take = min(len(f), f_budget)          # last shown row ends ".." if len(f) > f_take
render: d[:d_take], then f[:f_take], then e[:e_rows]  (error rows: prefix "! " in danger, all cells danger)
```

- `D = 1`: an active error replaces the pane; otherwise the description's
  first wrapped row is shown.
- When the focused field is disabled (Secondary off), the pane describes
  the `enabled` row.
- During editing the pane keeps the field's description and facts; the
  error block shows the editor's local refusal, if any, and otherwise the
  stored validation error.

### 2.6 Status row (row H−2)

One line; col 1 carries the prefix glyph, text starts at col 3 (info
messages start at col 1). The complete set of messages is in §7.4. Only
one message shows at a time. The status row is never covered by a popup.

### 2.7 Footer (row H−1)

Context hints for the current mode, from col 0; key names in `strong`,
action words in `base`, 2-space gaps. Exact strings:

| Mode | When | Footer text | Cells |
|---|---|---|---|
| normal, full | normal mode, W ≥ 78 | ` Up/Down move  Left/Right change  Enter open/edit  Tab section  s save  q quit` | 78 |
| normal, compact | normal mode, 60 ≤ W < 78 | ` ^v move  <> change  Enter open  Tab sect  s save  q quit` | 57 |
| picker | picker popup open | ` Up/Down choose  PgUp/PgDn page  Enter accept  Esc cancel` | 57 |
| edit | text or number editing | ` Enter accept  Esc cancel  Left/Right cursor  Ctrl-U clear` | 58 |
| dialog | confirm-discard dialog | ` y discard and quit   n / Esc keep editing` | 42 |

### 2.8 Popup layer

Picker popup (§6.1) and confirm-discard dialog (§6.2) draw on top of the
header, tabs, field list, rule and desc pane; the status row and the
footer stay visible. While a popup is open the footer shows the matching
mode row above. The background keeps its state (focus bar, header `*`).

## 3. Sections and tabs

| # | Tab (full / compact) | TOML table | Fields | Board |
|---|---|---|---|---|
| 1 | `1 Primary` / `1 Prim` | `[profile.primary]` (always present) | 6 | 02, 06, 07 |
| 2 | `2 Secondary` / `2 Sec` | `[profile.secondary]` (optional) | `enabled` + 6 | 09 |
| 3 | `3 Audio` / `3 Audio` | `[audio]` | 9 | — |
| 4 | `4 Inject` / `4 Inject` | `[inject]` | 3 | 03 |
| 5 | `5 Transcribe` / `5 Transc` | `[transcribe]` | 4 | 01 |
| 6 | `6 Recovery` / `6 Recov` | `[recovery]` | 9 | 10 |

- `Tab` moves to the next section, `Shift-Tab` (`KEY_BTAB`) to the
  previous; both wrap (6 → 1, 1 → 6). Digits `1`–`6` jump directly.
- Each section remembers its focused field index for the session; a
  section visited for the first time focuses its first field (row 0).
- Switching sections never alters the draft; the status message resets
  to the standing status (§7.4).
- The Secondary tab always lists `enabled` first. While it is off, the six
  profile rows below it are disabled (§5.8).

## 4. Field reference

Widget kinds: `picker` (choose from a fixed list), `bool`, `int` (integer
with range), `float` (float with range), `int?` (optional integer), `text`
(single-line free text). Ranges are the **widget bounds**: the editor
refuses values outside them, and a loaded value outside them shows as
invalid until fixed. All bounds are within what `Config.validate()`
accepts.

### 4.1 Primary — `[profile.primary]`

| Label | Widget | Allowed / range | Default | One-line help (desc pane) |
|---|---|---|---|---|
| `key` | picker | alt_r, ctrl_r, cmd_r, shift_r, caps_lock, f12 | alt_r on macOS; ctrl_r on Linux/Windows | Hotkey held while speaking; release to type the transcript. |
| `model` | picker | `models_for(engine)` in catalog order; shown as `ignored (apple)` and not editable when engine = apple | small (whispercpp, faster_whisper); qwen3-asr-0.6b after switching to sherpa_onnx | Speech model; must be valid for the engine on the Transcribe tab. |
| `language` | picker | auto, en, zh, ja | auto | Spoken language; auto detects each utterance, explicit skips detection. |
| `beam_size` | int | 1..10 | 1 | Decoder beam width: 1 = greedy (fastest), 2-10 = beam search. |
| `zh_conversion` | picker | off, simplified, traditional | traditional | OpenCC conversion applied when the text contains Chinese characters. |
| `initial_prompt` | text | any text; empty allowed | built-in 901-character vocabulary prompt (`_EMBEDDED_PROMPT`); empty = prompt disabled | Vocabulary bias for the decoder; empty disables the prompt. |

### 4.2 Secondary — `[profile.secondary]` (optional)

| Label | Widget | Allowed / range | Default | One-line help |
|---|---|---|---|---|
| `enabled` | bool | on / off | off (table absent) | Add the secondary profile; off removes [profile.secondary] on save. |
| `key` | picker | same six keys as primary | cmd_r | Hotkey held while speaking; release to type the transcript. |
| `model` | picker | same rule as primary | small | Speech model; must be valid for the engine on the Transcribe tab. |
| `language` | picker | auto, en, zh, ja | zh | Spoken language; auto detects each utterance, explicit skips detection. |
| `beam_size` | int | 1..10 | 1 | Decoder beam width: 1 = greedy (fastest), 2-10 = beam search. |
| `zh_conversion` | picker | off, simplified, traditional | traditional | OpenCC conversion applied when the text contains Chinese characters. |
| `initial_prompt` | text | any text; empty allowed | built-in 901-character vocabulary prompt | Vocabulary bias for the decoder; empty disables the prompt. |

Turning `enabled` on for the first time fills the six rows from
`secondary_profile()`: cmd_r, small, zh, 1, traditional, the built-in
prompt. Turning it off keeps the rows as disabled draft values (so the
user can look at them and can toggle back without retyping) but removes
the whole `[profile.secondary]` table on save.

### 4.3 Audio — `[audio]`

| Label | Widget | Allowed / range | Default | One-line help |
|---|---|---|---|---|
| `device` | int? | 0..64; empty = system default | (system default) | Input device index (speakinput --list-devices); empty = system default. |
| `sample_rate` | int | 8000..192000 | 16000 | Input sample rate in Hz; whisper expects 16000. |
| `silence_threshold` | float | 0..1 | 0.005 | RMS silence floor; 0 disables the gates and watchdog. |
| `vad_noise_margin` | float | 1..20 | 2 | Speech gate: frame must exceed noise floor by this factor (2.0 = 6 dB). |
| `vad_min_speech_ms` | float | 0..5000 | 80 | Speech needed before transcribing, in ms; 0 accepts any frame. |
| `dead_mic_consecutive` | int | 0..100 | 3 | Warn after this many silent recordings in a row; 0 disables. |
| `auto_stop_seconds` | float | 0..600 | 0 | Auto-stop after this many silent seconds while held; 0 = release to stop. |
| `prev_clip_window_seconds` | float | 0..3600 | 30 | Reuse the last transcript as a prompt within this window; 0 disables. |
| `pause_media` | bool | on / off | on | Pause playing media while recording and resume on release. |

`vad_min_speech_ms` is stored as a float (`AudioConfig.vad_min_speech_ms:
float`), so it uses the float editor; `80` displays and saves as `80.0`.

### 4.4 Inject — `[inject]`

| Label | Widget | Allowed / range | Default | One-line help |
|---|---|---|---|---|
| `restore_clipboard_ms` | int | 0..5000 | 50 | Delay before restoring the clipboard (clipboard backends only). |
| `trailing_space` | bool | on / off | on | Append one space after each transcript; turn off for code editors. |
| `backend` | picker | auto, pynput, wtype, ydotool | auto | Output backend; auto picks one for the platform. |

### 4.5 Transcribe — `[transcribe]`

| Label | Widget | Allowed / range | Default | One-line help |
|---|---|---|---|---|
| `engine` | picker | whispercpp, faster_whisper, apple, sherpa_onnx | whispercpp | Engine for speech recognition; changing it may reset profile models. |
| `use_gpu` | picker (three-state) | auto, true, false (TOML `"auto"`, `true`, `false`) | auto | GPU acceleration: auto uses the GPU if the wheel has one. |
| `gpu_device` | int | 0..32 | 0 | GPU index when several GPUs are present. |
| `n_threads` | int | 0..256 | 0 | CPU threads for the CPU path; 0 = auto (min(4, cores)). |

### 4.6 Recovery — `[recovery]`

| Label | Widget | Allowed / range | Default | One-line help |
|---|---|---|---|---|
| `transcribe_retries` | int | 0..20 | 2 | Model reloads and retries when transcribe fails; 0 = no retry. |
| `transcribe_backoff_s` | float | 0..60 | 0.5 | Seconds to wait between transcribe retries; 0 = retry immediately. |
| `mic_failover_scan` | bool | on / off | on | Scan all input devices when the configured mic disappears. |
| `mic_open_retries` | int | 0..20 | 2 | Retries to open the audio stream before the error is shown. |
| `injector_fallback` | bool | on / off | on | Try the next backend in the chain when injection fails. |
| `listener_restart_min_interval_s` | float | 0..3600 | 60 | Listener dying again within this many s is fatal; 0 = always restart. |
| `transcribe_timeout_s` | float | 0..3600 | 30 | Abandon transcribe after this many seconds; 0 = no timeout. |
| `inject_timeout_s` | float | 0..3600 | 10 | Abandon inject after this many seconds; 0 = no timeout. |
| `busy_lock_timeout_s` | float | 0..3600 | 120 | Release a stuck busy lock after this many seconds; 0 = off. |

## 5. Widget behaviour and field states

### 5.1 Value formatting

| Widget | Displayed in the value column |
|---|---|
| bool | `[x]` for true, `[ ]` for false |
| picker | the option string (`small`, `auto`, `traditional`, …) |
| int | decimal digits, no sign, no padding |
| float | `repr(float(value))` with a trailing `.0` removed: `2.0` → `2`, `80.0` → `80`, `0.005` → `0.005`, `30.0` → `30` |
| int? | `(system default)` when None, else decimal digits |
| text | the value; if empty, `(empty)`; otherwise the first `VW − 2` characters followed by `..`; drawn through the sanitizer: `\n`, `\r` and `\t` in a loaded value are shown as the two characters `\n`, `\r`, `\t`, and any other non-ASCII or control character as `?` (the stored value is not changed) |
| model, engine = apple | `ignored (apple)`, never the stored model name |

Any value read from the file that is outside the widget's set or range is
shown **literally** (e.g. `huge`, `99`) with the `! ` invalid prefix
(§2.4) until it is corrected; the facts line is unchanged.

Dirty tracking: a field is dirty when its draft value differs from the
loaded/saved config; the config is dirty when the normalised draft
differs (secondary normalised to absent while `enabled` is off). Editing
a value back to the baseline clears dirty.

### 5.2 Picker

On the focused picker field (engine ≠ apple for `model`):

- `Left` / `h` and `Right` / `l` cycle the value through the option list
  with wrap-around, immediately, without a popup. If the current value is
  not in the list, `Right` selects the first option and `Left` the last.
- `Enter` opens the picker popup (§6.1) with the cursor on the current
  value (first option if the value is not in the list).
- On `model` with engine = apple the row is not editable: Left, Right
  and Enter set the status info `model is ignored while engine is apple`.
- If the option list is empty (a loaded config whose `engine` is not a
  known engine), the row is not editable: Left, Right and Enter are
  ignored and no popup opens.

Option notes shown in the popup's second column:

| Picker | Option | Note |
|---|---|---|
| `engine` | whispercpp | whisper.cpp (default) |
| | faster_whisper | CTranslate2 |
| | apple | macOS SFSpeechRecognizer |
| | sherpa_onnx | Qwen3-ASR, CPU only |
| `model` (whispercpp) | tiny.en, base.en, small.en | English-only |
| | tiny, base, small, medium, large-v3, large-v3-turbo | multilingual |
| | large-v3-turbo-q5_0, large-v3-turbo-q8_0 | multilingual, quantised |
| `model` (faster_whisper) | tiny.en, base.en, small.en | English-only |
| | tiny, base, small, medium, large-v3, large-v3-turbo | multilingual |
| `model` (sherpa_onnx) | qwen3-asr-0.6b | multilingual |
| `key` | alt_r | right Option |
| | ctrl_r | right Ctrl |
| | cmd_r | right Command / Super |
| | shift_r | right Shift |
| | caps_lock | Caps Lock |
| | f12 | F12 |
| `language` | auto | detect per utterance |
| | en | English |
| | zh | Chinese |
| | ja | Japanese |
| `zh_conversion` | off | leave text as-is |
| | simplified | Traditional to Simplified |
| | traditional | Simplified to Traditional |
| `backend` | auto | platform-driven (recommended) |
| | pynput | macOS / Windows / X11 |
| | wtype | wlroots Wayland |
| | ydotool | Wayland (needs ydotoold) |
| `use_gpu` | auto | use GPU if the wheel has one |
| | true | force GPU on |
| | false | force CPU |

Option order is the order in the tables: the tuple order of the
`VALID_*` constants, catalog order of `models_for(engine)`, and `auto,
true, false` for `use_gpu`. `use_gpu` maps to TOML `"auto"` for the `auto`
option and to the TOML booleans `true` / `false` for the other two.

### 5.3 Bool

- `Enter` or `Space` toggles `[ ]` ↔ `[x]`.
- `Right` / `l` sets true, `Left` / `h` sets false (no cycle).
- Display `[x]` (true) / `[ ]` (false); facts `default: on` / `default: off`.
- Applies to `enabled`, `pause_media`, `trailing_space`,
  `mic_failover_scan`, `injector_fallback`.

### 5.4 Integer and float editors

`Enter` on a focused int or float row starts in-place editing (§5.6 shows
the cell layout). The buffer starts as the current displayed text with
the caret at the end.

Accepted keys: printable characters the kind allows — digits `0-9` for
`int`, digits `0-9` and `.` for `float` (max 12 characters) — plus
`Backspace`, `Delete`, `Left`/`Right`, `Home`/`End`, `Ctrl-U` (clear the
buffer), `Enter` (accept), `Esc` (cancel). Every other key is ignored.

On `Enter`:

- `int`: the buffer must parse as a base-10 integer in `[min, max]`;
- `float`: the buffer must parse as a finite float (`float(text)`, `.5`
  and `2.` allowed) in `[min, max]`.

If it does not: editing stays open, nothing changes, and the desc-pane
error block shows the local refusal (with the `! ` prefix):

```
! enter a whole number from <min> to <max>
! enter a number from <min> to <max>
```

On success: the draft value becomes the parsed number, editing ends, the
row returns to the focused bar, dirty is recomputed and validation
re-runs. `Ctrl-U` then `Enter` therefore yields a refusal for int/float
(empty is not a number).

### 5.5 Optional integer — `audio.device`

Same editor as `int` with bounds 0..64, except an empty buffer is valid
and means `None` (`(system default)`). Start value: the digits, or an
empty buffer when None. Refusal message (error block, with `! `):

```
! enter a device index from 0 to 64, or leave empty for the system default
```

Clearing: `Ctrl-U` then `Enter` sets the device to the system default.

### 5.6 In-place editor (text and numbers)

- While editing, the row is **not** reversed: col 0 `>` in `strong`, the
  label in `strong`, the value area (cols `VCOL … VCOL+VW−1`) drawn as an
  underline (`edit`) with exactly one `reverse` caret cell. The hardware
  cursor is shown (`curs_set(1)`) and placed on the caret cell.
- The value area shows `buf[scroll : scroll+VW]` with two clip markers,
  drawn in `base` and never underlined: `<` in the first cell when
  `scroll > 0`, `>` in the last cell when `scroll + VW < len(buf)`. The
  caret cell is never a clip marker: while the text is clipped right the
  caret is kept within `scroll … scroll + VW − 2`, otherwise within
  `scroll … scroll + VW − 1`; the view scrolls the minimum amount needed.
  The caret cell shows `buf[caret]`, or a blank space at end of buffer.
- Status row during editing (info, from col 1): `editing <label> - <n>
  chars` for `initial_prompt`, `editing <label> - range <min>..<max>` for
  int/float, `editing device - range 0..64, empty = system default` for
  `device`.
- Footer: the edit footer (§2.7).
- `Esc` cancels: the buffer is discarded and the pre-edit value returns.
- `Enter` accepts per §5.4 / §5.5 / below. On accept the editor closes,
  the focus bar returns and the status row falls back to the standing
  status.
- Left/Right move the caret by one cell; Home/End place it at the start /
  end; Backspace deletes the character before the caret; Delete deletes
  the character at the caret (nothing at end of buffer).

Text editor (`initial_prompt`):

- Accepts every printable ASCII character (space inserted as a space,
  cursor advances). No length limit is imposed by the TUI.
- A loaded value containing `\n`, `\r` or `\t` opens with those shown as
  the two characters `\n`, `\r`, `\t` (§5.1); non-ASCII or other control
  characters open as `?`. Leaving the editor without typing (`Esc` or a
  clean `Enter` with no change) keeps the original value verbatim (escaped
  only for display); any actual edit commits the ASCII buffer as shown.
- `Ctrl-U` clears the whole buffer (value becomes empty, caret at 0) —
  the shortcut to disable the prompt; with `Enter` it saves `""`.
- Display when not editing: the value preview from §5.1, or `(empty)`.

Board 05 shows the editor at caret position 12 (on the comma after
`Rust`) with the right clip marker `>` (the built-in prompt is 901
characters).

### 5.7 Engine / model coupling

`engine` is on the Transcribe tab; both profile `model` pickers follow it.

- When `engine` changes to any engine other than apple, each profile that
  is enabled (primary always; secondary only while `enabled` is on) whose
  model is not in `models_for(new_engine)` is reset to
  `default_model_for(new_engine)` (small for whispercpp and
  faster_whisper; qwen3-asr-0.6b for sherpa_onnx). Models already valid
  are kept.
- When `engine` changes to apple, no model is reset — apple ignores the
  model. On Primary/Secondary the `model` row then displays `ignored
  (apple)` and is not editable; the stored model name is kept untouched
  and is validated again when another engine is chosen.
- A profile whose model was already valid for the new engine is kept and
  not mentioned in the status message.
- Status info after the change (one of):
  - `engine set to <engine>`
  - `engine set to <engine>; reset primary.model to <model>`
  - `engine set to <engine>; reset secondary.model to <model>`
  - `engine set to <engine>; reset primary.model, secondary.model to <model>`
- Validation re-runs after the change.

### 5.8 Secondary profile enable / disable

- `enabled` is the first row of the Secondary tab. Off: the six rows below
  are rendered in the disabled state (`-` gutter, §2.4), skipped by
  Up/Down, and inert.
- Off means "no secondary profile": the draft's `secondary` is None for
  validation and for save. The six draft values are retained in memory
  and re-appear when `enabled` is turned back on.
- On save with `enabled` off the `[profile.secondary]` table (header and
  keys, including comment lines inside the table body) is removed from the
  file. With `enabled` on and no `[profile.secondary]` table in the file,
  the table is inserted at the end of the profile region — after any
  comments that trail `[profile.primary]`, before the next table header —
  with all six keys.
- Turning `enabled` off while the secondary draft contained the offending
  field clears any error mapped to a Secondary field.

## 6. Popups

### 6.1 Picker popup

Opened by `Enter` on an editable picker field.

- Content: title = field label (`model`, `engine`, `key`, `language`,
  `zh_conversion`, `backend`, `use_gpu`); one row per option, in §4 /
  §5.2 order: `"> "` for the cursor row, `"  "` otherwise, then the option
  name padded to the longest name in the list, then, if the picker has
  notes, two spaces and the note from §5.2.
- Geometry: `inner = max(len(title), max over all rows of (2 + len(name)
  + 2 + len(note)))` (the note part omitted when the picker has none);
  `pw = inner + 4`; `ph = min(len(options), H − 6) + 2` (height clamp
  keeps `top ≥ 2`, the status row and the footer visible; at H = 10 the
  popup shows at most 4 option rows); `left = (W − pw) // 2`;
  `top = (H − ph) // 2`. Cells outside the frame are untouched.
- Frame: top border `+ ` + title (`strong` in place, border `base`) + ` `
  + `-` fill + `+`; bottom `+` + `-` fill + `+`; the first and last
  columns are `|`; one blank padding cell left and right of the rows.
- Cursor row: the whole inner row (`left+1 … left+pw−2`) in `selected`,
  including the `> ` marker.
- Scrolling: the visible option rows equal `ph − 2`; the window keeps the
  cursor row visible (minimum movement). Hidden rows above → `^` in the
  last inner cell of the first visible option row; hidden rows below →
  `v` in the last inner cell of the last visible option row.
- Keys: `Up`/`Down` and `k`/`j` move the cursor; `PgUp`/`PgDn` move by
  one page of visible option rows; `Home`/`End` jump to first/last;
  `Enter` accepts and closes (value = cursor option); `Esc` closes with
  no change; every other key is ignored, except `Ctrl-C` (hard exit).
- Footer: picker footer (§2.7). Status row: unchanged. Desc pane: stays
  on the field; it is covered only where the popup overlaps it.
- Board 04: `model` on whispercpp — 11 rows, `pw = 50`, `ph = 13`,
  `left = 15`, `top = 5`, cursor on `small` (longest row: `> ` + 19-char
  name + 2 spaces + 23-char note = 46 inner cells; `pw = inner + 4`).
- `use_gpu` is a three-state picker: the same popup with options `auto`,
  `true`, `false` and the notes from §5.2; `Left`/`Right` cycle it, `Enter`
  opens the popup. An invalid loaded value cannot reach the editor (the
  typed-load check in §1.2 step 5 refuses it).

### 6.2 Confirm-discard dialog

Opened by `q` or `Esc` in normal mode when the config is dirty. Not opened
while a popup or editor is open (`Esc` there cancels that mode).

- Content: title `unsaved changes`; rows, top to bottom:

  ```
  (blank)
  Discard unsaved changes and quit?
  (blank)
   y  discard and quit
   n  keep editing
  ```

  The `y` and `n` keys are `strong`; the rest is `base`.
- Geometry: `inner = max(len(title), longest row)` = 33; `pw = 37`;
  `ph = 7`; centred (`left = 21`, `top = 8` at 80×24). Same frame and
  padding as the picker.
- Keys: `y` or `Y` → discard the draft and exit `0`; `n`, `N`, `Esc` or
  `Enter` → close the dialog, keep editing; `Ctrl-C` → hard exit `130`;
  everything else is ignored. There is no cursor row.
- Footer: dialog footer (§2.7). Status row behind it stays as it was
  (the dirty standing message). Board 08.

## 7. Save, validation, status messages

### 7.1 Save flow (`s` in normal mode)

1. Build a `Config` from the draft: `secondary = None` while `enabled` is
   off; `use_gpu` = `None` / `True` / `False`; `device` = int or None.
2. Run `Config.validate()`.
3. On `ValueError`: refuse the save, select the mapped field (§7.2),
   show the message in the desc-pane error block, set the status to
   `! not saved: validation failed`. Board 06.
4. On success when the draft is not dirty (equal to the loaded/last-saved
   config): write nothing, leave the file untouched, set the status to
   `no changes`.
5. On a dirty, valid draft: read the file and compare its bytes with the
   snapshot taken at load or the last successful save. Missing/unreadable
   or different → refuse the save, set the status to
   `! save failed: config file changed on disk; reopen with --tui to reload`,
   leave the file and draft untouched.
6. Otherwise write the file atomically (§7.5). On `OSError` or a writer
   `ValueError`: keep the draft dirty, set the status to
   `! save failed: <reason>` (truncated with `..` at W − 4), no dialog,
   editor stays open and usable.
7. On write success: baseline = saved draft, snapshot = the bytes just
   written, clear the error, header `*` off, status `+ saved <path>` with
   the right-aligned reminder (§7.4). The editor stays open. Board 07.

`s` always validates first, including when the config is clean.

### 7.2 Validation failure → field mapping

`Config.validate()` raises the first error; match its message and select:

| `validate()` message begins with | Selected field | Tab |
|---|---|---|
| `transcribe.engine must be one of` | `engine` | Transcribe |
| `profile.<p>.model must be one of` | `model` | `<P>` |
| `profile.<p>.language must be one of` | `language` | `<P>` |
| `profile.<p>: model '…' is English-only` | `language` | `<P>` |
| `profile.<p>.key must be one of` | `key` | `<P>` |
| `profile.<p>.beam_size must be in [1, 10]` | `beam_size` | `<P>` |
| `profile.<p>.zh_conversion must be one of` | `zh_conversion` | `<P>` |
| `primary and secondary profiles share the same key` | `key` | Secondary |
| `audio.sample_rate must be positive` | `sample_rate` | Audio |
| `audio.silence_threshold must be >= 0` | `silence_threshold` | Audio |
| `audio.vad_noise_margin must be a finite` | `vad_noise_margin` | Audio |
| `audio.vad_min_speech_ms must be finite` | `vad_min_speech_ms` | Audio |
| `audio.dead_mic_consecutive must be >= 0` | `dead_mic_consecutive` | Audio |
| `audio.auto_stop_seconds must be >= 0` | `auto_stop_seconds` | Audio |
| `audio.prev_clip_window_seconds must be >= 0` | `prev_clip_window_seconds` | Audio |
| `inject.backend must be one of` | `backend` | Inject |
| `transcribe.use_gpu must be a bool` | `use_gpu` | Transcribe |
| `transcribe.gpu_device must be >= 0` | `gpu_device` | Transcribe |
| `transcribe.n_threads must be >= 0` | `n_threads` | Transcribe |
| `recovery.<field> must be >= 0` | `<field>` | Recovery |
| anything else | no selection change | — |

`<p>` / `<P>` is primary → Primary or secondary → Secondary. "Selected"
means: switch to the tab, focus the field (scrolling it into view), and
the field gets the `! ` invalid marker. The message text shown is the
`ValueError` text verbatim, with no prefix other than the pane's `! `.

### 7.3 Background validation

Validation also runs silently on load, after every edit, every toggle,
every picker change and every engine change:

- error cleared when the config validates;
- otherwise the error block text is refreshed in place, without moving
  the selection or changing the section;
- the status row is not changed by background validation.

### 7.4 Status messages

Prefix glyph at col 1, text from col 3 (the info form starts at col 1).
`<path>` is the target path home-shortened and fitted (§2.2, §7.4 budget
below).

| Kind | Style | Exact text | When |
|---|---|---|---|
| dirty (standing) | `*` and text `strong` | `* unsaved changes - press s to save` | dirty, no other message |
| clean (standing) | — | (blank) | clean, no other message |
| saved | `+` and `saved` in `ok`; path `base` | `+ saved <path>` | after a successful write; persists until the next state-changing key |
| saved reminder | right-aligned, `base` | `changes take effect on the next start` | same row as `saved` when W ≥ 76 |
| refused | `danger` | `! not saved: validation failed` | `s` refused by validation |
| no changes | `base`, info | `no changes` | `s` on a valid clean config (nothing written) |
| write failure | `danger` | `! save failed: <reason>` | `s` write raised `OSError`/`ValueError`, or the file changed on disk: reason `config file changed on disk; reopen with --tui to reload` |
| invalid at load | `danger` | `! invalid config - fix the highlighted field, then save` | opened from a config that fails validate |
| engine change | `base`, info | `engine set to <engine>` / `engine set to <engine>; reset <fields> to <model>` | after changing `engine` (§5.7) |
| apple model | `base`, info | `model is ignored while engine is apple` | Enter/Left/Right on a `model` row while engine = apple |
| editing text | `base`, info | `editing <label> - <n> chars` | while editing `initial_prompt` |
| editing number | `base`, info | `editing <label> - range <min>..<max>` | while editing an int or float |
| editing device | `base`, info | `editing device - range 0..64, empty = system default` | while editing `device` |

Lifetime: the message is cleared (falls back to the standing status) by
the next state-changing key: focus move to another field, section switch,
entering/leaving editing, opening a popup, opening the dialog, or a new
status message. Keys that are ignored do not clear it.

Fitting the `saved` row:

- Status text left part: ` + saved ` (cols 0–8), path from col 9.
- When W ≥ 76: the reminder is right-aligned to end at col W−2; the path
  budget is `N = W − 48` cells (32 at W = 80).
- When 60 ≤ W < 76: no reminder; path budget `N = W − 11` (49 at W = 60).
- Board 07 at 80 columns: `.../speakinput/config.toml` (24 cells) fits in
  the 32-cell budget.

### 7.5 File write contract

The editor writes only the target file, and only after §7.1 step 4.

1. **Read-back** — after a successful save, parsing the file gives exactly
   the draft values (secondary absent while `enabled` is off).
2. **Comments preserved** — every line the save does not need to change
   is byte-identical: comments, blank lines, section order, inline
   comments and spacing. A changed key rewrites the value on its own line
   and keeps any trailing comment.
3. **Keys touched** — a key is rewritten only when its draft value differs
   from the value the file held for it; a changed key present in the table
   is replaced in place, keeping its position, indentation and trailing
   comment; a changed key absent from the table is appended at the end of
   that table's container (after any comments trailing the table's last
   key, before the next table header). An unchanged key absent from the
   file stays absent. `audio.device` = None removes the `device` key; a
   set device writes `device = <N>`. A float field holding an integer
   literal in the file (`vad_min_speech_ms = 80`) is compared as `80.0`
   and left untouched unless edited; once edited it is written with a
   decimal point (`80.0`).
4. **Tables** — `[profile.secondary]` is removed (header, keys and comment
   lines inside the table body) when `enabled` is off; comment lines above
   the table stay. When `enabled` is on and the table is missing, it is
   created with all six keys at the end of the profile region (after
   comments trailing `[profile.primary]`, before the next table header).
   A missing `[profile.primary]` is created on the `profile` container next
   to `[profile.secondary]` (after it when secondary already exists); if no
   `[profile.*]` table exists at all, the new profile container is appended
   at the end of the document. Any other missing table (`audio`, `inject`,
   `transcribe`, `recovery`) is appended at the end of the document, created
   in canonical order, with all of its fields in §4 order.
5. **Value syntax** — strings are TOML basic strings with standard
   escaping (tomlkit), booleans `true` / `false`, integers as digits, a
   changed float with a decimal point or exponent, `use_gpu` as `"auto"`,
   `true` or `false`, `device` as an integer or absent. TOML has no null
   literal, so `device` is never written as null.
6. **Line endings and EOF** — a file whose original line endings are CRLF
   on every line is written with CRLF; otherwise LF. The written text ends
   with exactly one line terminator (trailing blank lines at end of file
   are dropped). A UTF-8 BOM is refused at load (§1.2 step 5).
6. **Atomicity** — the new text is written to a temporary file in the
   target's directory and moved into place with `os.replace`; the temp
   file is removed on failure and no backup or lock files are left
   behind. An `OSError` at any step surfaces as the `! save failed:
   <reason>` status; the draft, the dirty flag and the old file are
   unchanged.

## 8. Too-small terminal

Minimum usable size: **60 columns × 10 rows** (the smallest size that
still shows header, tabs, 4 field rows, rule, 1 desc row, status, footer
in the narrow column layout).

When `W < 60` or `H < 10` the screen is cleared and only this message is
drawn, from row 0, col 0:

```
 too small: need at least 60x10, have <W>x<H>
 enlarge the terminal, or press q to quit
```

- Line 0 is `strong`, line 1 `base`.
- If a line is wider than W it is cut to W cells; if H = 1 only line 0 is
  drawn. Example, 47×8 (board 11):

  ```
   too small: need at least 60x10, have 47x8
   enlarge the terminal, or press q to quit
  ```

- Keys while too small: `q`, `Esc` and `Ctrl-C` exit immediately (no
  confirm dialog, even when dirty — nothing can be saved on this
  screen); every other key is ignored.
- State is kept while too small: section, focus, draft, dirty flag,
  errors, an open popup or edit are redrawn intact when the terminal
  grows back.

## 9. Key bindings

| Mode | Key | Action |
|---|---|---|
| normal | `Up`, `k` | focus previous field (skips disabled; stops at the first field) |
| normal | `Down`, `j` | focus next field (skips disabled; stops at the last field) |
| normal | `Left`, `h` | picker: previous value; bool: set false |
| normal | `Right`, `l` | picker: next value; bool: set true |
| normal | `Enter` | picker: open popup; bool: toggle; int/float/int?/text: start editing |
| normal | `Space` | bool: toggle (all other widgets: ignored) |
| normal | `Tab` | next section (wraps) |
| normal | `Shift-Tab` | previous section (wraps) |
| normal | `1` … `6` | jump to that section (focus = its remembered field) |
| normal | `s` | save (§7.1) |
| normal | `q`, `Esc` | quit; confirm-discard dialog when dirty (§6.2) |
| normal | `Ctrl-C` | exit immediately, exit code 130 |
| picker popup | `Up`, `k` / `Down`, `j` | move cursor one option |
| picker popup | `PgUp` / `PgDn` | move cursor one page (visible option rows) |
| picker popup | `Home` / `End` | first / last option |
| picker popup | `Enter` | accept cursor option, close |
| picker popup | `Esc` | close, value unchanged |
| editing | printable chars | insert at caret (digits only for int; digits and `.` for float; max 12 chars) |
| editing | `Left` / `Right` | move caret one cell |
| editing | `Home` / `End` | caret to start / end |
| editing | `Backspace` | delete character before the caret |
| editing | `Delete` | delete the character at the caret |
| editing | `Ctrl-U` | clear the whole buffer |
| editing | `Enter` | accept (validate numbers per §5.4 / §5.5) |
| editing | `Esc` | cancel, restore pre-edit value |
| dialog | `y`, `Y` | discard and quit, exit code 0 |
| dialog | `n`, `N`, `Esc`, `Enter` | close dialog, keep editing |
| dialog | `Ctrl-C` | exit immediately, exit code 130 |
| too small | `q`, `Esc`, `Ctrl-C` | exit immediately, exit code 0 / 0 / 130 |
| any | `Ctrl-C` | exit immediately, exit code 130, terminal restored |
| any | `KEY_RESIZE` | recompute layout, redraw, keep all state |

Any key not listed for the current mode is ignored (no beep, no redraw
side effect). Up/Down do not wrap in the field list; Left/Right do wrap
in pickers.

## 10. Exact user-facing strings

Non-TUI (stderr, exit 1):

```
error: --tui needs an interactive terminal; use -C/--edit-config to edit the file in $EDITOR
error: --tui needs a working terminal (TERM is unset or dumb); use -C/--edit-config to edit the file in $EDITOR
error: --tui is not available: the curses module is missing on this platform; use -C/--edit-config to edit the file in $EDITOR
error: cannot initialise terminal: <detail>; use -C/--edit-config to edit the file in $EDITOR
error: --tui is not available: the tomlkit module is missing; reinstall speakinput; use -C/--edit-config to edit the file in $EDITOR
config error: cannot create <path>: <reason>
config error: <msg>
use -C/--edit-config to edit the file in $EDITOR
```

TUI — invented strings, complete list:

```
speakinput config
* unsaved changes - press s to save
+ saved <path>
changes take effect on the next start
! not saved: validation failed
no changes
! save failed: <reason>
! save failed: config file changed on disk; reopen with --tui to reload
! invalid config - fix the highlighted field, then save
engine set to <engine>
engine set to <engine>; reset primary.model to <model>
engine set to <engine>; reset secondary.model to <model>
engine set to <engine>; reset primary.model, secondary.model to <model>
model is ignored while engine is apple
editing <label> - <n> chars
editing <label> - range <min>..<max>
editing device - range 0..64, empty = system default
! enter a whole number from <min> to <max>
! enter a number from <min> to <max>
! enter a device index from 0 to 64, or leave empty for the system default
ignored (apple)
(empty)
(system default)
 too small: need at least 60x10, have <W>x<H>
 enlarge the terminal, or press q to quit
unsaved changes
Discard unsaved changes and quit?
 y  discard and quit
 n  keep editing
```

Dialog and popup frames use only `+`, `-`, `|`, and the popup title is the
field label. The status lines in the block omit the blank cell at col 0:
the prefix glyph (`*`, `!`, `+`) is drawn at col 1, then a space, then the
text from col 3; an info line has no glyph and starts at col 1 (after the
blank col 0). Validation messages are the `ValueError` text from
`Config.validate()` verbatim; the picker notes are in §5.2; the
descriptions and facts are in §4 and §2.5.

## 11. Accessibility and responsive rules

- Colour roles, fallback and glyphs: guidelines.md §3, §5, §10. No
  meaning depends on colour; the no-colour board (12) is the validation
  state with pairs 1 and 2 disabled — identical glyphs, identical
  selection, identical text.
- Responsive breakpoints (window width W, height H):
  - W ≥ 72: wide columns (label 32, value 43 at W = 80); W ≥ 70: full
    tabs; W ≥ 78: full footer; W ≥ 76: saved reminder shown.
  - 60 ≤ W < 72: narrow columns (label 26, value W − 31); compact tabs
    below 70; compact footer below 78.
  - H ≥ 22: desc pane 4 rows; H 17–21: 3; H 13–16: 2; H 10–12: 1;
    below 10 or W < 60: too-small message (§8).
- A phone-width board is not applicable: the part is a terminal UI, and
  the only responsive axis is the terminal size.
- Resize never loses state; the focused field stays focused; an open
  popup re-centres and re-clamps.
- All keys listed in §9 work on a plain 80×24 terminal without function
  keys other than those named; no modifier combinations except
  Shift-Tab, Ctrl-U and Ctrl-C.

## 12. Out of scope

- Editing anything outside the six tables (no free-form TOML editing, no
  new sections, no table-order editing).
- Auto-detecting audio devices or models, downloading models, or testing
  an engine from the TUI.
- Launching the dictation app or reloading a running instance: saved
  changes take effect on the next start, and the TUI never signals a
  running app.
- Themes, mouse support, Unicode glyphs, and per-field undo history
  (only the single in-edit cancel).
- Other entry points: no `speakinput config` subcommand; `--tui` is the
  only way in.
