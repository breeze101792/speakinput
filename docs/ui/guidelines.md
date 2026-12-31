# UI guidelines — `speakinput --tui` terminal interface

Standing rulebook for the terminal config editor. The screen spec is
[config-tui.md](config-tui.md); the state boards are
[parts/config-tui.html](parts/config-tui.html) and
[mockup/config-tui.html](mockup/config-tui.html). Everything the coder
draws comes from the tokens in this file.

## 1. Scope and authority

- The authoritative values are the **curses colour pairs, attributes and
  ASCII glyphs** in §3 and §5. The CSS variables and classes in §12 exist
  only so the HTML mockups can emulate a terminal; they mirror the curses
  side one-to-one and never add a style the TUI cannot draw.
- One monospace typeface is used — whatever the terminal is set to. The
  TUI never sets a font, never changes a cell size, and never assumes
  wide cells.
- Stdlib `curses` only. No colour library, no Unicode glyph fallback, no
  mouse.

## 2. Terminal assumptions

- Target: an 80×24 terminal. Minimum usable size: **60 columns × 10
  rows**. Below that the too-small message is shown (config-tui.md §8).
- Layout is computed from the live terminal size on every key and on
  `KEY_RESIZE`; no cached geometry.
- Output is **ASCII only** (0x20–0x7E). No Unicode arrows, box-drawing,
  check marks, ellipsis characters, or braille. Frame borders are `+`,
  `-`, `|`.
- Draw on the terminal's own colours: `curses.use_default_colors()` so
  pair 0 is the terminal's default foreground on its default background.
  Never paint an opaque background, never assume a dark theme or a light
  theme.
- Colour pairs: at most the two standard ANSI colours red and green
  (`COLOR_RED`, `COLOR_GREEN`, never the bright variants). Attributes
  carry the design; colour only reinforces.
- No `A_DIM`, `A_BLINK`, `A_STANDOUT`, `A_ITALIC`, `A_PROTECT`.

## 3. Colour tokens (roles, curses mapping, fallback)

Seven roles cover the whole interface. Each role is a fixed combination
of pair + attributes; code never mixes a pair with another role's
attributes.

| Role | CSS class (mockup) | Curses: pair + attributes | No-colour fallback | Used for |
|---|---|---|---|---|
| `base` | `.t-base` | pair 0, `A_NORMAL` | pair 0 | all body text: values, inactive tabs, description, footer actions, frame borders, dialog body |
| `strong` | `.t-strong` | pair 0 + `A_BOLD` | same | header app name, dirty `*`, focused-row editing label, popup title, footer key names, dialog choice keys, standing dirty status |
| `selected` | `.t-sel` | pair 0 + `A_REVERSE` + `A_BOLD` | same | focused field row (cols 0..W-1), active tab token, popup cursor row |
| `reverse` | `.t-caret` | pair 0 + `A_REVERSE` | same | the single caret cell in an editor, the hardware-cursor stand-in in the mockups |
| `edit` | `.t-edit` | pair 0 + `A_UNDERLINE` | same | value text in an editor |
| `danger` | `.t-danger` | pair 1 + `A_BOLD` | pair 0 + `A_BOLD` | error text: status `!`, desc-pane error block, `!` marker on an invalid field |
| `ok` | `.t-ok` | pair 2 + `A_BOLD` | pair 0 + `A_BOLD` | saved status: the `+` prefix and the word `saved` |

Colour pairs (curses):

| Pair | Definition | Role |
|---|---|---|
| 0 | default fg on default bg (never initialised) | `base`, `strong`, `selected`, `reverse`, `edit` |
| 1 | `init_pair(1, COLOR_RED, -1)` | `danger` |
| 2 | `init_pair(2, COLOR_GREEN, -1)` | `ok` |

Initialisation rules:

1. If `curses.has_colors()` is true: `start_color()`,
   `use_default_colors()`, then pair 1 and pair 2 as above. Any exception
   from these calls → colour is disabled.
2. If `use_default_colors()` is unavailable (raises), do **not** init any
   pair; colour is disabled. A pair with an explicit background would
   break the other theme.
3. Colour disabled (`use_color = False`): `danger` and `ok` drop the pair
   index and keep `A_BOLD` (the "No-colour fallback" column). Every glyph
   and every word stays identical, so no meaning is lost.
4. On a `selected` row the entire row is one `selected` span: semantic
   colours are suppressed there. Meaning inside a selected row is carried
   by glyphs (`!`, `[x]`, `[ ]`) and by the value text itself.

Why only two colours: the TUI cannot detect a light or dark terminal
theme, and ANSI cyan/yellow/blue vanish or glare on one of the two. Red
and green are always paired with `!` / `+` / the word `saved`, so the
colour is decoration and legibility never depends on it.

## 4. Type and emphasis hierarchy

One typeface, one cell size. Hierarchy is attributes plus glyphs and
layout, never font size.

| Level | Role | Where |
|---|---|---|
| 1 — focus | `selected`: reverse bar across the whole row + `>` in the gutter | focused field row; active tab token; popup cursor row |
| 2 — strong | `strong`: bold | header app name and `*`; editing row label; popup and dialog titles; footer key names; dialog `y`/`n`; standing dirty status; selected tab is bold by being `selected` |
| 3 — body | `base` | values, labels, inactive tabs, descriptions, facts, footer actions, frames |
| 4 — edit | `edit`: underline on the value cells + hardware cursor on the caret cell | in-place editor for text and numbers |
| 5 — semantic | `danger` with `!`; `ok` with `+` / the word `saved` | errors; saved status |
| 6 — disabled | no special attribute; `-` gutter; the row is skipped by navigation and cannot be focused or edited | Secondary profile fields while `enabled` is off |

No other emphasis exists. If a new element needs attention, reuse one of
these six; do not invent a seventh.

## 5. Glyph set (ASCII-safe)

All glyphs are ASCII and identical in coloured and no-colour modes. A
glyph's meaning comes from its fixed position.

| Glyph | Code | Meaning | Position |
|---|---|---|---|
| `>` | U+003E | focus cursor | col 0 of the focused field row; chars 0–1 of the popup cursor row (`> `) |
| `-` | U+002D | disabled row | col 0 of a disabled field row |
| `[x]` / `[ ]` | — | boolean on / off | value column of every bool widget |
| `*` | U+002A | unsaved changes | header col 1; prefix of the standing dirty status |
| `!` | U+0021 | error / invalid | status prefix; prefix of the desc-pane error block; `! ` prefix in the value column of a field that holds an active error |
| `+` | U+002B | saved | prefix of the saved status; popup frame corner |
| `^` | U+005E | content above | col W-1 of the first visible field row when rows are hidden above; last inner cell of the first visible popup option when options are hidden above; popup frame corner |
| `v` | U+0076 | content below | col W-1 of the last visible field row when rows are hidden below; last inner cell of the last visible popup option when options are hidden below |
| `..` | two dots | truncated | last two cells of a truncated label, value preview, facts line, description line, error line, or status path |
| `<` / `>` | — | clipped editor text | first / last cell of the editor value area while text is hidden on that side |
| `+` `-` `|` | — | frame | popup and dialog borders (corners `+`, horizontal `-`, vertical `|`) |
| `y` `n` | — | dialog choices | dialog body rows only |
| `1`..`6` | — | section shortcuts | tab labels; pressing the digit jumps to that section |
| `(empty)` | — | empty text value | value column of `initial_prompt` when the text is empty |
| `(system default)` | — | unset optional value | value column of `audio.device` when it is unset |

No glyph is decorative. The active tab is marked by `selected` (reverse +
bold), not by a glyph.

## 6. Layout grid and spacing

The unit is one terminal cell. All widths are counted in cells from the
left edge of the terminal (col 0).

### 6.1 Horizontal grid

| Band | Wide: W ≥ 72 | Narrow: 60 ≤ W < 72 |
|---|---|---|
| Gutter (cursor / disabled marker + space) | cols 0–1 | cols 0–1 |
| Field label (TOML key) | cols 2–33 (32 cells) | cols 2–27 (26 cells) |
| Gap label → value | cols 34–35 | cols 28–29 |
| Value | cols 36–78 (43 cells) | cols 30..W−2 (W−31 cells: 29 at W = 60) |
| Right margin (scroll arrows `^`/`v`) | col 79 | col W−1 |

- Header (row 0): dirty `*` at col 1, app name `speakinput config` at
  cols 3–19 (17 cells), at least one blank cell, path right-aligned to end
  at col W−2. Path budget is W−22 cells (58 at W = 80, 38 at W = 60).
- Tabs (row 1): leading space at col 0, tokens separated by 2 spaces.
  Full labels (`1 Primary` … `6 Recovery`) when W ≥ 70 (68 cells);
  compact labels (`1 Prim` … `6 Recov`) when 60 ≤ W < 70 (52 cells).
- Desc pane, rule, status and footer always start at col 0. Desc-pane
  text wraps at W−2 cells (2-cell right margin). Error lines wrap at W−2
  with a 2-cell hanging indent after `! `.
- Status: prefix glyph at col 1, text from col 3 (info messages from
  col 1). The saved message's path starts at col 9.

### 6.2 Vertical budget

| Region | Rows | Rule |
|---|---|---|
| Header | 1 | row 0 |
| Tabs | 1 | row 1 |
| Field list | `H − 5 − D` | rows 2 .. 1 + field rows |
| Rule (80 `-` chars) | 1 | row 2 + field rows |
| Desc pane | `D` | next D rows |
| Status | 1 | row H−2 |
| Footer | 1 | row H−1 |

`D` (desc-pane height) depends on the terminal height H:

| H | D | Field rows shown | Rule / desc / status / footer |
|---|---|---|---|
| H ≥ 22 | 4 | H − 9 | 24 rows → 15 field rows; rule 17, desc 18–21, status 22, footer 23 |
| 17 ≤ H ≤ 21 | 3 | H − 8 | |
| 13 ≤ H ≤ 16 | 2 | H − 7 | |
| 10 ≤ H ≤ 12 | 1 | H − 6 | 10 rows → 4 field rows; rule 6, desc 7, status 8, footer 9 |

Every region above is always present at H ≥ 10. At H = 10 the field list
shows 4 rows and scrolls; at H = 24 it shows 15 rows and every section
still scrolls if it has more fields than that (no section has more than
9, so at 80×24 nothing scrolls).

Field list scrolling: the focused field is always visible; the view moves
the minimum number of rows needed. `^` / `v` in the right margin mark
hidden rows above / below.

### 6.3 Spacing scale (cells)

| Token | Cells | Used for |
|---|---|---|
| `S0` | 0 | adjacent cells inside one value; popup frame touching the text it frames vertically |
| `S1` | 1 | space after the gutter marker; padding inside popup and dialog frames (`| ` … ` |`); header right margin |
| `S2` | 2 | gutter width; gap between label and value column; gap between footer items; gap between tab tokens; desc-pane right margin; error hanging indent after `! `; the separator between the `default:` and `values:`/`range:` parts of a facts line |
| `S3` | 3 | dialog footer separator between the two choices (`   `) |
| row | 1 row | one field per row, no blank rows between fields; one rule above the desc pane |

There are no other spacing values. Popups may contain empty rows only in
the confirm dialog (one above and one below the question).

### 6.4 Popup geometry

- Width: `inner + 4`, where `inner` is the longest inner line (see the
  picker and dialog rules in config-tui.md §6). The 4 = 2 frame cells + 1
  cell padding each side.
- Position: `left = (W − pw) // 2`, `top = (H − ph) // 2`. Popups draw on
  top of every region except the status row and the footer row: the
  picker clamps its height to `H − 6` visible rows plus the 2 frame rows
  (`ph = min(len(options), H − 6) + 2`), so `top ≥ 2`, the bottom row is
  at most `H − 3`, and the status row (`H − 2`) and footer (`H − 1`) stay
  visible. At H = 10 the picker shows at most 4 option rows; the dialog
  (fixed `ph = 7`) spans rows 1–7 at H = 10, leaving the status row 8 and
  footer 9 visible.
- The popup body is filled with `base` spaces before its frame is drawn,
  so nothing behind it shows through.
- No drop shadows, no dimming of the background, no border colours other
  than `base`; only the title is `strong`.

## 7. Component states

Field row (label + value) — see config-tui.md §5.1 for the full rules.

| State | Gutter col 0 | Row role | Value column | Notes |
|---|---|---|---|---|
| normal | blank | `base` | `base` | selectable |
| focused | `>` | `selected` on cols 0..W−1 | inside the bar | max one row at a time |
| editing | `>` | no bar: label `strong`, value cells `edit` | underline + caret `reverse` cell; `<`/`>` clip markers `base` | numbers and text only; caret cell never sits on a clip marker |
| disabled | `-` | `base` | `base`, retained draft | skipped by Up/Down; Left/Right/Enter ignored |
| invalid | blank | `base` | `! ` in `danger`, then the raw value in `base` | value is a stored value that fails validation |
| invalid + focused | `>` | `selected` | `! ` prefix inside the bar text | glyph carries the meaning, no colour |

Other components:

| Component | States |
|---|---|
| Tab token | inactive `base`; active `selected` (reverse + bold on the token only, number included) |
| Popup option row | normal `base`; cursor `selected` on cols left+1 .. left+pw−2 with `> ` marker; rows hidden above/below marked `^`/`v` in the last inner cell |
| Popup frame | `base`; title `strong` on the top border |
| Status row | blank; dirty (`*`, `strong`); info (`base`, no glyph); saved (`+` and `saved` in `ok`, path `base`, right-aligned reminder `base`); error (`!` and text in `danger`) |
| Dialog | frame `base`, title `strong`, body `base`, choice keys `y` / `n` `strong`; no cursor row — the dialog is answered by key only |

Dirty state: the header `*` (col 1, `strong`) is on whenever the draft
differs from the last loaded-or-saved config; it is the only persistent
dirty indicator. The standing status line repeats it in words.

Saved state: `+ saved <path>` with the right-aligned reminder; the header
`*` is off; the editor stays open.

## 8. Key-binding conventions

- **Move**: `Up`/`Down` (aliases `k`/`j`). **Change**: `Left`/`Right`
  (aliases `h`/`l`). **Act**: `Enter`. **Back/cancel**: `Esc`.
  **Sections**: `Tab` / `Shift-Tab`, and digits `1`–`6` directly.
  **Global letters** (normal mode only): `s` save, `q` quit.
  **Dialog answers**: `y` / `n` (uppercase accepted). **Clear an edit**:
  `Ctrl-U`. **Hard exit**: `Ctrl-C`.
- No other Ctrl-key or function-key binding exists. `F1`, `?` and `/`
  are not help keys; help is always on screen (desc pane) for the focused
  field.
- Global letters are live only in normal mode. While editing text or a
  number the keyboard belongs to the editor: `s`, `q`, `y`, `n`, digits
  and letters are inserted (numbers accept only digits and `.`; see
  config-tui.md §5.4).
- `Esc` acts on the innermost mode first: editor → cancel the edit;
  popup → close without change; dialog → keep editing; normal mode →
  quit (asks first when dirty).
- Hint text names keys exactly as: `Up/Down`, `Left/Right`, `Enter`,
  `Esc`, `Tab`, `PgUp/PgDn`, `Home/End`, `Ctrl-U`, `Ctrl-C`, `y`, `n`,
  `s`, `q`. The compact footer (W < 78) uses `^v` for Up/Down and `<>`
  for Left/Right.
- Key names in the footer are `strong`; the action words are `base`.
- Ignored keys never beep and never change state. `KEY_RESIZE` and
  `Ctrl-C` are always handled.

## 9. Motion and feedback

- No animation, no blinking cursor attribute, no timers, no toast
  timeouts, no spinners, no progress bars, no sound. Everything is
  synchronous: a key is handled, the draft updates, the whole screen is
  redrawn before the next key is read.
- A status message persists until the next state-changing key (a move
  that changes focus, a section switch, an edit, a popup, a save) and
  then falls back to the standing status: the dirty line when dirty, or
  blank. It never expires on a clock.
- Popups and dialogs appear and disappear in one redraw.
- The hardware cursor is visible only while editing (`curs_set(1)`), and
  hidden otherwise (`curs_set(0)`); if the terminal refuses, the caret's
  `reverse` cell plus the underline still show the insertion point.
- Resize is immediate: recompute the layout, keep focus, section, draft
  and any open popup, redraw.

## 10. Accessibility

- **Contrast**: text is the terminal's default foreground on its default
  background — the highest contrast pairing the user's theme offers. The
  only colours are ANSI red (pair 1) and green (pair 2), used with a bold
  weight, a glyph, or a word.
- **Never colour alone**: focused = `>` + reverse bar; error = `!` +
  reverse selection of the offending field + words; saved = `+` + the
  word `saved`; invalid value = `!`; disabled = `-`; active tab =
  reverse + bold; unsaved = `*` + words. Removing colour removes nothing
  but tint.
- **Colour-blind safe**: red and green never contrast with each other to
  carry meaning (error vs saved are distinguished by `!`/`+` and by the
  words).
- **ASCII only**: identical output on every font and locale; no glyph
  depends on a Unicode font being installed. Every dynamic string (path,
  values, validation text, status, notes) passes through one sanitizer:
  printable ASCII kept, `\n`/`\r`/`\t` in prompt values shown as the
  two-character escapes, every other character (non-ASCII, other control
  codes) drawn as `?`.
- **Keyboard complete**: every field, every value and every action is
  reachable and operable from the keyboard; no mouse, no drag, no hover.
- **Focus is always visible**: the focused row is the reverse bar with a
  `>` gutter marker, at every terminal size and in no-colour mode.
- **Labels are words**: field labels are the TOML keys; values are
  written out (`[x]`, `auto`, `(system default)`, `ignored (apple)`);
  picker notes and the desc pane are plain sentences. No icon-only
  controls, no abbreviations that are not the real config key.
- **Errors are text**: the desc pane carries the full validation message
  wrapped over up to D−1 rows, with `! ` and a hanging indent; the
  offending field is selected and marked `!`.
- **Screen size**: usable down to 60×10; below that a two-line message
  says what is needed and what is present; state is kept while small.
- **Reduced motion**: nothing moves, so the preference is satisfied by
  construction.
- **No surprise**: `Ctrl-C` always exits immediately; a quit with unsaved
  changes always asks.

## 11. Do / Don't

Do:

- Use only the seven roles in §3 and the glyphs in §5.
- Keep the desc pane filled for the focused field at every size (it
  degrades to 1 row, never to zero).
- Put the `!` marker on the field that holds the active error and select
  that field when the error comes from a save attempt or from load.
- Redraw the whole screen from state after every key and after
  `KEY_RESIZE`.
- Truncate with `..` and say when more exists with `^` / `v`.
- Keep the status message set small: dirty, saved, refused, write
  failure, engine reset, apple-model notice, editing info, invalid
  config (config-tui.md §10).

Don't:

- Don't use colours other than pair 1 and pair 2; no bright variants, no
  coloured backgrounds, no `A_DIM`, no `A_BLINK`.
- Don't use any non-ASCII character anywhere in TUI output.
- Don't encode meaning in colour, in a bold weight alone, or in a
  message that disappears on a timer.
- Don't add a third text size or an icon-only control; the terminal has
  one size and the glyph set is fixed.
- Don't put a global letter shortcut (`s`, `q`, `y`, `n`, digits) inside
  an editor or as a bare key in a picker list.
- Don't use more than one reverse bar per screen.
- Don't let a popup cover the footer or the status row.
- Don't show a field's value differently from the format rules in
  config-tui.md §5.1 (e.g. `true` instead of `[x]`, `None` instead of
  `(system default)`).
- Don't write `..`-less truncation, or hard-wrap a line without marking
  the cut.

## 12. Mapping to the HTML mockups

The two HTML files are self-contained pages (inline CSS, no external
assets, no fonts) that open via `file://`. Each board is a `<pre>` whose
text is exactly the cell grid the TUI draws: 80×24, or the stated size
for the 60×10 and 47×8 boards.

CSS variables (both themes; the TUI itself never uses these values — it
uses the terminal's own colours):

| CSS variable | Dark emulation (`.theme-dark`) | Light emulation (`.theme-light`) | Mirrors |
|---|---|---|---|
| `--term-bg` | `#11151b` | `#fbf9f3` | terminal default background |
| `--term-fg` | `#d8dee5` | `#1f2328` | terminal default foreground |
| `--term-red` | `#e56b6f` | `#b3261e` | ANSI red, curses pair 1 |
| `--term-green` | `#8fce7e` | `#2e7d32` | ANSI green, curses pair 2 |
| `--term-frame` | `#3a424e` | `#b9b2a1` | emulation-only board border (the TUI has no border around the screen) |

Role classes → CSS:

| Class | CSS rule | Curses equivalent |
|---|---|---|
| `.t-base` | `color: var(--term-fg); background: var(--term-bg)` | pair 0 |
| `.t-strong` | `color: var(--term-fg); font-weight: 700` | pair 0 + `A_BOLD` |
| `.t-sel` | `background: var(--term-fg); color: var(--term-bg); font-weight: 700` | pair 0 + `A_REVERSE` + `A_BOLD` |
| `.t-caret` | `background: var(--term-fg); color: var(--term-bg)` | pair 0 + `A_REVERSE` |
| `.t-edit` | `text-decoration: underline` | pair 0 + `A_UNDERLINE` |
| `.t-danger` | `color: var(--term-red); font-weight: 700` | pair 1 + `A_BOLD` |
| `.t-ok` | `color: var(--term-green); font-weight: 700` | pair 2 + `A_BOLD` |
| `.no-color .t-danger, .no-color .t-ok` | `color: var(--term-fg)` | no-colour fallback: pair 0 + `A_BOLD` |

Mockup chrome tokens (page only, not terminal output): `--font-mono`
(`ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, "DejaVu Sans
Mono", "Liberation Mono", monospace`), `--fs-term: 13px`, `--lh-term:
1.38`, `--board-pad-x: 14px`, `--board-pad-y: 12px`, `--radius-md: 8px`,
and the page spacing scale `4 / 8 / 12 / 16 / 24 / 32 / 48 px`, page
radius `4 / 8 / 12 px`, page maximum width `1480px`. Page colours are
`--page-bg`, `--page-fg`, `--page-muted`, `--panel-bg`, `--panel-line`,
`--accent` per theme. Page text uses the system UI font stack; terminal
text uses the monospace stack at 13 px so 80 columns fit side by side on
a desktop screen.

Both mockup pages state in a caption that a phone-width board is not
applicable: the part is a terminal UI, and the only responsive axis is
terminal size.
