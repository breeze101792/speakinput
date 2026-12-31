# UI — terminal interface text, spec and mockups

Speakinput has no graphical window and no web UI. This folder holds the
user-facing text for the CLI surfaces, and the design for the one
interactive screen the project has: the terminal config editor opened by
`speakinput --tui` (stdlib `curses`, ASCII only, default terminal
colours).

## Rulebook

- [guidelines.md](guidelines.md) — standing rules for the TUI: colour
  roles and curses pairs (with the no-colour fallback), emphasis
  hierarchy, ASCII glyph set, layout grid, component states, key-binding
  conventions, motion, accessibility, do/don't, and the CSS-variable
  mapping the HTML mockups use.

## Screens and CLI text

- [cli.md](cli.md) — `-L` output, `-m` help, startup banner lines, model
  download lines, warnings, and model error messages.
- [config-tui.md](config-tui.md) — the `--tui` config editor screen:
  startup and exit, layout regions and row budget (80×24, 80×10, 60×10
  minimum), every field grouped by section, widget behaviour, engine/model
  coupling, picker popup, confirm-discard dialog, save/validation error
  states, too-small message, key bindings, and every exact user-facing
  string.
  - [parts/config-tui.html](parts/config-tui.html) — per-part mockup: the
    config-tui state boards (12 states) in dark and light, captioned with
    the state and its spec section.
  - [mockup/config-tui.html](mockup/config-tui.html) — full-page demo of
    the one screen in every state, with a dark/light toggle.

## Mockups

The HTML files are self-contained (CSS inline, no external assets) and
open directly via `file://`. Each board renders the terminal cell grid as
monospace text inside a terminal frame: 80 columns × 24 rows unless the
board caption says otherwise. A phone-width board is not applicable to a
terminal UI; the responsive axis is terminal size (the 60×10 minimum
board and the below-minimum message board).

| File | Spec | States shown |
|---|---|---|
| [parts/config-tui.html](parts/config-tui.html) | [config-tui.md](config-tui.md) | 01 idle (picker focused) · 02 text focused · 03 bool focused · 04 picker popup · 05 text editing · 06 validation error · 07 saved · 08 confirm discard · 09 secondary off · 10 minimum 60×10 · 11 too-small 47×8 · 12 no-colour fallback — each in dark and light |
| [mockup/config-tui.html](mockup/config-tui.html) | [config-tui.md](config-tui.md) | the same 12 states, single-page, theme toggle (dark/light) |

`--tui` non-interactive launch errors (non-TTY, missing curses, parse
errors) are plain stderr text; they are specified in
[config-tui.md](config-tui.md) §1.2 and §10.
