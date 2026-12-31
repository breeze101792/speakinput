# ADR-0006 — Comment-preserving config write via `tomlkit`; atomic replace with conflict check

**Status:** accepted (design). **Feature:** `docs/requirements/features/config-tui.md`.

## Decision

1. Add `tomlkit>=0.13,<1` as a required runtime dependency in
   `pyproject.toml`. It is imported inside
   `config.save_config_preserving()` only — not at module load and not by
   `tui.py`. If the import fails, `--tui` reports the missing module and
   exits 1 (same path as missing `curses`).
2. `config.save_config_preserving(config: Config, path: Path, original_text: str) -> Path`
   edits the existing TOML document in place through `tomlkit`, changing only
   keys whose target value differs from the loaded value, creating missing
   tables when needed, removing `[profile.secondary]` when the profile is
   disabled, and writing atomically. It does not call `validate()` (the
   caller does); it does re-parse its own output with `tomllib` +
   `Config.from_dict` and raises `ValueError` without writing on mismatch.
3. Comments, blank lines, commented-out keys (including the default
   commented `# [profile.secondary]` block), table order and inline comments
   are preserved, except comments inside a `[profile.secondary]` table that is
   removed and trailing blank lines at end of file (one final terminator
   after a write). A replaced value is assigned with tomlkit mapping syntax
   `table[key] = value` on the Python value; on the pinned tomlkit (verified
   0.15.3) this replaces the value in place, keeping the key's position,
   indentation and trailing comment. The writer does not assign `Trivia`
   (it has no setter).
4. Missing-table rules: a missing table for a present section is created
   with all its fields in catalog order. `[profile.primary]` and
   `[profile.secondary]` are set on the `profile` container, so they render
   together in the profile region (a missing secondary after comments
   trailing `[profile.primary]`, before the next table header; a missing
   primary next to an existing secondary after it; with no profile table
   present the new profile container is appended at the end of the file).
   `audio`, `inject`, `transcribe`, `recovery` when missing are set on the
   document root and render at the end of the file in canonical order. A changed key absent from an existing table is appended
   at the end of that table's container. A changed key present is replaced
   in place. A key whose value equals the loaded value is untouched
   (floats compared after normalising int literals to `float`, so an
   untouched `80` in a float field is not rewritten; a changed float is
   written with a decimal point). `use_gpu = None` → `"auto"`,
   `audio.device = None` deletes the key. Strings are serialized by tomlkit
   from the Python `str`.
5. Writes are atomic through a shared private `config._atomic_write(path,
   text)` (also used by the existing `save_config`): `expanduser`; resolve a
   symlink target; create the parent directory; `tempfile.mkstemp` in the
   target's directory; write UTF-8, `fsync`; copy the existing target's
   permission bits (new files `0o600`); `os.replace`; remove the temp file on
   failure; return the expanded path as supplied (not the resolved target) so
   `save_config`'s printed path is unchanged. No backup file.
6. Text is read and snapshotted as raw bytes, decoded as UTF-8 (a BOM is
   refused at load), and re-parsed after serialisation (`tomllib` +
   `Config.from_dict` must equal the validated config) before the file is
   touched. A file whose original line endings are CRLF throughout is
   written with CRLF; otherwise LF.
7. The editor refuses to save when the on-disk raw bytes differ from the
   bytes it loaded or last wrote (`config file changed on disk; reopen with
   --tui to reload`); the file is untouched. There is no in-TUI reload and no
   file lock.
8. `save_config` / `Config.to_toml()` (used by `--save-config`) keep their
   comment-free regeneration behaviour; `-C` keeps using `$EDITOR`.

## Why

- `config.toml` is the project's documented reference: unlike
  `config.example.toml`-seeded files for most tools, the comments carry the
  per-field explanation (gap detection, prompt hints, recovery tuning). A
  TUI that rewrote the file through `Config.to_toml()` would destroy that
  documentation on the first save. `--save-config` already documents its
  comment-losing behaviour, but it is an explicit opt-in; a form editor must
  not silently do the same.
- `tomlkit` (pure Python, no transitive dependencies, widely used) is the
  complete comment-preserving TOML library for Python. The stdlib has a
  reader (`tomllib`) and no writer. Hand-rolling line surgery would have to
  handle strings with `#`, multi-line strings, arrays, quoted keys, inline
  comments and CRLF to be safe; that is more new code and more risk than the
  dependency costs. The project already depends on `platformdirs`,
  `pyperclip`, `numpy`, and optional extras.
- The round-trip self-check makes a silent `tomlkit` behaviour change or an
  unusual layout fail before the file is touched: the save shows
  `! save failed: …` and the original file stays intact. Dotted keys
  (`profile.primary.key = "alt_r"`) and inline tables parse as mutable
  tomlkit tables and accept scalar edits/new keys through the same mapping
  assignment; only creating a missing *table* inside an inline table raises
  (`Inline tables cannot contain a table`).
- Atomic replace is the existing pattern in `save_config`; reusing it keeps
  one definition (temp name, permissions, symlink, cleanup) rather than two.
- The conflict check (byte comparison with the snapshot) closes the obvious
  lost-update case: the file was edited in `$EDITOR` or by another `--tui`
  while the editor was open. It is not a lock; the remaining TOCTOU between
  the comparison and `os.replace` is accepted (config files are edited by
  one human, rarely concurrently).

## Alternatives rejected

- **Rewrite via `Config.to_toml()`:** loses all comments and ordering;
  rejected for the reasons above.
- **Hand-written line-based TOML editor:** correct only for the simple
  subset; needs its own lexer for strings/arrays/inline tables and would be
  ~200 lines of new parsing code to maintain and test. Rejected.
- **Optional extra (`pip install -e ".[tui]"`):** makes the documented flag
  unavailable in the default install and adds a second failure mode for
  users; `tomlkit` is tiny and pure Python. Rejected.
- **File lock (`fcntl.flock`) on the config while editing:** cross-platform
  variance, stale locks after crashes, and the app already opens the file
  without locking. The snapshot comparison is enough for the real failure
  (concurrent human edit).
- **Backup `.bak` on save:** leaves extra files in the user's config
  directory; atomic replace already guarantees old-or-new file content.

## Consequences

- `pyproject.toml`: `tomlkit>=0.13,<1` in `[project] dependencies`; frozen
  build adds `tomlkit`, `curses`, `_curses` to `hiddenimports`.
- `config.py`: new `save_config_preserving`; new private `_atomic_write`
  shared by `save_config`. Behaviour change in `save_config`: a new file is
  created with mode `0o600` (previously umask default) and a symlinked target
  is written through (link preserved); the returned/printed path is the
  expanded path as supplied, unchanged. No existing test asserts either.
- `Config.to_toml()` and `--save-config` are unchanged.
- A file that expresses a managed section as an inline table and needs a
  missing table created can fail to save with `! save failed: …`; scalar
  edits and new keys in an inline table or dotted-key layout work. The user
  falls back to `-C`.
- Writer tests run against the pinned `tomlkit` range in CI (T-0054..T-0056).
