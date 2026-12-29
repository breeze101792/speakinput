# MOD-0001 — `models.py` (model catalog and bootstrap)

**Purpose:** own the engine-scoped model catalog, model file/dir resolution,
download, verification, and extraction.

**Must not:** construct transcribers, read config, validate user profiles,
or print UI prose beyond status lines on stderr.

**Dependencies:** stdlib (`tarfile`, `hashlib`, `shutil`, `tempfile`, `os`,
`stat`, `pathlib`), `platformdirs.user_cache_dir`. `urllib.*` and
`http.client` are imported **lazily inside `_validate_url`,
`_build_download_opener`, and `_download_archive`**; `pywhispercpp` is
imported **lazily inside `_load_pw_utils()`** — never at module import time,
so `config` importing `models` does not import any engine package or pull
`http`/`email` into a frozen build (REQ-STT-008).
No dependency on `config`, `transcriber`, or `app`.

**State owned:** cache directory contents under
`<user_cache_dir("speakinput")>/models/` (sherpa) and pywhispercpp's cache
(unchanged). No in-memory mutable state.

## PROVIDES

### `ENGINES`

`ENGINES: tuple[str, ...] = ("whispercpp", "faster_whisper", "apple", "sherpa_onnx")` — single source for `config.VALID_ENGINES`.

### `ModelSpec` / `CATALOG`

`@dataclass(frozen=True) ModelSpec(name, engine, kind, english_only=False, multilingual_upgrade=None, dirname="", url="", size=0, sha256="", unpacked_estimate=0, required_files=())`

`kind` ∈ `"package"` (engine library downloads; Whisper), `"download"` (this
module downloads; Qwen), `"none"` (apple).
`CATALOG: dict[str, dict[str, ModelSpec]]` keyed `engine → name → spec`.
`apple` has an empty dict and accepts any catalog name (see `get_spec`).

### `models_for(engine)`

    models_for(engine: str) -> tuple[str, ...]

| Field | Content |
|---|---|
| Purpose | names valid for the engine, in display order |
| Returns | tuple of names; `()` for `apple` (model ignored); raises `KeyError` for unknown engine (callers validate first) |
| Postconditions | no I/O, no import of engine packages |
| Context | any thread; pure |

### `all_model_names()`

    all_model_names() -> tuple[str, ...]

Union across engines in catalog order, deduplicated. Used by CLI `-m` choices.

### `get_spec(engine, name)`

    get_spec(engine: str, name: str) -> ModelSpec | None

Returns the spec when `(engine, name)` is valid. Raises `ModelNotFoundError`
when `name` is not in that engine's catalog. For `engine == "apple"` it
returns `None` (model is ignored; any name accepted by config, no English-
only or model check applies) — REQ-STT-006.

### `resolve_for_language(engine, model, language)`

    resolve_for_language(engine: str, model: str, language: str) -> tuple[str, str | None]

If the spec is `english_only` and `language in ("zh", "auto")`, returns the
`multilingual_upgrade` name and an info message (same rule as
`models.py:47-67` today, including `.en` + `auto`; config validation still
accepts `.en` + `auto` and this runtime upgrade handles it). Otherwise
returns `(model, None)`. For `engine == "apple"` or a path-like `.bin`
input it returns `(model, None)`.

### `ensure_model(name, *, engine="whispercpp")`

    ensure_model(name: str, *, engine: str = "whispercpp") -> Path | str

| `engine` | Returns | Behaviour |
|---|---|---|
| `whispercpp` | `Path` to `.bin` | path-like: verify exists (`FileNotFoundError`); curated: must be in pywhispercpp `AVAILABLE_MODELS` else `ModelNotFoundError`, download via pywhispercpp else `ModelDownloadError` (today's code, `models.py:70-111`) |
| `faster_whisper` | `str` name | validates name via `get_spec`; returns name unchanged; no download (faster-whisper downloads from HF on init) |
| `apple` | `str` name | returns name unchanged; no file, no download, no catalog check (any name) |
| `sherpa_onnx` | `Path` to model dir | `_ensure_sherpa_model(spec)` below |

`sherpa_onnx` algorithm (`_ensure_sherpa_model`):

0. Print `checking model <name>...` on every call (app dedupes calls by
   name so a shared model prints once).
1. `final = _cache_root() / spec.dirname`; `_is_complete(final)` = all
   `spec.required_files` exist and `stat().st_size > 0`. Complete → print
   `model ready: <final>` and return `final`. (REQ-STT-021/026)
2. Sweep stale transients for this model best-effort: `<dirname>.part`,
   `.staging-<dirname>-*` under `_cache_root()`, and `<dirname>.old-*`
   only when the final dir is complete (ignore errors). (REQ-STT-023/024)
3. Disk check **before creating any directory**: nearest existing ancestor
   of `_cache_root()` is passed to `shutil.disk_usage`; required =
   `spec.size + spec.unpacked_estimate + _DISK_HEADROOM_BYTES (256 MiB)` +
   size of an existing incomplete `final` dir (walk sum). Insufficient →
   `ModelDownloadError` naming path, required, available; nothing created.
   Then create cache root (`mkdir(parents=True, exist_ok=True)`); map any
   `OSError` to `ModelDownloadError` naming path (REQ-STT-023/026/027).
4. Download `spec.url` with a custom `urllib.request.HTTPRedirectHandler`
   (built by `_build_download_opener()`) that rejects redirects whose
   scheme is not `https` or whose host is not in `_DOWNLOAD_HOSTS =
   {"github.com", "objects.githubusercontent.com",
   "release-assets.githubusercontent.com"}` (the pinned release asset
   redirects to `release-assets.githubusercontent.com`, live-checked
   2026-12-29). Allowed hosts are checked on the initial URL too
   (`_validate_url`). `opener.open(request, timeout=30)` streams in 1 MiB
   chunks into `<dirname>.part` opened with `O_WRONLY|O_CREAT|O_EXCL|
   O_NOFOLLOW` and mode `0o600`, hashing SHA-256; print `downloading
   <name> (838 MiB) from GitHub...` and a progress line at each 10 %.
   Reject a `Content-Length` > `spec.size` and abort as soon as bytes
   written exceed `spec.size`. HTTP/network/incomplete-read/OS errors →
   `ModelDownloadError`; `.part` removed in `finally`. Staging is a unique
   `tempfile.mkdtemp(dir=_cache_root(), prefix=".staging-<dirname>-")`
   (0700). (REQ-STT-021/024/027)
5. Verify `bytes_written == spec.size` and digest == `spec.sha256`; else
   delete `.part`, raise `ModelDownloadError` containing model name,
   expected and actual digest, and the cache path. (REQ-STT-022/025)
6. Extract to `<_cache_root>/.staging-<dirname>-<pid>`:
   open `tarfile.open(part, "r:bz2")`; reject (raise `ModelDownloadError`)
   any member that is not a regular file/dir, or whose resolved path
   escapes the staging root, or is absolute / contains `..`. (REQ-STT-028)
7. Find the extracted directory containing `conv_frontend.onnx` under
   staging root (do not assume archive top-dir name); check all
   `spec.required_files` exist. (`ModelDownloadError` otherwise.)
8. Promote: if `final` exists, rename to `<dirname>.old-<pid>`; rename
   located dir to `final`; on any `OSError` clean staging and raise
   `ModelDownloadError`. Delete old dir, `.part`, and staging in `finally`.
   (REQ-STT-024)
9. Print `model ready: <final>` and return `final`.

Wrong `engine`/`name` combination → `ModelNotFoundError` with the engine's
allowed names.

### `whisper_fallback_model(model)`

    whisper_fallback_model(model: str | Path) -> str

Returns `str(model)` if it is a valid `whispercpp` name, or a path ending in
`.bin` (use an `endswith(".bin")` check, **not** the broader `_is_path_like`
which treats any string containing `/` as a path); else `"small"`. A Qwen
model directory path therefore maps to `"small"` (REQ-STT-012).

### `_cache_root()`

    _cache_root() -> Path   # Path(user_cache_dir("speakinput", appauthor=False)) / "models"

Resolved per call (tests monkeypatch it; no import-time constant).

## ERRORS

| Error | When |
|---|---|
| `ModelNotFoundError` | name not in the engine's catalog |
| `ModelDownloadError` | network/HTTP/FS error, insufficient disk, checksum/size mismatch, unsafe archive member, incomplete extraction, permission denied on cache |
| `FileNotFoundError` | whispercpp path-like model file missing (unchanged) |

## INVARIANTS

- A sherpa model directory created by this module appears only by atomic
  rename of a verified extraction; partial state lives in `.part` /
  `.staging-*`. A pre-existing directory is accepted by the required-files
  check only (regular, non-empty files; symlinks rejected); its bytes are
  not re-hashed (local cache is user-owned).
- SHA-256 is verified before extraction; the archive is never extracted on
  a size/hash mismatch. Bytes written never exceed `spec.size`.
- No write outside `_cache_root()`; no deletion of unrelated cached models;
  `.old-*` dirs are kept if the final dir is missing (recovery source).
- `ensure_model` raises only the error types above (no raw `OSError` /
  `HTTPException`).

## RESOURCES

Peak temporary disk during first Qwen download: archive 878,702,423 B +
unpacked ~1 GiB + 256 MiB headroom checked up front (~2.0 GiB total).
Hashing is streaming (chunk 1 MiB) — constant memory.

## CONCURRENCY

Called on the startup/event-worker thread; the CLI single-instance lock is
held before any call in normal use. No lock file in this module (documented
assumption). A library caller racing may do duplicate work; the
required-files check rejects an incomplete final.

## VERIFICATION

| Clause | Test |
|---|---|
| Engine-scoped catalog, get_spec errors/None, apple accepts any | T-0002, T-0004, T-0006 |
| `import speakinput.models` / `config` imports no engine package (pywhispercpp not loaded) | T-0038 |
| Redirect allowlist rejects non-allowlisted host; allows GitHub asset hosts | T-0011, T-0038 |
| Stale `.part`/`.staging-*`/`.old-*` swept before disk check | T-0015 |
| whispercpp turbo download delegation | T-0007 |
| faster_whisper no local download; apple no-op | T-0008, T-0009 |
| Qwen fast path / incomplete repair | T-0010, T-0014 |
| Qwen download, atomic promote, progress | T-0011 |
| size/sha256 mismatch | T-0012 |
| network/FS/unpack errors, cleanup | T-0013 |
| disk space pre-check | T-0015 |
| read-only cache | T-0016 |
| unsafe archive members / locate dir | T-0017 |
| fallback-model helper | T-0025 |
