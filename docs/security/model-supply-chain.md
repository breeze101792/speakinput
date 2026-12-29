# Security — Model download supply chain

Threat surface: the app downloads a 879 MB archive over the network and
unpacks it; an attacker who can alter the artifact must not be able to
execute code or escape the cache directory.

## Controls

| Risk | Control | Req |
|---|---|---|
| MITM / altered artifact | HTTPS to pinned GitHub URL with redirects restricted to `github.com`, `objects.githubusercontent.com`, `release-assets.githubusercontent.com`; pinned byte size + SHA-256 verified **before** extraction | REQ-STT-025 |
| Archive swaps upstream after release | pinned digest fails closed; update is an explicit code change in `models.py` + `docs/operations/repos.md` | ADR-0002, RISK-0002 |
| Tar-slip / path traversal | reject absolute paths, `..`, symlinks/hardlinks, devices/FIFOs; resolved path must stay under staging root | REQ-STT-028 |
| Partial file treated as valid | atomic rename after verification + required-files check (regular, non-empty, non-symlink); `.part`/staging cleaned on any failure | REQ-STT-024, REQ-STT-026 |
| Symlink attack on cache dir | write only under `user_cache_dir("speakinput")/models`; staging is `tempfile.mkdtemp` (0700); `.part` opened `O_CREAT|O_EXCL|O_NOFOLLOW` mode `0600`; required files checked with `lstat` (regular only) | IF-0003 |
| Unpacked code execution | archive contains only ONNX/tokenizer/README/test wavs; extracted members are never executed; rejected link/device members | REQ-STT-028 |
| Disk exhaustion | free-space check before download; download aborts on `Content-Length` or streamed bytes exceeding the pinned size; next-start sweep cleans stale transients | REQ-STT-023 |
| Pre-existing tampered cache dir | local cache is user-owned/trusted; a pre-existing complete dir is accepted by required-file check only (not re-hashed) | REQ-STT-026 |

Known limitation: the download is bounded by `spec.size` but a server that
stalls before finishing is handled by the 30 s socket timeout; the fixed
free-space reserve covers the verified size, not arbitrary server data
because oversize data is rejected and `.part` removed.

## Trust boundaries

- Model weights are loaded by the sherpa-onnx runtime inside the usual
  Python process. A malicious valid ONNX/TLS-trusted artifact is out of the
  pinned-hash threat model.
- No credentials, no cookies, no query tokens are sent in the download.
- No new inbound surface: nothing listens on a socket.

## Residual risks

- Upstream release tag `asr-models` is mutable; the hash pins the exact
  bytes, so any upstream change causes a hard failure rather than silent
  acceptance. Maintainers must re-verify on update (T-0011/T-0036).
- Custom model paths for Whisper (`.bin`) remain outside this manifest;
  unchanged from today.
