# CLI user-facing text

All lines go to stderr except `-L/--list-models`, which prints to stdout.

## `-m/--model` and `--engine` help

```
-m, --model NAME      Override the primary profile's model; see -L for the
                      models each engine accepts. A model valid for another
                      engine switches to that engine automatically
                      (default: small)
--engine NAME         Override the STT engine for this run (whispercpp |
                      faster_whisper | apple | sherpa_onnx); profiles whose
                      model is invalid for the new engine are remapped to
                      that engine's default model
```

## `-L/--list-models` output

```
curated models by engine:

whispercpp:
  tiny.en              # English-only
  base.en              # English-only
  small.en             # English-only
  tiny                 # multilingual
  base                 # multilingual
  small                # multilingual
  medium               # multilingual
  large-v3             # multilingual
  large-v3-turbo       # multilingual
  large-v3-turbo-q5_0  # multilingual, quantised
  large-v3-turbo-q8_0  # multilingual, quantised

faster_whisper:
  tiny.en              # English-only
  base.en              # English-only
  small.en             # English-only
  tiny                 # multilingual
  base                 # multilingual
  small                # multilingual
  medium               # multilingual
  large-v3             # multilingual
  large-v3-turbo       # multilingual

apple:
  (model ignored; uses macOS SFSpeechRecognizer)

sherpa_onnx (install with: pip install -e ".[sherpa]"):
  qwen3-asr-0.6b       # multilingual (en, zh, ja), 838 MiB download, CPU only
```

## `--save-config` output

```
config saved: /home/<user>/.config/speakinput/config.toml
```

The saved file is a plain TOML rendering of the effective config (comments
and original ordering are not preserved).

## Model bootstrap lines (sherpa_onnx)

```
checking model qwen3-asr-0.6b...
downloading qwen3-asr-0.6b (838 MiB) from GitHub...
  ... 10% (84 MiB / 838 MiB)
  ...
extracting qwen3-asr-0.6b...
model ready: /home/<user>/.cache/speakinput/models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25
```

On cached fast path only `checking model qwen3-asr-0.6b...` and
`model ready: <dir>` are printed. Progress steps are every 10 %.

## `--check-deps` output

One line per check on stdout, and a `fix:` line after a failure:

```
[deps] ok   numpy: imported
[deps] ok   sounddevice: imported
[deps] ok   pyperclip: imported
[deps] ok   platformdirs: imported
[deps] ok   pynput: imported
[deps] ok   engine:whispercpp: available
[deps] ok   opencc: ready (s2t)
```

Failure example:

```
[deps] FAIL opencc: ModuleNotFoundError: No module named 'opencc'
[deps]      fix: ./start.sh (or pip install -e ".[menu]")
```

Exit 0 when every required check passes, 1 when a required check failed,
2 on a config error (`config error: ...` on stderr). Linux adds an
`evdev` check; `opencc` reports `not needed (zh_conversion=off)` when no
profile converts.

A non-default engine that is unavailable is a warning, not a failure —
the app falls back to whispercpp:

```
[deps] warn engine:sherpa_onnx: sherpa_onnx is not installed (app falls back to whispercpp)
[deps]      fix: pip install -e ".[sherpa]"
```

## Startup banner

The startup summary is printed to stderr inside a box:

```
╭─ speakinput ──────────────────────────────────────────────────────────╮
│  config     : /home/<user>/.config/speakinput/config.toml             │
│  engine     : sherpa_onnx · cpu (sherpa-onnx wheel)                   │
│  models     : loaded 1 into memory (shared: 1 transcriber, 2 profiles)│
│  deps       : ok — numpy, sounddevice, pyperclip, platformdirs, pynput, engine:whispercpp, opencc │
│  audio      : 16000 Hz · device=default                               │
│  gates      : rms<0.005 → skip · speech 80ms @2x noise · auto-stop after off │
│  continuity : across-press hint within 30s (within-press always on)   │
│  inject     : on · trailing_space=True                                │
│  profiles   :                                                         │
│    1  key=alt_r · model=qwen3-asr-0.6b · language=en→English · prompt=set · zh_conversion=traditional │
│    2  key=cmd_r · model=qwen3-asr-0.6b · language=zh→Chinese · prompt=set · zh_conversion=traditional │
╰───────────────────────────────────────────────────────────────────────╯
```

The box width follows the terminal width (fallback 80 columns when not a
TTY, minimum 40): lines wider than the box wrap on word/clause boundaries
with a hanging indent. `[startup] hotkey   : ...` is printed after the box.
The profile model is effective. `language=code` is printed when the
engine-specific value equals the configured code (`auto`, `en`, `zh`, `ja` on
whispercpp); `language=code→mapped` appears only when the engine value
differs (`zh→Chinese` on sherpa, `zh→zh-CN` on apple, `auto→system` on
apple). After a fallback the summary shows `whispercpp` and the fallback
model.

Before the banner, `App.run()` runs the dependency preflight. A failed
check appears inside the frame on its own `deps` line, with the detail
and fix command:

```
│  deps       : FAIL opencc: No module named 'opencc' — fix: ./start.sh (or pip install -e ".[menu]") │
```

A required failure (`FAIL`) prints the frame and exits 2 before model
bootstrap or any listener starts. A non-default engine that is
unavailable is `warn`: the frame prints and the app keeps running with
the whispercpp fallback. On a TTY, `FAIL` is printed in red and `warn` in
yellow; color is off when stderr is not a TTY or `NO_COLOR` is set.

## Warnings

Fallback:

```
[transcribe] engine 'sherpa_onnx' unavailable (sherpa_onnx is not installed); falling back to whispercpp with model 'small'
```

or

```
[transcribe] engine 'sherpa_onnx' unavailable (installed sherpa_onnx has no Qwen3-ASR support (need >=2.0.4)); falling back to whispercpp with model 'small'
```

GPU:

```
[transcribe] warning: sherpa_onnx runs CPU-only (PyPI wheel is CPU-only); ignoring use_gpu
```

## Model errors (stderr, exit 2)

```
model error: unknown model 'qwen3-asr-0.6b' for engine 'whispercpp' (allowed: tiny.en, ..., large-v3-turbo-q8_0)
model error: insufficient disk space for model 'qwen3-asr-0.6b' in /home/u/.cache/speakinput/models: need 2147137879 bytes, 123456789 available
model error: failed to download model 'qwen3-asr-0.6b': <reason>
model error: checksum mismatch for model 'qwen3-asr-0.6b' in /home/u/.cache/speakinput/models: expected sha256 393f8a14..., got <actual>
model error: cannot write model 'qwen3-asr-0.6b' to /path: <reason>
```

Config errors (stderr, exit 1) come from `Config.validate()`:

```
config error: profile.primary.model must be one of ('qwen3-asr-0.6b',) with engine='sherpa_onnx', got 'small'
```
