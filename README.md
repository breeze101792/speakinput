# Speak Input

Push-to-talk voice transcription that types what you say into the focused field. Think of it as a dictation input method for macOS: hold a key, speak, release, and your words appear where your cursor is.

## Status

v1 — dictation only. Voice commands and live partial transcription are intentionally deferred behind stable interfaces; see [How it works](#how-it-works) below.

## Requirements

- macOS 12+ (Apple Silicon or Intel)
- Python 3.11+
- A working microphone

## Install

```bash
git clone <this-repo> speakinput
cd speakinput
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
# optional: Qwen3-ASR (sherpa-onnx) engine
pip install -e ".[sherpa]"
```

On first run `./start.sh` copies `config.example.toml` to `~/Library/Application Support/speakinput/config.toml` so you have a discoverable starting point. The program also runs fine with no config file at all — every value in `config.example.toml` is the same as the hard-coded default. Edit the copied file to customize, or leave it alone and use CLI flags (`-m`, `-g`, `-P`, `-S`, etc.) to override per-run. The config file is git-ignored; only `config.example.toml` is committed.

`speakinput --tui` opens an interactive terminal editor for `config.toml`; `speakinput -C` opens it in `$VISUAL`/`$EDITOR` instead.

**Want GPU acceleration?** Run `./setup.sh` once after `./start.sh` — it auto-detects your GPU, installs the right runtime, and rebuilds the whisper wheel against the matching backend. See [GPU acceleration](#gpu-acceleration) for what it does and the manual recipe for fine-grained control.

Speak Input then checks whether the configured model file is present. If not, it downloads it from Hugging Face **at startup**, before the push-to-talk listener starts — you will not be surprised by a multi-hundred-MB download in the middle of a recording session. Subsequent runs reuse the cached model and start in seconds.

## Model management

Speak Input supports four STT engines via `[transcribe].engine` in `config.toml`:

| Engine | Package | Models | Notes |
| --- | --- | --- | --- |
| `whispercpp` (default) | `pywhispercpp>=1.5.2` | Whisper `tiny`…`large-v3`, `large-v3-turbo` (+ `-q5_0`, `-q8_0`) | downloads into pywhispercpp's cache (`~/.cache/pywhispercpp/models/`, macOS `~/Library/Application Support/pywhispercpp/models/`) |
| `faster_whisper` | `faster-whisper` | Whisper names incl. `large-v3-turbo` | CTranslate2, downloads from Hugging Face on init |
| `apple` | `pyobjc-framework-Speech` | none (model ignored) | macOS 13+ system recognizer |
| `sherpa_onnx` | `sherpa-onnx>=2.0.4` | `qwen3-asr-0.6b` | Qwen3-ASR-0.6B int8 for EN + ZH; CPU only; first-use download ~838 MiB from GitHub into `~/.cache/speakinput/models/` (macOS `~/Library/Caches/speakinput/models/`) |

By default Speak Input uses the `small` Whisper model (~466 MB, multilingual) so it works for English *and* Chinese out of the box. With two profiles, that single model is loaded once and shared — a typical two-language setup costs ~466 MB resident, not 932 MB. The same sharing applies to `qwen3-asr-0.6b`: one model instance serves both profiles, and the language is applied per press.

Qwen3-ASR (`sherpa_onnx`) ignores `initial_prompt`, `beam_size`, `translate`, and `use_gpu` (the PyPI wheel is CPU-only; `use_gpu = true` prints one warning and uses CPU). Audio is split into consecutive 15 s slices so a long press is not truncated by the model's token budget. If the model is already a Whisper name (or `small` for Qwen), an unavailable optional engine falls back to `whispercpp` with a warning. A missing `sherpa-onnx` package never triggers a Qwen download.

```bash
speakinput -L                     # show the curated list grouped by engine
speakinput -m large-v3-turbo      # pick a different model; downloaded on first use
./start.sh -m qwen3-asr-0.6b      # run Qwen3-ASR for this run (switches engine)
./start.sh --engine sherpa_onnx   # same, remaps profile models to qwen3-asr-0.6b
./start.sh --engine sherpa_onnx -m qwen3-asr-0.6b --save-config  # persist it
```

Example Qwen3-ASR config:

```toml
[transcribe]
engine = "sherpa_onnx"

[profile.primary]
model = "qwen3-asr-0.6b"
language = "en"

[profile.secondary]
key = "cmd_r"
model = "qwen3-asr-0.6b"
language = "zh"
```

If the download fails (no internet, firewall, disk full), Speak Input exits with code 2 and a clear error message — the listener never starts. Fix the underlying problem and re-run.

## GPU acceleration

By default the bundled `pywhispercpp` wheel runs whisper.cpp on the CPU. On Apple Silicon that's fast enough to feel interactive; on x86 Linux with an idle NVIDIA / AMD GPU sitting next to it, CPU-only is much slower than it could be. The startup banner tells you which path is live:

```
[transcribe] cpu (wheel is CPU-only — see README → 'GPU acceleration')
```

If you see `cpu` on Linux and you have a GPU, follow the install instructions below. The rebuild is a one-time per-machine step (5-15 min for the CUDA build, similar for Vulkan). After that, the wheel is GPU-enabled forever — no per-session flag needed, the app auto-detects it.

### Quick setup (recommended)

Run `./setup.sh` once after `./start.sh`. It auto-detects the GPU vendor (via `lspci` on Linux, `system_profiler` on macOS) and the system package manager, installs the right runtime (CUDA toolkit, Vulkan ICD, or CoreML on Apple Silicon), then rebuilds `pywhispercpp` against the matching backend. The script is idempotent — re-running is safe — and is **interactive-only**: it asks before every mutating step at *two* levels, first its own `[y/n/a]` prompt, then the package manager's own `Proceed with installation? [Y/n]` prompt. There is no `--yes` / `--noconfirm` / `-y` flag, by design — the user is asked every time, on every install, and the package manager's prompt is never bypassed. `pip install` always goes into the project's per-host venv (`$VENV_DIR`); the system Python is never touched.

The script also lets you **pick the backend** explicitly. After auto-detection prints `GPU=nvidia, suggested backend=cuda`, you see a prompt like:

```
Which backend? [Enter = cuda, or type one of the letters above]
```

Press Enter to accept the suggestion, or type `v` (Vulkan), `c` (CUDA), `m` (CoreML on macOS), or `cpu` (skip GPU entirely). The vendor (which determines which system packages get installed) is detected automatically; only the backend is up to you. This is useful when:

- The auto-suggested backend is broken on your system (e.g. CUDA 13 vs older whisper.cpp source — pick Vulkan on an NVIDIA box).
- You're on Apple Silicon and want CUDA-style throughput via Metal instead of CoreML.
- You just want to skip GPU on this machine.

```bash
./setup.sh                       # auto-detect, prompt for backend, then prompt for each install
./setup.sh --backend vulkan      # skip the backend prompt, use Vulkan directly
./setup.sh --backend cuda        # force CUDA (e.g. for testing)
./setup.sh --backend cpu         # skip GPU entirely, use the shipped CPU wheel
./setup.sh --dry-run             # preview the plan, no installs (the only way to use it from CI)
```

If `./setup.sh` can't auto-detect (e.g. you're on a headless box, or the GPU is a niche vendor), it'll prompt you for the vendor too. Or fall back to the manual recipe below.

### Pick a backend

| Backend | Best for | Vendor coverage |
|---|---|---|
| **CUDA** (recommended) | NVIDIA GPUs | NVIDIA only |
| **Vulkan** | AMD, Intel, ARM Mali, NVIDIA | Any vendor |
| **CoreML** | macOS Apple Silicon | Apple only |
| **OpenVINO** | Intel CPUs / GPUs / NPUs | Intel only |
| HIP/ROCm | Older AMD discrete | AMD only |

Pick the first row that matches your hardware. CUDA is the fastest on NVIDIA, Vulkan is the universal fallback. (OpenVINO is listed for Intel hardware but is not auto-probed by this app yet — see [v2 follow-ups](#v2-follow-ups-not-in-this-release).)

`./setup.sh` suggests the first row that matches your hardware, but you can override at the backend prompt or via `--backend` — see [Quick setup](#quick-setup-recommended) above. The recipes below are the manual fallback for users who want fine-grained control.

### Install commands (Arch Linux)

For **NVIDIA / CUDA** (the recommended path for the user's RTX 4060 Ti):

```bash
# 1. Install the CUDA toolkit + driver
sudo pacman -S cuda                    # pulls in nvidia-utils + headers

# 2. Rebuild pywhispercpp with CUDA support. The GGML_CUDA=1 env
#    var tells the build system to link against cuBLAS. Use --no-cache
#    so pip doesn't reuse the CPU wheel's cached sdist.
GGML_CUDA=1 pip install --force-reinstall --no-cache \
    git+https://github.com/absadiki/pywhispercpp

# 3. Verify the next startup banner says
#    [transcribe] cuda (GPU 0, flash_attn=on)
```

For **Vulkan** (any vendor — works on AMD, Intel, ARM, NVIDIA):

```bash
# 1. Install the vendor driver + the vendor-neutral loader
sudo pacman -S vulkan-icd-loader
sudo pacman -S nvidia-utils             # NVIDIA; vulkan-radeon for AMD,
                                        # vulkan-intel for Intel, vulkan-mali for ARM

# 2. Rebuild pywhispercpp with Vulkan support
GGML_VULKAN=1 pip install --force-reinstall --no-cache \
    git+https://github.com/absadiki/pywhispercpp

# 3. Verify
vulkaninfo --summary                    # should list your GPU
# [transcribe] vulkan (GPU 0, flash_attn=on)
```

For **macOS / CoreML** (Apple Silicon Macs — fastest on M1/M2/M3):

```bash
# Run on the Mac itself; the wheel needs Apple's toolchain.
WHISPER_COREML=1 pip install --force-reinstall --no-cache \
    git+https://github.com/absadiki/pywhispercpp
```

### Per-session controls

Once the wheel is GPU-enabled, the app auto-detects and uses it. You can override per-session without editing `config.toml`:

```bash
./start.sh --gpu                # force GPU on (warns if wheel is CPU-only)
./start.sh --no-gpu             # force CPU (useful for power-saving on laptops)
./start.sh --gpu-device 1       # use the second GPU when multiple are present
./start.sh --threads 16         # use 16 CPU threads for the CPU path
./start.sh --help               # start.sh usage, including these flags
./start.sh --cli-help           # speakinput's own argparse help
```

Or in `config.toml`:

```toml
[transcribe]
use_gpu = "auto"    # true | false | "auto"  (default: auto = use GPU if wheel has it)
gpu_device = 0      # GPU index, default 0
n_threads = 0       # CPU threads for the CPU path (0 = auto)
```

### V2 follow-ups (not in this release)

- **OpenVINO detection.** Intel's vendor stack (works on Intel CPUs, GPUs, and NPUs) needs a different probe than CUDA/Vulkan because the OpenVINO backend is loaded as a separate `use_openvino=True` path in pywhispercpp. Tracked but not implemented; the README documents the install path for users who want it now.
- **Per-profile GPU device selection** (e.g. GPU 0 for English, GPU 1 for Chinese, on a multi-GPU workstation).
- **CoreML / Apple Neural Engine** is the macOS equivalent of GPU and would be 5-10x faster than the current CPU path on M-series Macs. The probe code already lists `metal` / `coreml` strings as a recognized backend; just needs a `WHISPER_COREML=1` install step documented.
- **An `install-gpu.sh` helper** that auto-detects the GPU vendor via `lspci` and runs the right command. Easy follow-up. *(Shipped as `./setup.sh` — this follow-up is done.)*

## Speech gate

Unless `silence_threshold = 0`, every recording passes two gates before whisper sees it:

1. **Absolute floor.** If the buffer's RMS is below `silence_threshold`, nothing reached the mic at all — the press is dropped and counted toward the dead-mic warning (see [Troubleshooting](#troubleshooting)).
2. **Speech activity.** A buffer can clear the absolute floor and still contain no speech: a fan, an air conditioner, a keyboard click, a tap on the desk. A whole-buffer mean RMS cannot tell those apart from a voice — one click is enough to lift the mean — so the buffer is split into 20ms frames, the noise floor is estimated from the buffer itself (10th percentile of the frame RMS values, ignoring frames that are exactly zero so a muted device cannot zero it out), and every frame at least `vad_noise_margin` times that floor counts as speech. The press is dropped unless the speech totals `vad_min_speech_ms` *and* contains one unbroken run of 60ms, which is what rejects clicks: a click energises one or two frames, and two clicks in one press would otherwise add up to the length of a word.

This is a short-time energy VAD, not a neural one: it needs no extra model and costs microseconds. It relies on speech varying in level (10-20dB between syllables) while noise does not, which is what lets it reject room tone *louder* than `silence_threshold`. The trade-off is that a signal varying by less than about 6dB never counts as speech, however loud: a hum, a test tone, or a voice flattened by heavy AGC. Normal speech, including a raised voice, is far more modulated than that.

```toml
[audio]
silence_threshold = 0.005  # absolute floor; 0 disables both gates
vad_noise_margin = 2.0     # a frame must be this many times the
                           # estimated noise floor to count as speech.
                           # 2.0 is 6dB. Raise in a noisy room,
                           # lower toward 1.5 for quiet speech.
vad_min_speech_ms = 80     # accumulated speech needed before
                           # transcribing. A click is 20-40ms.
```

Run with `-d/--debug` to print the measured noise floor and speech duration for each press that reaches the gate; that is how you pick a value for your room. `-D/--diagnose` records two seconds once and prints the same numbers plus a verdict.

```
[debug] speech gate: noise_floor=0.0213, speech=140ms, min=80ms
[debug] speech gate: 20ms of speech above the noise floor (< 80ms min), skipping transcribe
```

## Auto-stop on silence

By default Speak Input stops the recording **when you release the key** — no auto-stop watchdog. If you set `auto_stop_seconds` to a positive value (e.g. `0.8`), the program stops the recording automatically after that many seconds of consecutive silence while you're holding the key, so you don't have to time the release. Two things are wired together:

- **Trailing-silence trim** runs on every release, whether manual or auto. The audio buffer is walked backwards in 30ms hops and any trailing silent portion is dropped, so whisper doesn't see a long silent tail (a real source of hallucinated filler text).
- **Auto-stop watchdog** is a small background thread that polls the recorder's live RMS at ~20Hz. When the configured number of seconds of sub-threshold audio passes, it synthesizes a release for the active profile.

`auto_stop_seconds` and `silence_threshold` are both under `[audio]`:

```toml
[audio]
silence_threshold = 0.005   # absolute floor: below this counts as
                            # "silence". 0 disables both gates.
vad_noise_margin = 2.0      # speech gate: frames must be this many
                            # times the buffer's noise floor to count
                            # as speech. Raise in a noisy room.
vad_min_speech_ms = 80      # accumulated speech needed to transcribe
auto_stop_seconds = 0       # auto-stop after this many seconds of
                            # silence. 0 disables; you release the key
                            # yourself. Set to e.g. 0.8 to enable.
dead_mic_consecutive = 3    # warn after this many consecutive *held*
                            # recordings come back silent (see
                            # Troubleshooting → "Microphone produces no
                            # sound"). 0 disables the warning.
```

Both have CLI overrides: `-S/--silence-threshold` and `-A/--auto-stop-seconds`. The speech-gate knobs are config-file only. Lower `auto_stop_seconds` for snappier response; raise it if the watchdog is chopping mid-sentence pauses. The default is `0` — opt in by editing `config.toml` or passing `-A 0.8`.

When auto-stop fires, the release path runs the same as a manual release: same buffer-trim step, same two gates, same transcriber. The only difference is who flipped the bit.

### Multi-sentence sessions: chunked re-arm

When `auto_stop_seconds > 0`, auto-stop doesn't end the session. If you keep holding the key, the captured sentence is trimmed, transcribed, and typed — and a fresh watchdog is armed for the **next** sentence. You can dictate a whole paragraph in one key-hold; each sentence lands at the cursor as soon as the silence gap tells the system you're done with it. When you finally release the key, whatever audio was buffered during the last transcribe gets drained and processed as a final chunk, then the recorder tears down. The previous chunk's text is automatically included in the next chunk's `initial_prompt` so multi-sentence dictation stays continuous (see [Continuity hint](#continuity-hint) below).

## Continuity hint

Whisper's `initial_prompt` is re-evaluated at the start of every transcription. By default Speak Input feeds it a layered prompt built from three sources, in order:

1. **Configured lexical bias** — the `initial_prompt` you set per profile in `config.toml` (or with `-P` on the command line). The default is the embedded-software-engineer vocabulary bank. Static; never changes.
2. **Across-press hint** — the most recent successful transcription, if the gap between presses is under `prev_clip_window_seconds` (default **30s**). When you start a new press within half a minute of finishing the last one, the previous text is appended to the prompt. Whisper treats it as a topic hint, so technical terms and style from the previous sentence are more likely to carry over.
3. **Within-press chunk** — the previous auto-stopped chunk's text from the **same** key-hold. Always used, regardless of the across-press window, because mid-press chunks are by definition part of the same thought.

The three sources are concatenated and the result is capped at 400 characters (well under whisper's 224-token prompt limit) — long previous clips are truncated from the end first, and the within-press chunk is dropped first if everything still overflows.

Disable the across-press hint by setting `prev_clip_window_seconds = 0` in `config.toml`. The within-press chunk hint has no config gate — it's part of the same-press auto-stop contract.

## Two profiles, one key per language

Speak Input runs **one or two profiles**. A profile binds one hotkey to one STT setup (model + language + prompt). The typical setup is two profiles, so a single key speaks one language and the model never has to guess:

| Profile   | Default key                    | Default language | Default model |
| --------- | ------------------------------ | ---------------- | ------------- |
| primary   | `alt_r` (macOS) / `ctrl_r` (Linux/Windows) | `auto`  | `small`       |
| secondary | `cmd_r` (macOS) / `cmd_r` (Linux/Windows, pynput maps to Super) | `zh`    | `small`       |

Hold the primary key, speak English, release → English text. Hold the secondary key, speak Chinese, release → Chinese text. Whisper never runs the language-ID pass because the language is already pinned per key.

To use only one language, delete the entire `[profile.secondary]` block in `config.toml` — the right-alt key keeps working, the right-cmd key is not wired, and only the primary model is loaded into RAM.

The two profiles can share the same model file. The default uses `small` (multilingual) for both, and Speak Input loads it into RAM **once** — the `WhisperCppTranscriber` instance is shared between profiles. To speed up the English path, set `primary.model = "small.en"` (note: the secondary profile's language must then be `en` or `auto` to keep the model valid). With one shared `small` model the program uses ~466 MB resident; with `small.en` for English + `small` for Chinese it's ~932 MB.

## Languages

The language is set **per profile**:

```toml
[profile.primary]
language = "auto"   # or "en"

[profile.secondary]
language = "zh"
```

| Value   | What it does                                                | Pairs with                          |
| ------- | ----------------------------------------------------------- | ----------------------------------- |
| `auto`  | Detect the spoken language per utterance (primary default)  | multilingual models (`tiny`/`base`/`small`/`medium`) |
| `en`    | Force English (faster, more accurate than auto for English) | any model                           |
| `zh`    | Force Chinese (Mandarin, secondary default)                 | multilingual models only           |
| `ja`    | Force Japanese                                              | multilingual models only           |

The trade-off with `auto`: it runs the language identifier on the first 30s of every recording, which adds a small latency hit and is slightly less accurate than explicitly stating the language. With a two-profile setup, you almost never need `auto` — the secondary profile pins `zh` and the primary pins `en` (or `auto` if you want to mix English with occasional other languages). Explicit `language` per profile is the whole point of having two keys.

English-only models (`tiny.en`, `base.en`, `small.en`) are faster but cannot do Chinese. If you set `language = "zh"` on a profile whose model is English-only, Speak Input will refuse to start with a clear error. The same goes the other way: `base.en` paired with `language = "en"` is fine, but `base.en` paired with `language = "auto"` is also allowed and just runs the language ID with an English-only encoder.

## Initial prompt (vocabulary biasing)

`initial_prompt` is set **per profile** in `config.toml` (or `-P` / `--initial-prompt` on the command line, which overrides the primary profile's prompt). It primes whisper's decoder with a fixed text fragment at the start of every transcription. This is a **lexical prior** — it biases the model toward specific vocabulary, but it does not change whisper's behavior the way a chat-model system prompt would.

### Shipped default: embedded software engineer

Out of the box, the program uses this bias — covering languages, RTOSes, MCU concepts, peripherals, protocols, build tools, debug, and C/C++ idioms:

```text
C, C++, Rust, assembly, embedded, firmware, kernel, driver,
RTOS, FreeRTOS, Zephyr, syscall, callback,
microcontroller, ARM Cortex, RISC-V, register, peripheral,
clock, PLL, prescaler, watchdog,
ROM, RAM, flash, EEPROM, heap, stack, allocator,
interrupt, ISR, IRQ, exception, fault, hardfault,
scheduler, mutex, semaphore, spinlock, atomic, preemptive,
GPIO, UART, SPI, I2C, I2S, CAN, USB, Ethernet,
ADC, DAC, PWM, timer, DMA, FIFO,
ack, nack, CRC, checksum, parity, packet, frame, payload,
endian, alignment, bitfield,
block, sector, page, erase, program, mount,
gcc, clang, cmake, ninja, linker, cross-compile,
elf, hex, optimization,
GDB, OpenOCD, JTAG, SWD, trace, profiler,
core dump, stack trace, backtrace,
volatile, const, static, inline, extern, weak, packed,
typedef, struct, union, enum, macro, pragma,
void, NULL, nullptr, true, false,
printf, sprintf, malloc, free, memcpy, memset, strlen
```

Why this is the default: in day-to-day embedded dictation, the same words keep coming up — peripheral acronyms, RTOS primitives, build/toolchain terms, fault types. Whisper's raw small model mangles them ("D M A controller", "you art one", "hard fault"). Pre-seeding the decoder with the right tokens fixes almost all of these. If you say *"configure the DMA controller for UART TX"*, the output is now exactly that — no post-edit needed.

The list deliberately avoids product names (STM32, ESP32, …) and `_t` type suffixes (`uint32_t`, etc.) so it stays useful across vendors. See the [full config default](src/speakinput/config.py) if you want to add or remove entries.

If your work isn't embedded, see [Switching to a different domain](#switching-to-a-different-domain) below.

### What it can bias for you

- **Names** that whisper would otherwise misspell: `"Shaowu"`, `"Karpathy"`, product/team names.
- **Acronyms**: `"K8s, SRE, PR, kubectl"`.
- **Technical jargon**: `"kubectl apply -f deployment.yaml"`, `"semver: 1.2.3-rc.1"`.
- **Style hints**: `"Use British English."`, `"Use semicolons."`.

### What it can't do

- **Behavioral directives** ("always be concise"). Whisper doesn't follow instructions; it transcribes.
- **Long passages.** The prompt is tokenized at start; very long prompts hit whisper's 224-token limit and may confuse the decoder for unrelated speech. The default is ~120 tokens, leaving headroom.
- **Generic text.** A prompt like `"hello world"` doesn't help anything and may bias the decoder toward outputting "hello" regardless of what you actually said.

### Switching to a different domain

Set `initial_prompt` in `config.toml` to a comma-separated list of the words you actually say. Some examples:

```toml
# Web / DevOps
initial_prompt = "Kubernetes, K8s, kubectl, Docker, Dockerfile, Helm, Terraform, AWS, S3, EC2, Lambda, CI/CD, GitHub Actions, Grafana, Prometheus, nginx, Postgres, Redis, gRPC, REST, JSON, YAML, semver"

# Data science / ML
initial_prompt = "PyTorch, TensorFlow, NumPy, pandas, scikit-learn, Jupyter, GPU, CUDA, TPU, transformer, attention, embedding, fine-tune, LoRA, RAG, vector database, Weights and Biases"

# Embedded (the default — shown for reference; product names left out
# so the bias stays useful across vendors)
initial_prompt = "C, C++, Rust, RTOS, FreeRTOS, GPIO, UART, SPI, I2C, DMA, ISR, scheduler, mutex, GDB, OpenOCD, JTAG"
```

Or override per-run with `-P`:

```bash
./start.sh -P "kubectl apply -f deployment.yaml, Helm, Terraform, K8s"
```

### Disabling the bias entirely

Set `initial_prompt = ""` in `config.toml` (empty string). Useful if you dictate in mixed/unpredictable domains and don't want any prior pulling the decoder one way or another.

```toml
[profile.primary]
initial_prompt = ""
```

Note: passing `-P ""` on the command line is awkward (the shell swallows the empty argument). Prefer the config file for disabling.

### Verifying the bias is active

Run `./start.sh -d` and look for the startup banner line `profile 1 : ... prompt=set` — that confirms a non-empty `initial_prompt` is reaching the primary profile's transcriber. With `initial_prompt = ""` it reads `prompt=off`. Same for `profile 2` if you have a secondary profile.

## macOS permissions

macOS splits the permissions for what Speak Input does into **two separate gates** in System Settings. This trips up a lot of people because getting one right isn't enough — both are required, and they have to be granted to the same executable.

| What Speak Input does | Permission needed | System Settings path |
| --- | --- | --- |
| **Detect** your push-to-talk key | Input Monitoring | Privacy & Security → Input Monitoring |
| **Send** keystrokes to the focused app | Accessibility | Privacy & Security → Accessibility |

You will know **only** Input Monitoring is granted if the push-to-talk key works for detection but the transcript never appears in your target app (or no warning shows up). The startup log line `pynput.keyboard.Listener WARNING: This process is not trusted!` is the smoking gun for the Accessibility gate.

### Setup

1. Open **System Settings → Privacy & Security**. Scroll down to **Accessibility** and to **Input Monitoring** — there are two separate lists.
2. Click the lock icon and authenticate to make changes.
3. For each of those two lists, click `+` to add an entry. In the file picker, press `Cmd+Shift+.` to reveal hidden files, then navigate to the **python binary inside the venv**:

   ```
   /Volumes/workspace/projects/speakinput/.venv/bin/python3
   ```

   (or `python3.14`, `python3.12` — whichever your venv created). Select it and click **Open**.
4. Toggle the switch **ON** for that entry in each list. Some macOS versions require you to flip the switch, not just add the file.
5. **Log out and back in.** Apple's recent macOS versions often don't honor newly-added Accessibility entries until the next login. A reboot is more reliable.

If the file picker won't let you select the hidden `.venv` python, the fallback is to also grant access to **Terminal.app** (or iTerm, Warp, VS Code — whatever you launched `./start.sh` from). The python process sometimes inherits the parent's permissions. The path is `/Applications/Utilities/Terminal.app`.

### Verifying permissions

Run `./start.sh --debug` and look for the line that says either `This process is not trusted!` (a permission is missing) or nothing of the sort (both gates are open). If you only see the warning about Input Monitoring, you have Accessibility and the warning is benign; if you see the Accessibility-style warning, re-check step 4 above.

### "It worked, then stopped" — TCC resets

macOS sometimes resets these permissions after a macOS update, after major Python upgrades (e.g. 3.13 → 3.14), or after the `.venv` is rebuilt. The venv python path changes, and the old permission entry no longer matches. Re-run steps 3–5 and the issue goes away.

### Sleep, a stuck hotkey, and Ctrl-C

macOS disables the hotkey event tap (CGEventTap) when the machine sleeps, and can also kill it if the tap's callback runs too long. Speak Input defends itself on all three fronts:

- **Tap callbacks are instant.** Recording, transcription, and typing run on a separate worker thread; the OS tap callback just enqueues and returns, so macOS never times the tap out mid-transcribe.
- **Sleep is detected and healed.** A background watcher notices the wall/monotonic clock skew after wake and restarts the hotkey listeners automatically (a dead listener thread is restarted too). If a key was held when the machine slept, the orphaned press is cancelled and its audio discarded — you'd otherwise see every later press ignored as "already busy".
- **Ctrl-C always works.** The first Ctrl-C shuts down cleanly (and closes the audio stream on the main thread, which avoids a CoreAudio deadlock during interpreter exit that used to wedge the process on macOS). If anything ever hangs mid-shutdown, press **Ctrl-C a second time**: it dumps every thread's stack to the terminal and force-exits immediately — include that dump in any bug report.

If the listeners can't be restarted (e.g. the Input Monitoring permission was revoked), you get one clear warning telling you to restart the app — not a silent dead hotkey.

## Linux / Wayland

Speak Input uses a second hotkey listener on Linux that reads the kernel input subsystem directly via `python-evdev`, bypassing pynput's X11-only backend. evdev works on **both** Wayland and X11 (it talks to `/dev/input/eventN`, not the display server), so it's the right choice for every Linux session — no need to inspect `XDG_SESSION_TYPE`. If evdev can't find an accessible keyboard (no `/dev/input` access, not in the `input` group, no keyboard attached), the app falls back to pynput.

No configuration is required to enable this — it's a runtime decision based on actual evdev availability. The startup banner line `[startup] hotkey   : evdev (Linux — reads /dev/input directly)` confirms the evdev backend is active.

### Permissions

The evdev backend reads `/dev/input/eventN` directly, so the user must be able to open those files. On most distros this is handled by membership in the `input` group:

```bash
sudo usermod -aG input $USER
# log out and back in (group membership is applied at login)
```

Verify with `ls -l /dev/input/event*` — your user should be able to `cat` one of them (Ctrl-C to stop). If `/dev/input` doesn't exist at all, you're in a sandboxed/container environment without kernel input devices exposed; this is the runtime's problem, not the program's.

### Text injection (the typing part)

On Wayland, the output side is also auto-detected. Speak Input picks the first available of:

1. **`wtype`** — uses the wlroots `virtual-keyboard-unstable-v1` protocol directly. Daemon-free, works on any wlroots-based compositor (Sway, swayfx, Hyprland, river). Not supported on GNOME or KDE. Install: `pacman -S wtype` (Arch), `apt install wtype` (Debian/Ubuntu). wtype uploads its own keymap, so it types non-ASCII text (Chinese, accents, emoji) directly — no clipboard, and it works in terminals.
2. **`ydotool`** — uinput-based, needs the `ydotoold` daemon. Install: `pacman -S ydotool` (Arch), `apt install ydotool` (Debian), then `systemctl --user enable --now ydotool` to start the daemon. Works on more compositors than wtype, but `ydotool type` only handles ASCII, so non-ASCII text goes through the clipboard and is pasted with `Ctrl+V`. ydotool has no libei support; GNOME's own input-injection path (libei over the RemoteDesktop portal) carries keycodes only, so on GNOME Wayland neither tool can type Chinese — use wtype on a wlroots compositor or an IBus engine there.
3. **`pynput`** — last-resort fallback. Only works through XWayland, so it does nothing useful on a pure-Wayland session; if you see this in the startup banner, install wtype or ydotool.

The startup banner shows the chosen backend. Override with `[inject].backend = "wtype" | "ydotool" | "pynput"` in `config.toml`.

The clipboard path (pynput and ydotool, non-ASCII text only) needs a working clipboard tool. On Wayland that's `wl-copy` / `wl-paste` from the `wl-clipboard` package (`pacman -S wl-clipboard`, `apt install wl-clipboard`). The user's prior clipboard contents are restored after each injection. wtype needs none of this.

### Double-fires with other key-grabbers

The evdev backend does **not** use `EVIOCGRAB` — it observes events while the focused application also receives them, so the user can type normally in other apps while speakinput is running. The trade-off: if another key-grabber is also watching the same device (e.g. `sxhkd`, `kglobalacceld`, or a screen-reader), it will see the same hotkey press and may act on it too. If you see the hotkey fire twice (or other odd behavior), check your other key-grabbers and either disable them for the configured key or pause the other process while dictating.

The right-Super physical key (`cmd_r` on a default Linux profile) may not exist on every keyboard. If the configured `cmd_r` key doesn't trigger, edit `config.toml` and switch the secondary profile's key to something your keyboard has, e.g. `key = "ctrl_r"` (right-Ctrl) or `key = "f12"`.

### v2 follow-ups (not in this release)

- `[hotkey].device_path` config knob for multi-keyboard setups (laptop + external USB). The current auto-detect picks the first keyboard-shaped device it finds; users with multiple keyboards who want a specific one selected will need this.
- Optional `EVIOCGRAB` mode for users who want exclusive device grab (toggle via config). Documented as a non-default because the cost (you can't type anywhere else while speakinput is running) is heavy for a background push-to-talk app.

## Usage

```bash
speakinput                       # run with default config
speakinput -m base.en            # override the model for this run
speakinput -g zh                 # force Chinese transcription
speakinput -g en                 # force English (skips language ID)
speakinput -l                     # show available input devices
speakinput -D                     # record 2s, print audio stats, flag a silent/dead mic
speakinput -n                     # print transcribed text to stderr instead of typing
speakinput -T                     # don't append a space after each transcript
speakinput -c ./my.toml           # use a custom config file
speakinput -d                     # debug mode: log every key event and transcript
```

### All flags

| Short | Long                  | What it does                                    |
| ----- | --------------------- | ----------------------------------------------- |
| `-c`  | `--config PATH`       | Path to config.toml                             |
| `-C`  | `--edit-config`       | Open the config file in `$VISUAL`/`$EDITOR`/`vi` and exit (seeds from `config.example.toml` if missing) |
| `--tui` | `--tui`             | Open an interactive terminal UI to edit the config file and exit (seeds from `config.example.toml` if missing; needs an interactive terminal) |
| `--save-config` | `--save-config` | Save the effective settings (including `--engine` / `-m` / `-g` and other overrides) to the config file and exit |
| `--engine NAME` | `--engine NAME` | Override the STT engine for this run (`whispercpp` / `faster_whisper` / `apple` / `sherpa_onnx`); profile models invalid for the new engine are remapped to its default |
| `-m`  | `--model NAME`        | Override the **primary** profile's model (see `-L`). A model belonging to another engine (e.g. `qwen3-asr-0.6b`) switches to that engine automatically and remaps the other profile |
| `-g`  | `--language CODE`     | Override the **primary** profile's language (`auto` / `en` / `zh` / `ja`) |
| `-l`  | `--list-devices`      | List available input devices and exit           |
| `-L`  | `--list-models`       | List curated models grouped by engine and exit  |
| `-D`  | `--diagnose`          | Record 2s, print audio stats, and flag a silent/dead mic |
| `-n`  | `--no-inject`         | Print transcript to stderr instead of typing it |
| `-d`  | `--debug`             | Log every key event and transcript to stderr    |
| `-t`  | `--trailing-space`    | Append a space after each transcript (default)  |
| `-T`  | `--no-trailing-space` | Don't append a space after each transcript      |
| `-S`  | `--silence-threshold FLOAT` | Skip transcribe when audio RMS is below this floor (0 disables; default 0.005) |
| `-A`  | `--auto-stop-seconds FLOAT` | Auto-stop after this many seconds of silence while the key is held (0 disables; default 0 — release the key yourself). Trailing silence is also trimmed from the buffer before transcribe. See [Auto-stop on silence](#auto-stop-on-silence) |
| `-P`  | `--initial-prompt TEXT` | Override the **primary** profile's `initial_prompt` for this run (default: embedded-software-engineer bias; see [Initial prompt](#initial-prompt-vocabulary-biasing)) |
| `--gpu`  | `--gpu`             | Force GPU acceleration on (warns if the pywhispercpp wheel is CPU-only) |
| `--no-gpu` | `--no-gpu`         | Force CPU (useful for power-saving on laptops)  |
| `--gpu-device N` | `--gpu-device N` | Use GPU index `N` when multiple GPUs are present (default: 0) |
| `--threads N` | `--threads N`     | Number of CPU threads for the CPU path (0 = auto) |
| `--pause-media` / `--no-pause-media` | Toggle pausing playing media on press, resume on release (default: on) |
| `-v`  | `--verbose`           | Enable debug logging from python logging        |

CLI flags apply to the **primary** profile only. The secondary profile is configured in `config.toml` — there's no `--secondary-*` flag by design, since the secondary's whole point is a stable per-machine config.

By default the push-to-talk key is **Right Option (Alt)** on macOS and **Right Ctrl** on Linux/Windows. The choice is platform-aware — Alt is heavily used for menu mnemonics on PC desktops, so the default flips to Right Ctrl there. Hold the key, speak, release. The recognized text is typed into whatever field has focus, **with a trailing space** so the next word doesn't run into the last one. Disable the trailing space with `--no-trailing-space` if you want pure dictation (e.g. when typing into a code editor).

To change the hotkey(s), edit the config:

```toml
[profile.primary]
key = "alt_r"        # alt_r | ctrl_r | cmd_r | shift_r | caps_lock | f12

[profile.secondary]
key = "cmd_r"        # only read if [profile.secondary] is present
```

To change the model and language, edit the per-profile sections:

```toml
[profile.primary]
model = "small"        # see table below; must belong to [transcribe].engine
language = "auto"      # auto | en | zh | ja

[profile.secondary]
model = "small"
language = "zh"
```

| Model    | Size  | Speed (M1) | Languages                |
| -------- | ----- | ---------- | ------------------------ |
| tiny.en  | 75 MB | ~real-time | English (fastest)        |
| base.en  | 142 MB| ~real-time | English                  |
| small.en | 466 MB| ~2x slower | English (best `.en`)     |
| tiny     | 75 MB | ~real-time | multilingual             |
| base     | 142 MB| ~real-time | multilingual             |
| small    | 466 MB| ~2x slower | multilingual (default)   |
| medium   | 1.5 GB| ~5x slower | multilingual             |
| large-v3 | 3.1 GB| slower     | multilingual (best accuracy) |
| large-v3-turbo | ~547–834 MB (q5_0/q8_0) | slower than small | multilingual |
| large-v3-turbo-q5_0 | ~574 MB | CPU-friendly | multilingual (`whispercpp` only) |
| large-v3-turbo-q8_0 | ~874 MB | CPU-friendly, larger | multilingual (`whispercpp` only) |
| qwen3-asr-0.6b | ~1.0 GB unpacked | CPU (sherpa-onnx) | multilingual (en, zh, ja, 30 langs) — `sherpa_onnx` only |

The first time you select a Whisper model, pywhispercpp downloads it to `~/.cache/pywhispercpp/`. `qwen3-asr-0.6b` is downloaded from the sherpa-onnx GitHub release (sha256-verified) into `~/.cache/speakinput/models/`; `faster_whisper` fetches from Hugging Face on init.

## Configuration reference

The shipped `config.example.toml` is the source of truth — every field shown there is also the program's default. Copy it to the user config dir (`./start.sh` does this on first run) and uncomment/edit the lines you care about; anything left out falls back to the default.

```toml
[profile.primary]
key = "alt_r"           # alt_r | ctrl_r | cmd_r | shift_r | caps_lock | f12
                        # Default is platform-aware: alt_r on macOS,
                        # ctrl_r on Linux/Windows.
model = "small"         # whisper.cpp model; see model table below
language = "auto"       # auto | en | zh | ja
beam_size = 1           # 1 = greedy (fastest); up to 10 for higher accuracy
# initial_prompt = ""   # default is an embedded-software-engineer bias;
                        # set to "" to disable. See "Initial prompt" below.

# Optional. Delete the entire [profile.secondary] block to run with
# one key only. Default key is cmd_r; default language is zh.
[profile.secondary]
key = "cmd_r"
model = "small"
language = "zh"
beam_size = 1
# initial_prompt = ""   # per-profile; same bias as primary by default

[audio]
device = null              # null = system default mic; or an integer index from --list-devices
sample_rate = 16000        # whisper expects 16 kHz; do not change
silence_threshold = 0.005  # Absolute RMS floor. Audio below this
                           # counts as silence and feeds the dead-mic
                           # warning; the auto-stop watchdog uses it as
                           # its silence level too. 0 disables the
                           # gate, the speech gate, and the watchdog.
vad_noise_margin = 2.0     # Speech gate: a 20ms frame counts as speech
                           # only when it is this many times the
                           # buffer's own noise floor (2.0 = 6dB).
                           # Raise in a noisy room; lower toward 1.5
                           # for quiet speech.
vad_min_speech_ms = 80     # Accumulated speech needed before
                           # transcribing. A click is 20-40ms.
dead_mic_consecutive = 3   # warn after this many consecutive *held*
                           # recordings come back silent. A single quiet
                           # press is normal; several in a row means the
                           # mic device streams but no signal reaches it
                           # (muted, switched off, or a wedged driver).
                           # Any loud recording resets the count.
                           # 0 disables the dead-mic warning.
auto_stop_seconds = 0      # auto-stop after this many seconds of
                           # continuous silence while the key is held.
                           # Trailing silence is also trimmed from the
                           # buffer before transcribe. 0 disables (you
                           # release the key yourself).
prev_clip_window_seconds = 30  # Reuse the most recent transcription as
                               # an `initial_prompt` hint for the next
                               # press, when the gap between presses is
                               # under this window. The within-press
                               # chunk (across auto-stop chunks) is
                               # always used regardless of this window.
                               # 0 disables the across-press hint.

[inject]
restore_clipboard_ms = 50  # how long to wait before restoring the prior clipboard contents
                           # (only used by the clipboard paths: pynput, ydotool)
trailing_space = true      # append a single space after each transcript
                           # (set false for code editors where you don't want auto-spacing)
```

To customize manually:

```bash
cp config.example.toml ~/Library/Application\ Support/speakinput/config.toml
$EDITOR ~/Library/Application\ Support/speakinput/config.toml
```

## How it works

```
hotkey press   →  look up profile by key  →  AudioRecorder starts capturing
                →  silence watchdog starts polling live RMS
                →  if 0.8s of sub-threshold audio passes → auto-release
                →  if hotkey is released manually first → cancel watchdog
hotkey release →  AudioRecorder stops
              →  trim trailing silence from the buffer (30ms hops)
              →  gate: RMS below the floor -> skip (dead-mic check);
                 no speech above the buffer's noise floor -> skip
              →  profile.transcriber.transcribe(buffer)
              →  the injector types the result (wtype types Unicode directly;
                 the pynput / ydotool backends paste non-ASCII via clipboard)
```

The App keeps a `key → profile` map. When a key fires, the matching profile's transcriber runs (with that profile's language + initial_prompt). When two profiles share a model file, they share a `WhisperCppTranscriber` instance — one model load, ~466 MB resident, two keys.

Three interfaces — `Recorder`, `Transcriber`, `Injector` — are stable seams. v2 will add:

- A `StreamingTranscriber` that consumes `AudioRecorder.chunk_generator()` for partial results while the key is still held (the "overlapped streaming" goal from the original design).
- A `CommandInjector` that interprets the transcription and dispatches to shell or an agent.
- A streaming partial-results UI as you hold the key.

## Troubleshooting

**Microphone produces no sound even though it's detected.** After a few consecutive held recordings come back silent, speakinput prints `[warn] microphone detected but no audio` and flips the menu-bar icon to the ⚠ warning state — the classic dead-mic symptom where the device streams but no signal reaches it. `speakinput -D` also flags this explicitly. First check for a physical mute switch on the mic and confirm no software mute (`pactl set-source-mute @DEFAULT_SOURCE@ 0`). On Linux, restart just the audio driver layer (no reboot):

```bash
systemctl --user restart pipewire pipewire-pulse wireplumber
```

Then verify signal with a short capture: `timeout 4 parec --device=@DEFAULT_SOURCE@ /tmp/m.txt && python3 -c "import array;a=array.array('h');a.frombytes(open('/tmp/m.txt','rb').read());print('peak',max(abs(x) for x in a))"`. A healthy mic shows a peak well above 0 while speaking.

**Key detection works but transcript never appears in the focused app.** This is the Accessibility permission — see the [macOS permissions](#macos-permissions) section. Run with `--debug` to confirm: the `[debug] key press end` and `[debug] transcript: '...'` lines will appear, but the receiving app stays empty. Add the venv python to **Privacy & Security → Accessibility**, log out/in, and try again.

**Nothing happens when I hold the hotkey.** On macOS, check both macOS permissions above. On Linux, verify the user is in the `input` group (see [Linux / Wayland](#linux--wayland)), and that `/dev/input/event*` is readable. Run with `-v` to see debug logs.

**On Linux Wayland, the listener fails to start with "no keyboard device found in /dev/input".** Either the user isn't in the `input` group, or `/dev/input` is empty (sandboxed/container env). See [Linux / Wayland](#linux--wayland).

**On Linux, the hotkey fires twice or other apps also see it.** Another key-grabber is also watching the device. The evdev backend intentionally does not grab exclusively — see the [double-fires](#double-fires-with-other-key-grabbers) note for workarounds.

**Transcription is much slower than on macOS.** The shipped `pywhispercpp` wheel is CPU-only. On Linux x86 that runs whisper.cpp on the CPU cores only, which is much slower than the Apple Silicon M-series path. Rebuild pywhispercpp against CUDA (NVIDIA) or Vulkan (any vendor) — see the [GPU acceleration](#gpu-acceleration) section.

**The startup banner says `cpu (wheel is CPU-only)` even after I ran the install command.** Check the build log for `error: failed to find cuBLAS` (CUDA) or `error: Vulkan headers not found` (Vulkan). The most common cause on Arch is missing the `cuda` / `vulkan-headers` package; the second most common is pip reusing a cached sdist (`--no-cache` fixes that).

**On Linux Wayland, the transcript shows up in debug output but nothing is typed into the focused app.** pynput is X11-only — the output side needs a Wayland-native typing tool. Install `wtype` (preferred, daemon-free) or `ydotool` + start `ydotoold`. See the [Text injection](#text-injection-the-typing-part) section above.

**Chinese (or accented/emoji) text appears in a browser but not in the terminal.** The terminal pastes on `Ctrl+Shift+V`; `Ctrl+V` is readline's `quoted-insert`, so the clipboard path types nothing there. wtype is the only backend that types Unicode directly instead of pasting, so check the startup banner and make sure it says `wtype`. On the ydotool or pynput backends no setting makes Chinese work in a terminal.

**The right-Option hotkey (macOS default) triggers menu mnemonics.** v1 uses `suppress=False` so the key reaches other apps — useful for Alt-Tab, but it can arm menu shortcuts in some apps. v2 will add a `suppress=True` mode for that case. On Linux/Windows the default is Right Ctrl, which has fewer menu-mnemonic conflicts.

**`pywhispercpp` fails to load the model.** Make sure the model name matches exactly (case-sensitive, e.g. `base.en` not `Base.en`). Run `speakinput --diagnose` to surface the error directly.

**Transcription is empty / nonsense.** Try `small` (or `medium`) for noisy environments. Make sure `--list-devices` is showing the right mic; set `[audio].device` to its index.

**The same phrase appears multiple times in the focused field.** Two processes are listening to the hotkey. The app refuses to start a second instance — the new process exits with code 3 and a clear error message pointing at the lockfile. Check `ps aux | grep speakinput` and kill any leftover processes. A common cause is starting the app, getting distracted, then starting it again from another terminal — every instance registers a hotkey listener and your single key release fans out to all of them.

**A random short phrase appears when I didn't say anything / accidentally tapped the hotkey.** Whisper hallucinates on near-empty audio. Two gates are meant to stop it: the absolute floor, then the speech gate (see [Speech gate](#speech-gate)). Run with `-D` and read the `speech gate:` line — it prints the measured noise floor and how much speech it found. If the floor is close to your voice level, raise `[audio].vad_noise_margin` (e.g. `3.0`); if a real word is being dropped, lower it toward `1.5` or lower `vad_min_speech_ms`. Setting `[audio].silence_threshold = 0` disables both gates, and whisper will see every recording, including silence.

**Output contains "DMA", "FreeRTOS", "OpenOCD" etc. that I didn't say.** The shipped `initial_prompt` biases whisper toward embedded-software vocabulary — see [Initial prompt](#initial-prompt-vocabulary-biasing). It's a one-shot token prior: whisper overweights those words because they appear in the seed. If your dictation isn't embedded (or you want mixed/general speech), either set `[profile.primary].initial_prompt = ""` (and the same for `secondary` if you have one) in `config.toml` to disable the bias, or pass a domain-appropriate comma-separated list of the words you actually use. The phantom outputs are strongest right after the prompt tokens, weakest mid-sentence.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Building a release binary

`release.sh` builds a single-file frozen binary with PyInstaller for the **current host** (macOS arm64/x86_64, Linux x86_64). Cross-compiling isn't supported — run it on the host you want to ship for.

```bash
./release.sh             # build into dist/speakinput (~15 MB macOS arm64)
CLEAN=1 ./release.sh     # wipe build/ + dist/ first
./dist/speakinput --list-models
```

The build is reproducible via `speakinput.spec` (the source of truth for hidden imports and excludes). The output `dist/speakinput` is a self-contained binary — no Python install needed on the target host. Whisper models are downloaded on first run into the user's `pywhispercpp` cache, exactly like `pip install` would.

**Distribute** by tarring `dist/speakinput` + `dist/config.example.toml` + `dist/README.md`. The user untars, runs `./speakinput`, and follows the same permission setup as the `pip install` flow. macOS Gatekeeper may reject the unsigned binary on first run — right-click → Open, or sign with `codesign --force --deep --sign - dist/speakinput`.

## License

MIT
