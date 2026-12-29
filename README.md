# KeyShield Audio

**Stop AI models from reading your passwords by ear.**

[![CI](https://github.com/omrcooking/keyshield-audio/actions/workflows/ci.yml/badge.svg)](https://github.com/omrcooking/keyshield-audio/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#quick-start)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

> **KeyShield Audio** is a zero-dependency Python defense tool that generates **non-repeating, CSPRNG-randomized masking audio** (band-shaped pink noise + procedural decoy keystrokes) to disrupt deep-learning acoustic side-channel attacks on keyboards.
>
> **Zero keylogger risk:** KeyShield **never** reads, hooks, or logs your real keystrokes.

---

## Why This Exists

Modern deep-learning classifiers trained on keyboard recordings can recover typed characters and passwords from nearby smartphones or video-call microphones with startling accuracy — exploiting both **spectral signatures** (Mel-spectrogram features of each keycap) and **inter-keystroke timing**.

Simply looping a static white-noise WAV file isn't enough:
- Attackers can subtract a repeating template (**template subtraction**).
- Flat white noise is harsh to human ears and wastes energy outside the keystroke transient bands.

**KeyShield Audio** takes a principled acoustic approach:
1. **Non-Repeating CSPRNG Synthesis** — Every chunk is generated fresh with `secrets.SystemRandom`, with gentle amplitude modulation so no static template can be subtracted.
2. **Band-Shaped Pink Noise (`520–8200 Hz`)** — Raises the noise floor where keycap impacts and switch clicks actually carry distinguishing energy.
3. **Procedural Decoy Keystrokes** — Synthesizes realistic **press + release** transients across `mechanical`, `laptop`, `membrane`, or `mixed` profiles with bursty timing and stereo panning to confuse both spectrogram classifiers and onset/timing detectors.
4. **Double-Buffered Playback** — Pre-generates the next unique audio chunk in the background while the current chunk plays, eliminating gaps across native backends (`sounddevice`, `winsound`, `afplay`, `pw-play`, `paplay`, `aplay`, `ffplay`, `play`).

---

## Quick Start

No `pip install` needed — **pure Python 3.10+ standard library**.

```bash
git clone https://github.com/omrcooking/keyshield-audio.git
cd keyshield-audio

# Start default hybrid protection (pink noise + decoy keystrokes)
python3 keyshield.py
```

Or install it as a CLI command (`keyshield`):

```bash
pip install .
keyshield --interactive
```

### Blazing-Fast Native Rust Binary (Recommended)

Zero external crates — compiles in seconds to a single native binary that runs **73× faster** than pure Python:

```bash
cd rust
cargo build --release
./target/release/keyshield --interactive
```

| Implementation | 10 s Stereo 44.1 kHz Synthesis | Dependencies |
|---|---|---|
| **Rust (`--release`)** | **`0.067 s`** (~150× real-time) | **0 crates** |
| Python 3.12 | `4.91 s` (~2× real-time) | 0 packages |

### Common Workflows

```bash
# Toggle protection on/off with Enter before typing a password
python3 keyshield.py --interactive

# High-intensity protection for 15 seconds
python3 keyshield.py --intensity high --duration 15

# Decoy laptop keystrokes only (blends in naturally on calls)
python3 keyshield.py --mode decoy --profile laptop

# Check available native audio backends on your system
python3 keyshield.py --list-backends

# Export a sample WAV and print its frequency-band analysis
python3 keyshield.py --export mask.wav --duration 10 --intensity high --analyze
```

---

## Options

| Flag | Values | Default | Description |
|---|---|---|---|
| `--mode` | `hybrid`, `decoy`, `noise`, **`anti-ai`** | `hybrid` | Masking strategy (`anti-ai` adds non-stationary `120–520 Hz` + `520–8200 Hz` drifting masking, overlapping decoy bursts, spacebar thuds & micro-room reflections) |
| `--profile` | `mixed`, `mechanical`, `laptop`, `membrane` | `mixed` | Synthetic decoy keyboard profile |
| `--intensity` | `low`, `medium`, `high`, `paranoid` | `medium` | Noise floor & decoy click density |
| `--volume` | `0.0` – `1.0` | `0.70` | Output volume |
| `--duration` | seconds | infinite | Stop automatically after N seconds |
| `--sample-rate` | `22050`, `44100`, `48000` | `44100` | Audio sample rate in Hz |
| `--mono` | flag | off | Output mono instead of stereo |
| `--backend` | string | auto | Force a specific playback backend |
| `--interactive` | flag | off | Press Enter to toggle protection on/off |
| `--with-devices` | flag | off | In `--interactive` mode, also turn OFF mic + camera while shielding |
| `--toggle` | flag | off | Toggle camera + microphone privacy shield OFF/ON (bind to a global hotkey) |
| `--privacy-status` | flag | off | Print whether privacy shield is currently active |
| `--install-shortcut` | flag | off | Print OS global hotkey setup instructions for `--toggle` |
| `--dry-run` | flag | off | Simulate mic/camera toggle without changing OS devices |
| `--export` | path | — | Write audio to a WAV file instead of playing |
| `--analyze` | flag | off | Print Goertzel frequency-band analysis report |
| `--analyze-file` | path | — | Analyze any existing 16-bit PCM WAV file |

---

## Measured Acoustic Profile

Sample output from `python3 keyshield.py --export sample.wav --duration 4 --intensity high --mode hybrid --analyze`:

| Metric | Measured Value |
|---|---|
| RMS Level | `-25.81 dBFS` |
| Peak Level | `-4.72 dBFS` |
| Crest Factor | `21.08 dB` |
| Clipped Samples | `0` (soft `tanh` limiter) |
| Body / Thock (`200–500 Hz`) | `52.8%` |
| Mid Band (`500–2000 Hz`) | `27.9%` |
| **Key Click (`2000–6000 Hz`)** | **`16.8%`** |
| Upper Harmonics (`6000–9000 Hz`) | `2.5%` |

---

## Project Layout

```text
keyshield-audio/
├── keyshield.py     # Main CLI entry point
├── synth.py         # Pure-Python pink noise & procedural decoy keystroke synthesizer
├── player.py        # Cross-platform double-buffered playback engine
├── analyze.py       # Goertzel frequency-band & clipping analyzer
├── test_keyshield.py# Unit test suite (non-repeatability, profiles, clipping)
├── pyproject.toml   # Zero-dependency packaging metadata
└── .github/workflows/ci.yml
```

## Running Tests

```bash
python3 -m unittest -v test_keyshield.py
```

---

## Threat Model & Honest Limitations

### Defending Against Native-Audio / Agentic AI (e.g., GPT-6.3 Astra)
In December 2026, multimodal models like **GPT-6.3 Astra** introduced direct audio-video perception combined with agentic code execution — meaning an attacker can run spectral-gating/band-pass filters in code, correlate keystroke onset timing, and apply language-model priors to infer typed text.

Use **`--mode anti-ai`** to harden the acoustic channel against these techniques:
- **Closes the `120–520 Hz` chassis/thock onset leak** (blocks band-pass onset isolation).
- **Non-stationary dual-LFO spectral drift** (disrupts Wiener / spectral subtraction scripts).
- **Overlapping decoy bursts + spacebar/Enter heavy thuds** (destroys timing clusters and word-boundary hints).
- **Micro-room early reflections (`4–18 ms`)** (prevents decoy clicks from sounding unnaturally "dry" compared to real microphone audio).

### What Acoustic Masking Cannot Stop
KeyShield Audio raises the bar significantly against **acoustic** keystroke inference, **not** a silver bullet:
- **Visual / camera side channels:** Models like GPT-6.3 Astra can also infer typing/PINs from video of your hands, thumbs, or pen movement. **Cover/disable your webcam** and keep your hands out of frame when entering secrets.
- **Play through speakers, not headphones.** Audio played only in headphones does not mask what an external microphone hears.
- **Mute your mic on calls** (Zoom, Teams, Discord) whenever typing passwords.
- **Prefer passkeys or a password manager with autofill** — the strongest defense is never typing predictable secrets at all.
- KeyShield does not protect against malware, shoulder surfing, or compromised OS input stacks.

## Contributing

Contributions are welcome! Ideas for high-impact PRs:
- Empirical evaluation benchmarks against open-source acoustic keystroke classifiers
- Optional system hotkey toggle without logging any keys
- Real-time adaptive noise shaping tuned to ambient room profiles
- Pre-built binaries / Homebrew tap

## License

Released under the [MIT License](LICENSE).
