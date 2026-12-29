#!/usr/bin/env python3
"""KeyShield Audio — Acoustic keystroke side-channel defense.

NEVER reads, hooks, or logs real keyboard input (zero keylogger risk).
Plays non-repeating, CSPRNG-randomized pink masking noise and procedural decoy
keystroke audio through your speakers to disrupt deep-learning acoustic
keystroke inference attacks.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

from analyze import analyze_wav, format_report
from guard import (
    DEFAULT_STATE_FILE,
    PrivacyState,
    engage_privacy,
    format_shortcut_guide,
    release_privacy,
    toggle_privacy,
)
from player import MaskPlayer, detect_backends
from synth import AcousticMaskSynthesizer, SynthConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keyshield",
        description="Defend against AI acoustic keystroke side-channel attacks with non-repeating audio masking.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 keyshield.py                              # Default hybrid masking (Ctrl+C to stop)\n"
            "  python3 keyshield.py --intensity high             # Stronger masking\n"
            "  python3 keyshield.py --mode decoy --profile laptop  # Decoy laptop keystrokes only\n"
            "  python3 keyshield.py --duration 15                # 15-second protected password entry\n"
            "  python3 keyshield.py --export mask.wav --duration 10 --analyze\n"
            "  python3 keyshield.py --interactive                # Press Enter to toggle protection on/off\n"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "decoy", "noise", "anti-ai"),
        default="hybrid",
        help="Masking mode: hybrid (pink noise + decoy clicks), decoy (decoy only), noise (noise only), anti-ai (non-stationary multi-band + overlapping bursts vs multimodal/agentic AI).",
    )
    parser.add_argument(
        "--profile",
        choices=("mixed", "mechanical", "laptop", "membrane"),
        default="mixed",
        help="Synthetic decoy keyboard sound profile (default: mixed).",
    )
    parser.add_argument(
        "--intensity",
        choices=("low", "medium", "high", "paranoid"),
        default="medium",
        help="Masking intensity preset (default: medium).",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=0.70,
        help="Output volume from 0.0 to 1.0 (default: 0.70).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Run duration in seconds (runs until stopped if omitted).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        choices=(22050, 44100, 48000),
        help="Audio sample rate in Hz (default: 44100).",
    )
    parser.add_argument(
        "--mono",
        action="store_true",
        help="Generate mono instead of stereo audio.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Audio backend to use (e.g., sounddevice, pw-play, paplay, aplay, afplay, winsound).",
    )
    parser.add_argument(
        "--list-backends",
        action="store_true",
        help="List available audio playback backends and exit.",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Save generated masking audio to a WAV file instead of playing it.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Print a frequency-band acoustic analysis report after --export.",
    )
    parser.add_argument(
        "--analyze-file",
        type=str,
        default=None,
        help="Analyze an existing 16-bit PCM WAV file and exit.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Toggle acoustic masking on/off by pressing Enter before typing sensitive input.",
    )
    parser.add_argument(
        "--with-devices",
        action="store_true",
        help="In --interactive mode, also mute microphone and disable camera while shielding.",
    )
    parser.add_argument(
        "--toggle",
        action="store_true",
        help="Toggle camera + microphone privacy shield OFF/ON (bind to a global shortcut like Ctrl+Alt+P).",
    )
    parser.add_argument(
        "--privacy-status",
        action="store_true",
        help="Show whether the camera + microphone privacy shield is currently active.",
    )
    parser.add_argument(
        "--install-shortcut",
        action="store_true",
        help="Print OS global hotkey setup instructions for --toggle (GNOME, KDE, macOS, Windows).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate microphone/camera toggle without changing real OS device states.",
    )
    return parser


def _print_banner(config: SynthConfig, backend: str | None = None) -> None:
    print("+--------------------------------------------------------+")
    print("|  KeyShield Audio — Acoustic Keystroke Defense Active   |")
    print("+--------------------------------------------------------+")
    print(f"  Mode / Profile : {config.mode} / {config.profile}")
    print(f"  Intensity      : {config.intensity}  |  Volume: {int(config.volume * 100)}%")
    print(f"  Format         : {config.sample_rate} Hz, {'Mono' if config.channels == 1 else 'Stereo'}")
    if backend:
        print(f"  Audio Backend  : {backend}")
    print("  Privacy        : Zero keylogging — real keystrokes are never read.")
    print()


def _print_device_results(results: list[object]) -> None:
    for r in results:
        tag = "OK" if r.ok else "SKIP"
        print(f"  [{tag}] {r.device}: {r.message}")


def _run_interactive(
    synth: AcousticMaskSynthesizer,
    backend: str | None,
    with_devices: bool = False,
    dry_run: bool = False,
) -> int:
    import threading

    # Fail fast if no audio backend is available so we never falsely report shield ON
    probe_player = MaskPlayer(synth, backend=backend)
    resolved_backend = probe_player.backend

    _print_banner(synth.config, resolved_backend)
    if with_devices:
        print("Device guard : Microphone + camera will turn OFF while shield is ON.\n")
    print("Controls: [Enter] = Toggle masking on/off | [q + Enter] = Quit\n")

    active_player: MaskPlayer | None = None
    active_thread: threading.Thread | None = None
    devices_engaged = False

    try:
        while True:
            prompt = "[SHIELD ON]  Press Enter to stop: " if active_player else "[SHIELD OFF] Press Enter to start: "
            cmd = input(prompt).strip().lower()
            if cmd in ("q", "quit", "exit"):
                break

            if active_player is None:
                if with_devices:
                    _, results = engage_privacy(dry_run=dry_run)
                    _print_device_results(results)
                    devices_engaged = True
                active_player = MaskPlayer(synth, backend=resolved_backend)
                active_thread = threading.Thread(target=active_player.run, daemon=True)
                active_thread.start()
                print("  -> Acoustic masking started. Safe to type sensitive credentials.")
            else:
                active_player.stop()
                if active_thread is not None:
                    active_thread.join(timeout=3.0)
                active_player = None
                active_thread = None
                if devices_engaged:
                    _, results = release_privacy(dry_run=dry_run)
                    _print_device_results(results)
                    devices_engaged = False
                print("  -> Acoustic masking stopped.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if active_player is not None:
            active_player.stop()
            if active_thread is not None:
                active_thread.join(timeout=3.0)
        if devices_engaged:
            _, results = release_privacy(dry_run=dry_run)
            _print_device_results(results)

    print("KeyShield Audio closed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.install_shortcut:
        print(format_shortcut_guide())
        return 0

    if args.privacy_status:
        st = PrivacyState.load(DEFAULT_STATE_FILE)
        print("Privacy shield: ACTIVE (mic/camera OFF)" if st.active else "Privacy shield: INACTIVE (normal)")
        return 0

    if args.toggle:
        st, results = toggle_privacy(dry_run=args.dry_run)
        if st.active:
            print("Privacy Shield: ON (password-entry mode — devices turned OFF)")
        else:
            print("Privacy Shield: OFF (devices restored)")
        _print_device_results(results)
        return 0

    if args.list_backends:
        backends = detect_backends()
        if backends:
            print("Available audio backends:", ", ".join(backends))
        else:
            print("No audio playback backends found. (Use --export to generate a WAV file.)")
        return 0

    if args.analyze_file:
        try:
            print(format_report(analyze_wav(args.analyze_file)))
            return 0
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    if not 0.0 <= args.volume <= 1.0:
        parser.error("--volume must be between 0.0 and 1.0.")

    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be greater than 0.")

    config = SynthConfig(
        sample_rate=args.sample_rate,
        channels=1 if args.mono else 2,
        mode=args.mode,
        profile=args.profile,
        intensity=args.intensity,
        volume=args.volume,
    )
    synth = AcousticMaskSynthesizer(config)

    if args.export:
        duration = args.duration if args.duration is not None else 10.0
        _print_banner(config)
        print(f"Generating masking file: {args.export} ({duration:.1f} s)...")
        t0 = time.monotonic()
        try:
            synth.export_wav(args.export, duration_seconds=duration)
        except (OSError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        dt = time.monotonic() - t0
        print(f"Done ({dt:.2f} s): {args.export}")
        if args.analyze:
            print()
            print(format_report(analyze_wav(args.export)))
        return 0

    if args.interactive:
        try:
            return _run_interactive(
                synth,
                args.backend,
                with_devices=args.with_devices,
                dry_run=args.dry_run,
            )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    try:
        player = MaskPlayer(synth, backend=args.backend)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_banner(config, player.backend)
    if args.duration is not None:
        print(f"Masking active for {args.duration:.1f} seconds... (Press Ctrl+C to stop)\n")
    else:
        print("Masking active... Press Ctrl+C to stop.\n")

    def _handle_sigint(signum: int, frame: object) -> None:
        print("\nStopping...")
        player.stop()

    prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)
    t0 = time.monotonic()
    try:
        chunks = player.run(total_duration=args.duration)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    elapsed = time.monotonic() - t0
    print(f"Protection stopped. Duration: {elapsed:.1f} s | Unique blocks generated: {chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
