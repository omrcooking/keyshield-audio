#!/usr/bin/env python3
"""KeyShield Audio — Akustik klavye dinleme (keystroke side-channel) engelleyici.

Gerçek klavye tuşlarını kesinlikle OKUMAZ veya KAYDETMEZ (sıfır keylogger riski).
Hoparlörden tekrar etmeyen, kriptografik olarak rastgeleleştirilmiş pembe gürültü
ve sahte klavye tıklama sesleri yayarak yapay zeka modellerinin tuş seslerinden
şifre veya metin çıkarmasını zorlaştırır.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

from analyze import analyze_wav, format_report
from player import MaskPlayer, detect_backends
from synth import AcousticMaskSynthesizer, SynthConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keyshield",
        description="Klavye sesinden şifre okuyan AI saldırılarına karşı akustik maskeleme aracı.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Örnek kullanım:\n"
            "  python3 keyshield.py                            # Varsayılan hibrit koruma (Ctrl+C ile durdur)\n"
            "  python3 keyshield.py --intensity high           # Yoğun maskeleme\n"
            "  python3 keyshield.py --mode decoy --profile laptop  # Sadece sahte laptop tuş sesleri\n"
            "  python3 keyshield.py --duration 15              # 15 saniyelik şifre girişi koruması\n"
            "  python3 keyshield.py --export mask.wav --duration 10 --analyze\n"
            "  python3 keyshield.py --interactive              # Enter ile aç/kapat modu\n"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "decoy", "noise"),
        default="hybrid",
        help="Maskeleme modu: hybrid (pembe gürültü + sahte tuş), decoy (sadece sahte tuş), noise (sadece gürültü).",
    )
    parser.add_argument(
        "--profile",
        choices=("mixed", "mechanical", "laptop", "membrane"),
        default="mixed",
        help="Sahte klavye ses profili (varsayılan: mixed).",
    )
    parser.add_argument(
        "--intensity",
        choices=("low", "medium", "high", "paranoid"),
        default="medium",
        help="Koruma yoğunluğu (varsayılan: medium).",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=0.70,
        help="Ses seviyesi 0.0 - 1.0 arası (varsayılan: 0.70).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Saniye cinsinden çalışma süresi (belirtilmezse durdurulana kadar çalışır).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=44100,
        choices=(22050, 44100, 48000),
        help="Örnekleme hızı (varsayılan: 44100 Hz).",
    )
    parser.add_argument(
        "--mono",
        action="store_true",
        help="Stereo yerine mono ses üret.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Kullanılacak ses arka ucu (örn: sounddevice, pw-play, paplay, aplay, afplay, winsound).",
    )
    parser.add_argument(
        "--list-backends",
        action="store_true",
        help="Sistemde bulunan ses oynatma araçlarını listele ve çık.",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Hoparlörde çalmak yerine belirtilen WAV dosyasına kaydet.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="--export veya --analyze-file sonrasında frekans bandı analiz raporu yazdır.",
    )
    parser.add_argument(
        "--analyze-file",
        type=str,
        default=None,
        help="Var olan bir WAV dosyasını analiz edip çık.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Şifre girmeden önce Enter'a basıp maskelemeyi başlat/durdur.",
    )
    return parser


def _print_banner(config: SynthConfig, backend: str | None = None) -> None:
    print("┌────────────────────────────────────────────────────────┐")
    print("│  KeyShield Audio — Akustik Klavye Koruması Aktif       │")
    print("└────────────────────────────────────────────────────────┘")
    print(f"  Mod / Profil : {config.mode} / {config.profile}")
    print(f"  Yoğunluk     : {config.intensity}  |  Ses: %{int(config.volume * 100)}")
    print(f"  Format       : {config.sample_rate} Hz, {'Mono' if config.channels == 1 else 'Stereo'}")
    if backend:
        print(f"  Ses Motoru   : {backend}")
    print("  Gizlilik     : Gerçek klavye tuşları okunmaz / kaydedilmez.")
    print()


def _run_interactive(synth: AcousticMaskSynthesizer, backend: str | None) -> int:
    import threading

    _print_banner(synth.config, backend or "auto")
    print("Kullanım: [Enter] = Maskelemeyi başlat/durdur | [q + Enter] = Çıkış\n")

    active_player: MaskPlayer | None = None
    active_thread: threading.Thread | None = None

    try:
        while True:
            prompt = "[KORUMA AÇIK] Durdurmak için Enter: " if active_player else "[KORUMA KAPALI] Başlatmak için Enter: "
            cmd = input(prompt).strip().lower()
            if cmd in ("q", "quit", "exit", "cik"):
                break

            if active_player is None:
                active_player = MaskPlayer(synth, backend=backend)
                active_thread = threading.Thread(target=active_player.run, daemon=True)
                active_thread.start()
                print("  -> Akustik maskeleme başlatıldı. Şimdi şifrenizi güvenle girebilirsiniz.")
            else:
                active_player.stop()
                if active_thread is not None:
                    active_thread.join(timeout=3.0)
                active_player = None
                active_thread = None
                print("  -> Akustik maskeleme durduruldu.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if active_player is not None:
            active_player.stop()
            if active_thread is not None:
                active_thread.join(timeout=3.0)

    print("KeyShield Audio kapatıldı.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_backends:
        backends = detect_backends()
        if backends:
            print("Kullanılabilir ses arka uçları:", ", ".join(backends))
        else:
            print("Kullanılabilir ses arka ucu bulunamadı. (--export ile WAV üretebilirsiniz)")
        return 0

    if args.analyze_file:
        print(format_report(analyze_wav(args.analyze_file)))
        return 0

    if not 0.0 <= args.volume <= 1.0:
        parser.error("--volume 0.0 ile 1.0 arasında olmalıdır.")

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
        print(f"Maskeleme dosyası üretiliyor: {args.export} ({duration:.1f} sn)...")
        t0 = time.monotonic()
        synth.export_wav(args.export, duration_seconds=duration)
        dt = time.monotonic() - t0
        print(f"Tamamlandı ({dt:.2f} sn): {args.export}")
        if args.analyze:
            print()
            print(format_report(analyze_wav(args.export)))
        return 0

    if args.interactive:
        try:
            return _run_interactive(synth, args.backend)
        except RuntimeError as exc:
            print(f"Hata: {exc}", file=sys.stderr)
            return 1

    try:
        player = MaskPlayer(synth, backend=args.backend)
    except RuntimeError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    _print_banner(config, player.backend)
    if args.duration is not None:
        print(f"{args.duration:.1f} saniye boyunca maskeleme yapılacak... (İptal: Ctrl+C)\n")
    else:
        print("Maskeleme çalışıyor... Durdurmak için Ctrl+C tuşlarına basın.\n")

    def _handle_sigint(signum: int, frame: object) -> None:
        print("\nDurduruluyor...")
        player.stop()

    prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)
    t0 = time.monotonic()
    try:
        chunks = player.run(total_duration=args.duration)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)

    elapsed = time.monotonic() - t0
    print(f"Koruma tamamlandı. Süre: {elapsed:.1f} sn | Üretilen benzersiz blok: {chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
