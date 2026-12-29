import glob
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from unittest import mock

from analyze import analyze_wav
import keyshield
from player import MaskPlayer
from synth import AcousticMaskSynthesizer, SynthConfig


class TestKeyShieldAudio(unittest.TestCase):
    def test_chunks_are_non_repeating(self) -> None:
        synth = AcousticMaskSynthesizer(SynthConfig(sample_rate=22050, mode="hybrid", intensity="medium"))
        a = synth.generate_pcm_int16(0.5)
        b = synth.generate_pcm_int16(0.5)
        self.assertEqual(len(a), len(b))
        self.assertNotEqual(a, b, "Masking blocks must never repeat.")

    def test_all_modes_and_profiles_produce_valid_audio(self) -> None:
        for mode in ("hybrid", "decoy", "noise", "anti-ai"):
            for profile in ("mixed", "mechanical", "laptop", "membrane"):
                cfg = SynthConfig(sample_rate=22050, channels=1, mode=mode, profile=profile, intensity="high")
                synth = AcousticMaskSynthesizer(cfg)
                pcm = synth.generate_pcm_int16(0.25)
                expected_bytes = int(22050 * 0.25) * 2
                self.assertEqual(len(pcm), expected_bytes)

    def test_anti_ai_broadband_coverage(self) -> None:
        cfg = SynthConfig(
            sample_rate=44100,
            channels=2,
            mode="anti-ai",
            profile="mixed",
            intensity="high",
            volume=0.80,
        )
        synth = AcousticMaskSynthesizer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "anti_ai.wav")
            synth.export_wav(wav_path, duration_seconds=2.0, chunk_seconds=1.0)
            report = analyze_wav(wav_path)
            self.assertEqual(report.clipped_samples, 0)
            self.assertGreater(report.rms_dbfs, -32.0)
            self.assertGreater(report.band_percentages["body_200_500Hz"], 15.0)
            self.assertGreater(report.band_percentages["mid_500_2000Hz"], 10.0)
            self.assertGreater(report.band_percentages["click_2000_6000Hz"], 5.0)

    def test_export_and_analyze_no_clipping(self) -> None:
        cfg = SynthConfig(
            sample_rate=44100,
            channels=2,
            mode="hybrid",
            profile="mechanical",
            intensity="paranoid",
            volume=0.85,
        )
        synth = AcousticMaskSynthesizer(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "mask.wav")
            synth.export_wav(wav_path, duration_seconds=2.5, chunk_seconds=1.25)
            with wave.open(wav_path, "rb") as wf:
                self.assertEqual(wf.getnchannels(), 2)
                self.assertEqual(wf.getframerate(), 44100)
                self.assertAlmostEqual(wf.getnframes() / 44100, 2.5, places=2)

            report = analyze_wav(wav_path)
            self.assertEqual(report.clipped_samples, 0, "Soft limiter must prevent digital clipping.")
            self.assertGreater(report.rms_dbfs, -40.0, "Masking signal must remain audible.")
            self.assertLessEqual(report.peak_dbfs, 0.0)
            self.assertGreater(report.band_percentages["click_2000_6000Hz"], 5.0)

    def test_silence_and_tiny_durations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            silent_path = os.path.join(tmp, "silent.wav")
            AcousticMaskSynthesizer(SynthConfig(volume=0.0)).export_wav(silent_path, duration_seconds=0.2)
            report = analyze_wav(silent_path)
            self.assertEqual(report.rms_dbfs, -180.0)
            self.assertEqual(report.clipped_samples, 0)

            tiny_path = os.path.join(tmp, "tiny.wav")
            AcousticMaskSynthesizer(SynthConfig(volume=0.6)).export_wav(tiny_path, duration_seconds=0.002)
            tiny_report = analyze_wav(tiny_path)
            self.assertGreater(tiny_report.duration_s, 0.0)

    def test_analyze_rejects_non_16bit_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "8bit.wav")
            with wave.open(bad_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(1)
                wf.setframerate(22050)
                wf.writeframes(b"\x80" * 100)
            with self.assertRaises(ValueError):
                analyze_wav(bad_path)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer(SynthConfig(volume=1.5))
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer(SynthConfig(channels=3))
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer().generate_pcm_int16(0.0)
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer().export_wav("unused.wav", -1.0)

    def test_subprocess_player_double_buffer_and_cleanup(self) -> None:
        if sys.platform.startswith("win"):
            self.skipTest("POSIX fake executable test")

        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = os.path.join(tmp, "aplay")
            with open(fake_bin, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nsleep 0.05\nexit 0\n")
            os.chmod(fake_bin, os.stat(fake_bin).st_mode | stat.S_IXUSR)

            before = set(glob.glob(os.path.join(tempfile.gettempdir(), "keyshield_*.wav")))
            synth = AcousticMaskSynthesizer(SynthConfig(sample_rate=22050, channels=1, intensity="low"))
            with mock.patch("player.detect_backends", return_value=["aplay"]), mock.patch.dict(
                os.environ, {"PATH": tmp + os.pathsep + os.environ.get("PATH", "")}
            ):
                player = MaskPlayer(synth, backend="aplay", chunk_seconds=0.5)
                played = player.run(total_duration=1.1)
                self.assertEqual(played, 3)

            after = set(glob.glob(os.path.join(tempfile.gettempdir(), "keyshield_*.wav")))
            self.assertEqual(after - before, set(), "No temporary WAV files should leak after playback.")

    def test_subprocess_player_stops_cleanly(self) -> None:
        if sys.platform.startswith("win"):
            self.skipTest("POSIX fake executable test")

        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = os.path.join(tmp, "aplay")
            with open(fake_bin, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nsleep 5\nexit 0\n")
            os.chmod(fake_bin, os.stat(fake_bin).st_mode | stat.S_IXUSR)

            synth = AcousticMaskSynthesizer(SynthConfig(sample_rate=22050, channels=1, intensity="low"))
            with mock.patch("player.detect_backends", return_value=["aplay"]), mock.patch.dict(
                os.environ, {"PATH": tmp + os.pathsep + os.environ.get("PATH", "")}
            ):
                player = MaskPlayer(synth, backend="aplay", chunk_seconds=0.5)
                t = threading.Thread(target=player.run, daemon=True)
                t.start()
                threading.Event().wait(0.2)
                player.stop()
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive(), "Player thread must exit cleanly after stop().")

    def test_cli_validation_and_error_handling(self) -> None:
        # Invalid --duration exits cleanly via argparse (exit code 2)
        with self.assertRaises(SystemExit) as ctx:
            keyshield.main(["--export", "out.wav", "--duration", "0"])
        self.assertEqual(ctx.exception.code, 2)

        with self.assertRaises(SystemExit) as ctx:
            keyshield.main(["--duration", "-5"])
        self.assertEqual(ctx.exception.code, 2)

        # Missing --analyze-file returns exit code 1 cleanly without traceback
        res = subprocess.run(
            [sys.executable, "keyshield.py", "--analyze-file", "/tmp/definitely_missing_ks.wav"],
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 1)
        self.assertIn("Error:", res.stderr)
        self.assertNotIn("Traceback", res.stderr)

        # --interactive must fail loudly with exit code 1 if no audio backend exists
        with mock.patch("player.detect_backends", return_value=[]):
            rc = keyshield.main(["--interactive"])
            self.assertEqual(rc, 1)

    def test_privacy_toggle_cycle_and_shortcut_guide(self) -> None:
        from pathlib import Path
        import guard

        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"

            # First toggle engages privacy shield (mic + camera OFF)
            st1, res1 = guard.toggle_privacy(dry_run=True, state_path=state_path)
            self.assertTrue(st1.active)
            self.assertEqual(len(res1), 2)
            self.assertTrue(all(r.ok for r in res1))

            # Reloaded state stays active
            loaded = guard.PrivacyState.load(state_path)
            self.assertTrue(loaded.active)

            # Second toggle restores privacy shield (mic + camera ON)
            st2, res2 = guard.toggle_privacy(dry_run=True, state_path=state_path)
            self.assertFalse(st2.active)
            self.assertTrue(all(r.ok for r in res2))

            guide = guard.format_shortcut_guide()
            self.assertIn("--toggle", guide)
            self.assertIn("GNOME", guide)
            self.assertIn("macOS", guide)
            self.assertIn("AutoHotkey", guide)


if __name__ == "__main__":
    unittest.main()
