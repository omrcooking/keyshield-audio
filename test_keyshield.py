import os
import tempfile
import unittest
import wave

from analyze import analyze_wav
from synth import AcousticMaskSynthesizer, SynthConfig


class TestKeyShieldAudio(unittest.TestCase):
    def test_chunks_are_non_repeating(self) -> None:
        synth = AcousticMaskSynthesizer(SynthConfig(sample_rate=22050, mode="hybrid", intensity="medium"))
        a = synth.generate_pcm_int16(0.5)
        b = synth.generate_pcm_int16(0.5)
        self.assertEqual(len(a), len(b))
        self.assertNotEqual(a, b, "Maskeleme blokları tekrar etmemelidir.")

    def test_all_modes_and_profiles_produce_valid_audio(self) -> None:
        for mode in ("hybrid", "decoy", "noise"):
            for profile in ("mixed", "mechanical", "laptop", "membrane"):
                cfg = SynthConfig(sample_rate=22050, channels=1, mode=mode, profile=profile, intensity="high")
                synth = AcousticMaskSynthesizer(cfg)
                pcm = synth.generate_pcm_int16(0.25)
                expected_bytes = int(22050 * 0.25) * 2
                self.assertEqual(len(pcm), expected_bytes)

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
            self.assertEqual(report.clipped_samples, 0, "Yumuşak sınırlayıcı kırpılmayı engellemelidir.")
            self.assertGreater(report.rms_dbfs, -40.0, "Maskeleme sinyali yeterince güçlü olmalıdır.")
            self.assertLessEqual(report.peak_dbfs, 0.0)
            # Energy should cover keystroke click & mid bands meaningfully
            self.assertGreater(report.band_percentages["tik_2000_6000Hz"], 5.0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer(SynthConfig(volume=1.5))
        with self.assertRaises(ValueError):
            AcousticMaskSynthesizer(SynthConfig(channels=3))


if __name__ == "__main__":
    unittest.main()
