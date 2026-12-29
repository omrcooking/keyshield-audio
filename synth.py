"""Pure-Python acoustic masking synthesizer for KeyShield Audio.

Generates non-repeating, band-shaped pink masking noise and realistic decoy
keystroke transients (press + release) using only the Python standard library.
Uses a CSPRNG (secrets.SystemRandom) so an attacker cannot predict or subtract
repeating masking patterns.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import math
import secrets
import struct
import wave
from typing import Literal

Mode = Literal["hybrid", "decoy", "noise", "anti-ai"]
Profile = Literal["mixed", "mechanical", "laptop", "membrane"]
Intensity = Literal["low", "medium", "high", "paranoid"]


@dataclass(frozen=True)
class SynthConfig:
    sample_rate: int = 44100
    channels: int = 2
    mode: Mode = "hybrid"
    profile: Profile = "mixed"
    intensity: Intensity = "medium"
    volume: float = 0.70  # 0.0 - 1.0


@dataclass(frozen=True)
class IntensityParams:
    noise_level: float
    decoy_level: float
    clicks_per_sec: float


INTENSITY_PRESETS: dict[Intensity, IntensityParams] = {
    "low": IntensityParams(noise_level=0.14, decoy_level=0.35, clicks_per_sec=4.0),
    "medium": IntensityParams(noise_level=0.26, decoy_level=0.58, clicks_per_sec=8.5),
    "high": IntensityParams(noise_level=0.40, decoy_level=0.78, clicks_per_sec=14.0),
    "paranoid": IntensityParams(noise_level=0.54, decoy_level=0.92, clicks_per_sec=22.0),
}


class PinkNoiseFilter:
    """Paul Kellet's refined pink-noise IIR filter (-3 dB/oct roll-off)."""

    def __init__(self) -> None:
        self.b0 = 0.0
        self.b1 = 0.0
        self.b2 = 0.0
        self.b3 = 0.0
        self.b4 = 0.0
        self.b5 = 0.0
        self.b6 = 0.0

    def process(self, white: float) -> float:
        self.b0 = 0.99886 * self.b0 + white * 0.0555179
        self.b1 = 0.99332 * self.b1 + white * 0.0750759
        self.b2 = 0.96900 * self.b2 + white * 0.1538520
        self.b3 = 0.86650 * self.b3 + white * 0.3104856
        self.b4 = 0.55000 * self.b4 + white * 0.5329522
        self.b5 = -0.7616 * self.b5 - white * 0.0168980
        pink = self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362
        self.b6 = white * 0.115926
        return pink * 0.11


class OnePoleHighPass:
    """Removes sub-bass rumble so masking energy concentrates in keystroke bands."""

    def __init__(self, cutoff_hz: float, sample_rate: int) -> None:
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        dt = 1.0 / sample_rate
        self.alpha = rc / (rc + dt)
        self.prev_in = 0.0
        self.prev_out = 0.0

    def process(self, x: float) -> float:
        y = self.alpha * (self.prev_out + x - self.prev_in)
        self.prev_in = x
        self.prev_out = y
        return y


class OnePoleLowPass:
    """Softens harsh ultrasonic hiss for ear comfort."""

    def __init__(self, cutoff_hz: float, sample_rate: int) -> None:
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        dt = 1.0 / sample_rate
        self.alpha = dt / (rc + dt)
        self.prev_out = 0.0

    def process(self, x: float) -> float:
        y = self.prev_out + self.alpha * (x - self.prev_out)
        self.prev_out = y
        return y


def _soft_limit(x: float) -> float:
    """Smooth tanh limiter to avoid hard digital clipping."""
    return math.tanh(x * 1.15)


class AcousticMaskSynthesizer:
    """Stateful generator producing continuous, non-repeating PCM audio chunks."""

    def __init__(self, config: SynthConfig | None = None) -> None:
        self.config = config or SynthConfig()
        if not 0.0 <= self.config.volume <= 1.0:
            raise ValueError("volume must be between 0.0 and 1.0.")
        if self.config.channels not in (1, 2):
            raise ValueError("channels must be 1 (mono) or 2 (stereo).")
        if self.config.mode not in ("hybrid", "decoy", "noise", "anti-ai"):
            raise ValueError(f"Invalid mode: {self.config.mode}")
        if self.config.profile not in ("mixed", "mechanical", "laptop", "membrane"):
            raise ValueError(f"Invalid profile: {self.config.profile}")
        if self.config.intensity not in INTENSITY_PRESETS:
            raise ValueError(f"Invalid intensity: {self.config.intensity}")

        self._rng = secrets.SystemRandom()
        sr = self.config.sample_rate
        self._pink_l = PinkNoiseFilter()
        self._pink_r = PinkNoiseFilter()
        self._hp_l = OnePoleHighPass(520.0, sr)
        self._hp_r = OnePoleHighPass(520.0, sr)
        self._lp_l = OnePoleLowPass(8200.0, sr)
        self._lp_r = OnePoleLowPass(8200.0, sr)
        # Low-mid chassis/thock masking band (120-520 Hz) blocks onset band-pass isolation
        self._low_hp_l = OnePoleHighPass(120.0, sr)
        self._low_hp_r = OnePoleHighPass(120.0, sr)
        self._low_lp_l = OnePoleLowPass(520.0, sr)
        self._low_lp_r = OnePoleLowPass(520.0, sr)
        self._phase_drift = 0.0
        self._band_drift_a = 0.0
        self._band_drift_b = 0.0
        self._prev_wl = 0.0
        self._prev_wr = 0.0

    def _pick_profile(self) -> Literal["mechanical", "laptop", "membrane"]:
        if self.config.profile == "mixed":
            return self._rng.choice(("mechanical", "laptop", "membrane"))
        return self.config.profile

    def _synthesize_transient(
        self,
        profile: Literal["mechanical", "laptop", "membrane"],
        is_release: bool,
    ) -> list[float]:
        """Creates a single randomized key press or key release impulse."""
        sr = self.config.sample_rate
        rng = self._rng

        if profile == "mechanical":
            dur_ms = rng.uniform(16.0, 28.0) if is_release else rng.uniform(22.0, 38.0)
            body_freq = rng.uniform(230.0, 460.0)
            click_freq = rng.uniform(2400.0, 5600.0)
            noise_mix = rng.uniform(0.55, 0.85)
            click_decay = rng.uniform(260.0, 520.0)
            body_decay = rng.uniform(95.0, 175.0)
            base_amp = rng.uniform(0.65, 1.0)
        elif profile == "laptop":
            dur_ms = rng.uniform(10.0, 18.0) if is_release else rng.uniform(12.0, 22.0)
            body_freq = rng.uniform(380.0, 760.0)
            click_freq = rng.uniform(3200.0, 6800.0)
            noise_mix = rng.uniform(0.45, 0.72)
            click_decay = rng.uniform(420.0, 800.0)
            body_decay = rng.uniform(160.0, 290.0)
            base_amp = rng.uniform(0.50, 0.85)
        else:  # membrane
            dur_ms = rng.uniform(18.0, 30.0) if is_release else rng.uniform(25.0, 44.0)
            body_freq = rng.uniform(140.0, 310.0)
            click_freq = rng.uniform(1200.0, 2900.0)
            noise_mix = rng.uniform(0.35, 0.60)
            click_decay = rng.uniform(180.0, 360.0)
            body_decay = rng.uniform(75.0, 140.0)
            base_amp = rng.uniform(0.45, 0.80)

        if is_release:
            click_freq *= rng.uniform(1.12, 1.38)
            body_freq *= rng.uniform(1.05, 1.25)
            base_amp *= rng.uniform(0.42, 0.68)

        n_samples = max(64, int(sr * dur_ms / 1000.0))
        out = [0.0] * n_samples
        prev_noise = 0.0
        phase_offset_1 = rng.uniform(0.0, math.tau)
        phase_offset_2 = rng.uniform(0.0, math.tau)
        second_click_at = int(n_samples * rng.uniform(0.10, 0.28))
        has_double_bounce = (not is_release) and (profile == "mechanical") and (rng.random() < 0.35)

        for i in range(n_samples):
            t = i / sr
            attack = 1.0 - math.exp(-t * 2800.0)
            env_click = attack * math.exp(-t * click_decay)
            env_body = attack * math.exp(-t * body_decay)

            white = rng.uniform(-1.0, 1.0)
            # Differentiate slightly to accentuate crisp keycap transient edges
            hp_noise = (white - 0.65 * prev_noise) * 0.72
            prev_noise = white

            click_tone = math.sin(math.tau * click_freq * t + phase_offset_1)
            body_tone = math.sin(math.tau * body_freq * t + phase_offset_2)

            sample = (
                0.78 * env_click * click_tone
                + (noise_mix * 1.15) * env_click * hp_noise
                + 0.24 * env_body * body_tone
            )

            if has_double_bounce and i >= second_click_at:
                tb = (i - second_click_at) / sr
                sample += 0.35 * math.exp(-tb * (click_decay * 1.3)) * hp_noise

            out[i] = sample * base_amp

        return out

    def _apply_micro_room_reflection(self, wave_buf: list[float]) -> list[float]:
        sr = self.config.sample_rate
        delay_samples = max(1, int(sr * self._rng.uniform(0.004, 0.018)))
        decay = self._rng.uniform(0.18, 0.34)
        tail = min(delay_samples, int(sr * 0.020))
        out = wave_buf + [0.0] * tail
        for i in range(delay_samples, len(out)):
            out[i] += out[i - delay_samples] * decay
        return out

    def _synthesize_spacebar_thud(self) -> list[float]:
        sr = self.config.sample_rate
        rng = self._rng
        dur_ms = rng.uniform(35.0, 62.0)
        n_samples = max(128, int(sr * dur_ms / 1000.0))
        body_freq = rng.uniform(115.0, 215.0)
        rattle_freq = rng.uniform(1400.0, 2900.0)
        body_decay = rng.uniform(55.0, 95.0)
        rattle_decay = rng.uniform(180.0, 320.0)
        amp = rng.uniform(0.55, 0.90)
        phase_a = rng.uniform(0.0, math.tau)
        phase_b = rng.uniform(0.0, math.tau)
        out = [0.0] * n_samples
        for i in range(n_samples):
            t = i / sr
            attack = 1.0 - math.exp(-t * 2200.0)
            white = rng.uniform(-1.0, 1.0)
            body = attack * math.exp(-t * body_decay) * math.sin(math.tau * body_freq * t + phase_a)
            rattle = attack * math.exp(-t * rattle_decay) * (
                0.5 * math.sin(math.tau * rattle_freq * t + phase_b) + 0.5 * white
            )
            out[i] = (0.72 * body + 0.28 * rattle) * amp
        return out

    def _add_keystroke_events(
        self,
        left: list[float],
        right: list[float],
        gain: float,
        cps: float,
        anti_ai: bool = False,
    ) -> None:
        sr = self.config.sample_rate
        n_frames = len(left)
        rng = self._rng
        pos = int(rng.uniform(0, sr * 0.12))

        while pos < n_frames:
            mean_gap = 1.0 / max(0.5, cps)
            if rng.random() < (0.35 if anti_ai else 0.22):
                gap_s = rng.uniform(0.015, 0.075)
            else:
                gap_s = rng.expovariate(1.0 / mean_gap)
                gap_s = max(0.015, min(gap_s, 0.28 if anti_ai else 0.65))

            profile = self._pick_profile()
            pan = rng.uniform(-0.80, 0.80) if self.config.channels == 2 else 0.0
            gain_l = gain * math.sqrt(0.5 * (1.0 - pan))
            gain_r = gain * math.sqrt(0.5 * (1.0 + pan))

            if anti_ai and rng.random() < 0.18:
                press = self._synthesize_spacebar_thud()
            else:
                press = self._synthesize_transient(profile, is_release=False)
            if anti_ai:
                press = self._apply_micro_room_reflection(press)
            self._mix_into(left, right, pos, press, gain_l, gain_r)

            release_pos = pos + int(sr * rng.uniform(0.055, 0.140))
            if release_pos < n_frames and rng.random() < 0.85:
                release = self._synthesize_transient(profile, is_release=True)
                if anti_ai:
                    release = self._apply_micro_room_reflection(release)
                self._mix_into(left, right, release_pos, release, gain_l * 0.9, gain_r * 0.9)

            if anti_ai and rng.random() < 0.30:
                overlap_pos = pos + int(sr * rng.uniform(0.006, 0.032))
                if overlap_pos < n_frames:
                    ov = self._synthesize_transient(self._pick_profile(), is_release=False)
                    ov = self._apply_micro_room_reflection(ov)
                    self._mix_into(left, right, overlap_pos, ov, gain_l * 0.72, gain_r * 0.72)

            pos += int(gap_s * sr)

    def _mix_into(
        self,
        left: list[float],
        right: list[float],
        start: int,
        wave_buf: list[float],
        gain_l: float,
        gain_r: float,
    ) -> None:
        end = min(len(left), start + len(wave_buf))
        if self.config.channels == 2:
            for i in range(start, end):
                v = wave_buf[i - start]
                left[i] += v * gain_l
                right[i] += v * gain_r
        else:
            avg_gain = 0.5 * (gain_l + gain_r)
            for i in range(start, end):
                left[i] += wave_buf[i - start] * avg_gain

    def generate_pcm_int16(self, duration_seconds: float) -> bytes:
        """Generates a freshly randomized, non-repeating 16-bit PCM byte buffer."""
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive.")

        sr = self.config.sample_rate
        n_frames = int(sr * duration_seconds)
        channels = self.config.channels
        preset = INTENSITY_PRESETS[self.config.intensity]
        mode = self.config.mode
        anti_ai = mode == "anti-ai"
        rng = self._rng

        left = [0.0] * n_frames
        right = [0.0] * n_frames if channels == 2 else left

        # Layer 1: Band-shaped pink masking noise + presence shimmer (2-6 kHz)
        # In anti-ai mode, add non-stationary low-mid (120-520 Hz) drift masking.
        if mode in ("hybrid", "noise", "anti-ai"):
            if mode == "noise":
                noise_gain = preset.noise_level * 1.25
            elif anti_ai:
                noise_gain = preset.noise_level * 1.15
            else:
                noise_gain = preset.noise_level
            drift_step = math.tau * rng.uniform(0.08, 0.22) / sr
            band_step_a = math.tau * rng.uniform(0.35, 1.15) / sr
            band_step_b = math.tau * rng.uniform(0.65, 1.85) / sr
            shimmer_scale = 0.34 if anti_ai else 0.22
            for i in range(n_frames):
                self._phase_drift += drift_step
                if anti_ai:
                    self._band_drift_a += band_step_a
                    self._band_drift_b += band_step_b
                    mod = 0.72 + 0.28 * math.sin(self._phase_drift) * (0.65 + 0.35 * math.cos(self._band_drift_a))
                else:
                    mod = 0.85 + 0.15 * math.sin(self._phase_drift)

                wl = rng.uniform(-1.0, 1.0)
                shimmer_l = (wl - 0.55 * self._prev_wl) * shimmer_scale
                self._prev_wl = wl
                pink_l = self._pink_l.process(wl)
                sl = self._lp_l.process(self._hp_l.process(pink_l + shimmer_l))
                if anti_ai:
                    low_tilt = 0.55 + 0.45 * math.sin(self._band_drift_b)
                    low_l = self._low_lp_l.process(self._low_hp_l.process(pink_l * 1.45))
                    sl = sl * (0.85 + 0.25 * math.sin(self._band_drift_a)) + low_l * low_tilt
                left[i] += sl * noise_gain * mod

                if channels == 2:
                    wr = rng.uniform(-1.0, 1.0)
                    shimmer_r = (wr - 0.55 * self._prev_wr) * shimmer_scale
                    self._prev_wr = wr
                    pink_r = self._pink_r.process(wr)
                    sr_val = self._lp_r.process(self._hp_r.process(pink_r + shimmer_r))
                    if anti_ai:
                        low_tilt_r = 0.55 + 0.45 * math.cos(self._band_drift_b)
                        low_r = self._low_lp_r.process(self._low_hp_r.process(pink_r * 1.45))
                        sr_val = sr_val * (0.85 + 0.25 * math.cos(self._band_drift_a)) + low_r * low_tilt_r
                    right[i] += sr_val * noise_gain * mod

        # Layer 2: Procedural decoy keystrokes
        if mode in ("hybrid", "decoy", "anti-ai"):
            if mode == "decoy":
                decoy_gain = preset.decoy_level * 1.15
                cps = preset.clicks_per_sec * 1.2
            elif anti_ai:
                decoy_gain = preset.decoy_level * 1.10
                cps = preset.clicks_per_sec * 1.45
            else:
                decoy_gain = preset.decoy_level
                cps = preset.clicks_per_sec
            self._add_keystroke_events(left, right, decoy_gain, cps, anti_ai=anti_ai)

        # Tiny fade-in/out (8 ms) to avoid clicks between streamed chunks
        fade = min(int(sr * 0.008), n_frames // 4)
        for i in range(fade):
            w = i / fade
            left[i] *= w
            left[n_frames - 1 - i] *= w
            if channels == 2:
                right[i] *= w
                right[n_frames - 1 - i] *= w

        vol = self.config.volume
        out_samples = array.array("h", [0]) * (n_frames * channels)
        if channels == 2:
            for i in range(n_frames):
                sl = _soft_limit(left[i] * vol)
                sr_val = _soft_limit(right[i] * vol)
                out_samples[2 * i] = int(max(-1.0, min(1.0, sl)) * 32767)
                out_samples[2 * i + 1] = int(max(-1.0, min(1.0, sr_val)) * 32767)
        else:
            for i in range(n_frames):
                s = _soft_limit(left[i] * vol)
                out_samples[i] = int(max(-1.0, min(1.0, s)) * 32767)

        # Ensure little-endian 16-bit PCM
        if struct.pack("<H", 1) != struct.pack("=H", 1):
            out_samples.byteswap()
        return out_samples.tobytes()

    def export_wav(self, output_path: str, duration_seconds: float, chunk_seconds: float = 2.0) -> str:
        """Writes a freshly generated masking WAV file in memory-friendly chunks."""
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive.")

        remaining = duration_seconds
        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(self.config.channels)
            wf.setsampwidth(2)
            wf.setframerate(self.config.sample_rate)
            while remaining > 0:
                step = min(chunk_seconds, remaining)
                wf.writeframes(self.generate_pcm_int16(step))
                remaining -= step
        return output_path
