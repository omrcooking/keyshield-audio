"""Pure-Python acoustic verifier for KeyShield Audio.

Computes RMS level, peak dBFS, crest factor, and frequency-band energy
distribution across the keystroke-critical spectrum using Goertzel probes.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import math
import struct
import wave


@dataclass(frozen=True)
class AnalysisReport:
    duration_s: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    crest_factor_db: float
    clipped_samples: int
    band_percentages: dict[str, float]


def _goertzel_power(samples: list[float], sample_rate: int, freq_hz: float) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    k = int(0.5 + (n * freq_hz) / sample_rate)
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power / max(1, n))


def _dbfs(value: float) -> float:
    if value <= 1e-9:
        return -180.0
    return 20.0 * math.log10(value)


def analyze_wav(wav_path: str) -> AnalysisReport:
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError("Yalnızca 16-bit PCM WAV dosyaları desteklenir.")

    samples = array.array("h")
    samples.frombytes(raw)
    if struct.pack("<H", 1) != struct.pack("=H", 1):
        samples.byteswap()

    sum_sq = 0.0
    peak = 0.0
    clipped = 0
    mono: list[float] = []
    # Subsample mono buffer for fast Goertzel analysis (max ~2 seconds)
    max_mono = min(n_frames, sample_rate * 2)
    for i in range(n_frames):
        frame_sum = 0.0
        for ch in range(channels):
            s_int = samples[i * channels + ch]
            if abs(s_int) >= 32766:
                clipped += 1
            s = s_int / 32767.0
            sum_sq += s * s
            a = abs(s)
            if a > peak:
                peak = a
            frame_sum += s
        if i < max_mono:
            mono.append(frame_sum / channels)

    total_vals = max(1, n_frames * channels)
    rms = math.sqrt(sum_sq / total_vals)
    rms_db = _dbfs(rms)
    peak_db = _dbfs(peak)
    crest_db = peak_db - rms_db

    # Probe representative frequencies across keystroke-critical bands
    band_freqs = {
        "govde_200_500Hz": [220, 300, 380, 460],
        "orta_500_2000Hz": [600, 900, 1250, 1750],
        "tik_2000_6000Hz": [2300, 3100, 4200, 5400],
        "ust_6000_9000Hz": [6500, 7500, 8500],
    }

    # Windowed Goertzel across short blocks captures transient keystroke energy accurately
    block_size = min(2048, len(mono))
    band_energy: dict[str, float] = {k: 0.0 for k in band_freqs}
    if block_size >= 256:
        step = block_size
        blocks = 0
        for start in range(0, len(mono) - block_size + 1, step):
            block = mono[start : start + block_size]
            for band_name, freqs in band_freqs.items():
                for f in freqs:
                    if f < sample_rate * 0.48:
                        band_energy[band_name] += _goertzel_power(block, sample_rate, f)
            blocks += 1
        if blocks > 0:
            for k in band_energy:
                band_energy[k] /= blocks

    total_energy = sum(band_energy.values())
    if total_energy > 0:
        band_pct = {k: round((v / total_energy) * 100.0, 1) for k, v in band_energy.items()}
    else:
        band_pct = {k: 0.0 for k in band_energy}

    return AnalysisReport(
        duration_s=n_frames / sample_rate,
        sample_rate=sample_rate,
        channels=channels,
        rms_dbfs=round(rms_db, 2),
        peak_dbfs=round(peak_db, 2),
        crest_factor_db=round(crest_db, 2),
        clipped_samples=clipped,
        band_percentages=band_pct,
    )


def format_report(report: AnalysisReport) -> str:
    lines = [
        f"Süre            : {report.duration_s:.2f} sn ({report.sample_rate} Hz, {report.channels} kanal)",
        f"RMS Seviyesi    : {report.rms_dbfs:.2f} dBFS",
        f"Tepe (Peak)     : {report.peak_dbfs:.2f} dBFS",
        f"Crest Faktörü   : {report.crest_factor_db:.2f} dB",
        f"Kırpılan Örnek  : {report.clipped_samples}",
        "Frekans Bandı Enerji Dağılımı:",
        f"  - Gövde / Thock (200–500 Hz)   : %{report.band_percentages['govde_200_500Hz']:.1f}",
        f"  - Orta Bant     (500–2000 Hz)  : %{report.band_percentages['orta_500_2000Hz']:.1f}",
        f"  - Tuş Tıkı      (2000–6000 Hz) : %{report.band_percentages['tik_2000_6000Hz']:.1f}",
        f"  - Üst Harmonik  (6000–9000 Hz) : %{report.band_percentages['ust_6000_9000Hz']:.1f}",
    ]
    return "\n".join(lines)
