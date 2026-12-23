use std::f64::consts::TAU;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct AnalysisReport {
    pub duration_s: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
    pub crest_factor_db: f64,
    pub clipped_samples: usize,
    pub body_pct: f64,
    pub mid_pct: f64,
    pub click_pct: f64,
    pub upper_pct: f64,
}

fn dbfs(value: f64) -> f64 {
    if value <= 1e-9 {
        -180.0
    } else {
        20.0 * value.log10()
    }
}

fn goertzel_power(samples: &[f64], sample_rate: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    let k = (0.5 + (n as f64 * freq_hz) / sample_rate) as usize;
    let omega = (TAU * k as f64) / (n as f64);
    let coeff = 2.0 * omega.cos();
    let mut s_prev = 0.0;
    let mut s_prev2 = 0.0;
    for &x in samples {
        let s = x + coeff * s_prev - s_prev2;
        s_prev2 = s_prev;
        s_prev = s;
    }
    let power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
    (power / (n.max(1) as f64)).max(0.0)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn analyze_wav(path: &Path) -> Result<AnalysisReport, String> {
    let mut data = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut data))
        .map_err(|e| format!("Failed to read WAV file '{}': {e}", path.display()))?;

    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Invalid WAV file: missing RIFF/WAVE header.".to_string());
    }

    let mut pos = 12usize;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut audio_format: Option<u16> = None;
    let mut pcm_bytes: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
                as usize;
        pos += 8;
        if pos + chunk_size > data.len() {
            return Err("Invalid WAV file: truncated chunk.".to_string());
        }
        let chunk = &data[pos..pos + chunk_size];

        if chunk_id == b"fmt " && chunk.len() >= 16 {
            audio_format = Some(u16::from_le_bytes([chunk[0], chunk[1]]));
            channels = Some(u16::from_le_bytes([chunk[2], chunk[3]]));
            sample_rate = Some(u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]));
            bits_per_sample = Some(u16::from_le_bytes([chunk[14], chunk[15]]));
        } else if chunk_id == b"data" {
            pcm_bytes = Some(chunk);
        }

        pos += chunk_size + (chunk_size & 1);
    }

    let audio_format = audio_format.ok_or_else(|| "Missing fmt chunk in WAV file.".to_string())?;
    let channels = channels.ok_or_else(|| "Missing channel count in WAV file.".to_string())?;
    let sample_rate = sample_rate.ok_or_else(|| "Missing sample rate in WAV file.".to_string())?;
    let bits_per_sample =
        bits_per_sample.ok_or_else(|| "Missing bit depth in WAV file.".to_string())?;
    let pcm = pcm_bytes.ok_or_else(|| "Missing data chunk in WAV file.".to_string())?;

    if audio_format != 1 || bits_per_sample != 16 {
        return Err("Only 16-bit PCM WAV files are supported.".to_string());
    }
    if channels == 0 || sample_rate == 0 {
        return Err("Invalid WAV format: channels and sample rate must be > 0.".to_string());
    }

    let frame_bytes = (channels as usize) * 2;
    let n_frames = pcm.len() / frame_bytes;
    let max_mono = n_frames.min((sample_rate as usize) * 2);

    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f64;
    let mut clipped = 0usize;
    let mut mono = Vec::with_capacity(max_mono);

    for i in 0..n_frames {
        let mut frame_sum = 0.0f64;
        for ch in 0..(channels as usize) {
            let off = i * frame_bytes + ch * 2;
            let s_int = i16::from_le_bytes([pcm[off], pcm[off + 1]]);
            if s_int.saturating_abs() >= 32766 {
                clipped += 1;
            }
            let s = (s_int as f64) / 32767.0;
            sum_sq += s * s;
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            frame_sum += s;
        }
        if i < max_mono {
            mono.push(frame_sum / (channels as f64));
        }
    }

    let total_vals = (n_frames * (channels as usize)).max(1) as f64;
    let rms = (sum_sq / total_vals).sqrt();
    let rms_db = dbfs(rms);
    let peak_db = dbfs(peak);
    let crest_db = peak_db - rms_db;

    let bands: [&[f64]; 4] = [
        &[220.0, 300.0, 380.0, 460.0],
        &[600.0, 900.0, 1250.0, 1750.0],
        &[2300.0, 3100.0, 4200.0, 5400.0],
        &[6500.0, 7500.0, 8500.0],
    ];
    let mut band_energy = [0.0f64; 4];

    let block_size = 2048.min(mono.len());
    if block_size >= 256 {
        let mut blocks = 0usize;
        let sr_f = sample_rate as f64;
        let nyquist_guard = sr_f * 0.48;
        let mut start = 0usize;
        while start + block_size <= mono.len() {
            let block = &mono[start..start + block_size];
            for (bi, freqs) in bands.iter().enumerate() {
                for &f in *freqs {
                    if f < nyquist_guard {
                        band_energy[bi] += goertzel_power(block, sr_f, f);
                    }
                }
            }
            blocks += 1;
            start += block_size;
        }
        if blocks > 0 {
            for e in &mut band_energy {
                *e /= blocks as f64;
            }
        }
    }

    let total_energy: f64 = band_energy.iter().sum();
    let pct = |e: f64| {
        if total_energy > 0.0 {
            round1((e / total_energy) * 100.0)
        } else {
            0.0
        }
    };

    Ok(AnalysisReport {
        duration_s: (n_frames as f64) / (sample_rate as f64),
        sample_rate,
        channels,
        rms_dbfs: round2(rms_db),
        peak_dbfs: round2(peak_db),
        crest_factor_db: round2(crest_db),
        clipped_samples: clipped,
        body_pct: pct(band_energy[0]),
        mid_pct: pct(band_energy[1]),
        click_pct: pct(band_energy[2]),
        upper_pct: pct(band_energy[3]),
    })
}

pub fn format_report(r: &AnalysisReport) -> String {
    format!(
        "Duration        : {:.2} s ({} Hz, {} ch)\n\
         RMS Level       : {:.2} dBFS\n\
         Peak Level      : {:.2} dBFS\n\
         Crest Factor    : {:.2} dB\n\
         Clipped Samples : {}\n\
         Frequency Band Energy Distribution:\n\
         \x20 - Body / Thock (200-500 Hz)   : {:.1}%\n\
         \x20 - Mid Band     (500-2000 Hz)  : {:.1}%\n\
         \x20 - Key Click    (2000-6000 Hz) : {:.1}%\n\
         \x20 - Upper Harm.  (6000-9000 Hz) : {:.1}%",
        r.duration_s,
        r.sample_rate,
        r.channels,
        r.rms_dbfs,
        r.peak_dbfs,
        r.crest_factor_db,
        r.clipped_samples,
        r.body_pct,
        r.mid_pct,
        r.click_pct,
        r.upper_pct
    )
}
