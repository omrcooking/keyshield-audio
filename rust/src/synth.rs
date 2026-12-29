use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Hybrid,
    Decoy,
    Noise,
    AntiAi,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Decoy => "decoy",
            Self::Noise => "noise",
            Self::AntiAi => "anti-ai",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "hybrid" => Ok(Self::Hybrid),
            "decoy" => Ok(Self::Decoy),
            "noise" => Ok(Self::Noise),
            "anti-ai" => Ok(Self::AntiAi),
            _ => Err(format!(
                "Invalid mode: {s} (expected: hybrid, decoy, noise, anti-ai)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Mixed,
    Mechanical,
    Laptop,
    Membrane,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::Mechanical => "mechanical",
            Self::Laptop => "laptop",
            Self::Membrane => "membrane",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "mixed" => Ok(Self::Mixed),
            "mechanical" => Ok(Self::Mechanical),
            "laptop" => Ok(Self::Laptop),
            "membrane" => Ok(Self::Membrane),
            _ => Err(format!(
                "Invalid profile: {s} (expected: mixed, mechanical, laptop, membrane)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intensity {
    Low,
    Medium,
    High,
    Paranoid,
}

impl Intensity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Paranoid => "paranoid",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "paranoid" => Ok(Self::Paranoid),
            _ => Err(format!(
                "Invalid intensity: {s} (expected: low, medium, high, paranoid)"
            )),
        }
    }

    fn params(self) -> (f64, f64, f64) {
        // (noise_level, decoy_level, clicks_per_sec)
        match self {
            Self::Low => (0.14, 0.35, 4.0),
            Self::Medium => (0.26, 0.58, 8.5),
            Self::High => (0.40, 0.78, 14.0),
            Self::Paranoid => (0.54, 0.92, 22.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynthConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub mode: Mode,
    pub profile: Profile,
    pub intensity: Intensity,
    pub volume: f64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            sample_rate: 44100,
            channels: 2,
            mode: Mode::Hybrid,
            profile: Profile::Mixed,
            intensity: Intensity::Medium,
            volume: 0.70,
        }
    }
}

impl SynthConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.volume) {
            return Err("volume must be between 0.0 and 1.0.".to_string());
        }
        if self.channels != 1 && self.channels != 2 {
            return Err("channels must be 1 (mono) or 2 (stereo).".to_string());
        }
        if !matches!(self.sample_rate, 22050 | 44100 | 48000) {
            return Err("sample_rate must be 22050, 44100, or 48000.".to_string());
        }
        Ok(())
    }
}

/// Fast Xoshiro256++ PRNG seeded from OS entropy (/dev/urandom on Unix) with
/// RandomState + monotonic time fallback on other platforms. Zero external crates.
struct SecureRng {
    s: [u64; 4],
}

impl SecureRng {
    fn from_os_entropy() -> Self {
        let mut bytes = [0u8; 32];
        let mut filled = false;

        if let Ok(mut f) = File::open("/dev/urandom") {
            if f.read_exact(&mut bytes).is_ok() {
                filled = true;
            }
        }

        if !filled {
            use std::collections::hash_map::RandomState;
            use std::hash::{BuildHasher, Hasher};
            use std::time::{SystemTime, UNIX_EPOCH};

            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15);

            for i in 0..4 {
                let mut h = RandomState::new().build_hasher();
                h.write_u64(nanos.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
                let v = h.finish().to_le_bytes();
                bytes[i * 8..(i + 1) * 8].copy_from_slice(&v);
            }
        }

        let mut s = [0u64; 4];
        for i in 0..4 {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            s[i] = u64::from_le_bytes(chunk);
        }
        if s == [0; 4] {
            s[0] = 0xD1B5_4A32_D192_ED03;
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in [0.0, 1.0)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    #[inline]
    fn expovariate(&mut self, lambda: f64) -> f64 {
        let u = (1.0 - self.next_f64()).max(1e-12);
        -u.ln() / lambda
    }

    #[inline]
    fn reseed(&mut self) {
        let fresh = Self::from_os_entropy();
        for i in 0..4 {
            self.s[i] ^= fresh.s[i];
        }
        if self.s == [0; 4] {
            self.s = fresh.s;
        }
    }
}

/// Paul Kellet's refined pink-noise IIR filter (-3 dB/oct roll-off).
struct PinkNoiseFilter {
    b0: f64,
    b1: f64,
    b2: f64,
    b3: f64,
    b4: f64,
    b5: f64,
    b6: f64,
}

impl PinkNoiseFilter {
    fn new() -> Self {
        Self {
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            b3: 0.0,
            b4: 0.0,
            b5: 0.0,
            b6: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, white: f64) -> f64 {
        self.b0 = 0.99886 * self.b0 + white * 0.0555179;
        self.b1 = 0.99332 * self.b1 + white * 0.0750759;
        self.b2 = 0.96900 * self.b2 + white * 0.1538520;
        self.b3 = 0.86650 * self.b3 + white * 0.3104856;
        self.b4 = 0.55000 * self.b4 + white * 0.5329522;
        self.b5 = -0.7616 * self.b5 - white * 0.0168980;
        let pink =
            self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362;
        self.b6 = white * 0.115926;
        pink * 0.11
    }
}

struct OnePoleHighPass {
    alpha: f64,
    prev_in: f64,
    prev_out: f64,
}

impl OnePoleHighPass {
    fn new(cutoff_hz: f64, sample_rate: u32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz);
        let dt = 1.0 / (sample_rate as f64);
        Self {
            alpha: rc / (rc + dt),
            prev_in: 0.0,
            prev_out: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.alpha * (self.prev_out + x - self.prev_in);
        self.prev_in = x;
        self.prev_out = y;
        y
    }
}

struct OnePoleLowPass {
    alpha: f64,
    prev_out: f64,
}

impl OnePoleLowPass {
    fn new(cutoff_hz: f64, sample_rate: u32) -> Self {
        let rc = 1.0 / (2.0 * PI * cutoff_hz);
        let dt = 1.0 / (sample_rate as f64);
        Self {
            alpha: dt / (rc + dt),
            prev_out: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.prev_out + self.alpha * (x - self.prev_out);
        self.prev_out = y;
        y
    }
}

#[inline]
fn soft_limit(x: f64) -> f64 {
    (x * 1.15).tanh()
}

pub struct AcousticMaskSynthesizer {
    pub config: SynthConfig,
    rng: SecureRng,
    pink_l: PinkNoiseFilter,
    pink_r: PinkNoiseFilter,
    hp_l: OnePoleHighPass,
    hp_r: OnePoleHighPass,
    lp_l: OnePoleLowPass,
    lp_r: OnePoleLowPass,
    low_hp_l: OnePoleHighPass,
    low_hp_r: OnePoleHighPass,
    low_lp_l: OnePoleLowPass,
    low_lp_r: OnePoleLowPass,
    phase_drift: f64,
    band_drift_a: f64,
    band_drift_b: f64,
    prev_wl: f64,
    prev_wr: f64,
}

impl AcousticMaskSynthesizer {
    pub fn new(config: SynthConfig) -> Result<Self, String> {
        config.validate()?;
        let sr = config.sample_rate;
        Ok(Self {
            config,
            rng: SecureRng::from_os_entropy(),
            pink_l: PinkNoiseFilter::new(),
            pink_r: PinkNoiseFilter::new(),
            hp_l: OnePoleHighPass::new(520.0, sr),
            hp_r: OnePoleHighPass::new(520.0, sr),
            lp_l: OnePoleLowPass::new(8200.0, sr),
            lp_r: OnePoleLowPass::new(8200.0, sr),
            // Low-mid chassis/thock masking band (120-520 Hz) blocks onset band-pass isolation
            low_hp_l: OnePoleHighPass::new(120.0, sr),
            low_hp_r: OnePoleHighPass::new(120.0, sr),
            low_lp_l: OnePoleLowPass::new(520.0, sr),
            low_lp_r: OnePoleLowPass::new(520.0, sr),
            phase_drift: 0.0,
            band_drift_a: 0.0,
            band_drift_b: 0.0,
            prev_wl: 0.0,
            prev_wr: 0.0,
        })
    }

    fn pick_profile(&mut self) -> Profile {
        if self.config.profile == Profile::Mixed {
            match self.rng.next_u64() % 3 {
                0 => Profile::Mechanical,
                1 => Profile::Laptop,
                _ => Profile::Membrane,
            }
        } else {
            self.config.profile
        }
    }

    fn synthesize_transient(&mut self, profile: Profile, is_release: bool) -> Vec<f64> {
        let sr = self.config.sample_rate as f64;
        let (dur_ms, mut body_freq, mut click_freq, noise_mix, click_decay, body_decay, mut base_amp) =
            match profile {
                Profile::Mechanical => (
                    if is_release {
                        self.rng.uniform(16.0, 28.0)
                    } else {
                        self.rng.uniform(22.0, 38.0)
                    },
                    self.rng.uniform(230.0, 460.0),
                    self.rng.uniform(2400.0, 5600.0),
                    self.rng.uniform(0.55, 0.85),
                    self.rng.uniform(260.0, 520.0),
                    self.rng.uniform(95.0, 175.0),
                    self.rng.uniform(0.65, 1.0),
                ),
                Profile::Laptop => (
                    if is_release {
                        self.rng.uniform(10.0, 18.0)
                    } else {
                        self.rng.uniform(12.0, 22.0)
                    },
                    self.rng.uniform(380.0, 760.0),
                    self.rng.uniform(3200.0, 6800.0),
                    self.rng.uniform(0.45, 0.72),
                    self.rng.uniform(420.0, 800.0),
                    self.rng.uniform(160.0, 290.0),
                    self.rng.uniform(0.50, 0.85),
                ),
                Profile::Membrane | Profile::Mixed => (
                    if is_release {
                        self.rng.uniform(18.0, 30.0)
                    } else {
                        self.rng.uniform(25.0, 44.0)
                    },
                    self.rng.uniform(140.0, 310.0),
                    self.rng.uniform(1200.0, 2900.0),
                    self.rng.uniform(0.35, 0.60),
                    self.rng.uniform(180.0, 360.0),
                    self.rng.uniform(75.0, 140.0),
                    self.rng.uniform(0.45, 0.80),
                ),
            };

        if is_release {
            click_freq *= self.rng.uniform(1.12, 1.38);
            body_freq *= self.rng.uniform(1.05, 1.25);
            base_amp *= self.rng.uniform(0.42, 0.68);
        }

        let n_samples = ((sr * dur_ms / 1000.0) as usize).max(64);
        let mut out = vec![0.0; n_samples];
        let mut prev_noise = 0.0;
        let phase_offset_1 = self.rng.uniform(0.0, TAU);
        let phase_offset_2 = self.rng.uniform(0.0, TAU);
        let second_click_at = (n_samples as f64 * self.rng.uniform(0.10, 0.28)) as usize;
        let has_double_bounce =
            !is_release && profile == Profile::Mechanical && self.rng.next_f64() < 0.35;

        for (i, slot) in out.iter_mut().enumerate() {
            let t = i as f64 / sr;
            let attack = 1.0 - (-t * 2800.0).exp();
            let env_click = attack * (-t * click_decay).exp();
            let env_body = attack * (-t * body_decay).exp();

            let white = self.rng.uniform(-1.0, 1.0);
            let hp_noise = (white - 0.65 * prev_noise) * 0.72;
            prev_noise = white;

            let click_tone = (TAU * click_freq * t + phase_offset_1).sin();
            let body_tone = (TAU * body_freq * t + phase_offset_2).sin();

            let mut sample = 0.78 * env_click * click_tone
                + (noise_mix * 1.15) * env_click * hp_noise
                + 0.24 * env_body * body_tone;

            if has_double_bounce && i >= second_click_at {
                let tb = (i - second_click_at) as f64 / sr;
                sample += 0.35 * (-tb * (click_decay * 1.3)).exp() * hp_noise;
            }
            *slot = sample * base_amp;
        }
        out
    }

    fn mix_into(
        channels: u16,
        left: &mut [f64],
        right: &mut [f64],
        start: usize,
        wave: &[f64],
        gain_l: f64,
        gain_r: f64,
    ) {
        let end = left.len().min(start + wave.len());
        if channels == 2 {
            for i in start..end {
                let v = wave[i - start];
                left[i] += v * gain_l;
                right[i] += v * gain_r;
            }
        } else {
            let avg_gain = 0.5 * (gain_l + gain_r);
            for i in start..end {
                left[i] += wave[i - start] * avg_gain;
            }
        }
    }

    fn apply_micro_room_reflection(&mut self, wave: &mut Vec<f64>) {
        let sr = self.config.sample_rate as f64;
        let delay_samples = (sr * self.rng.uniform(0.004, 0.018)) as usize;
        let decay = self.rng.uniform(0.18, 0.34);
        let tail = delay_samples.min((sr * 0.020) as usize);
        let orig_len = wave.len();
        wave.resize(orig_len + tail, 0.0);
        for i in delay_samples..wave.len() {
            wave[i] += wave[i - delay_samples] * decay;
        }
    }

    fn synthesize_spacebar_thud(&mut self) -> Vec<f64> {
        let sr = self.config.sample_rate as f64;
        let dur_ms = self.rng.uniform(35.0, 62.0);
        let n_samples = ((sr * dur_ms / 1000.0) as usize).max(128);
        let body_freq = self.rng.uniform(115.0, 215.0);
        let rattle_freq = self.rng.uniform(1400.0, 2900.0);
        let body_decay = self.rng.uniform(55.0, 95.0);
        let rattle_decay = self.rng.uniform(180.0, 320.0);
        let amp = self.rng.uniform(0.55, 0.90);
        let phase_a = self.rng.uniform(0.0, TAU);
        let phase_b = self.rng.uniform(0.0, TAU);
        let mut out = vec![0.0; n_samples];
        for (i, slot) in out.iter_mut().enumerate() {
            let t = i as f64 / sr;
            let attack = 1.0 - (-t * 2200.0).exp();
            let white = self.rng.uniform(-1.0, 1.0);
            let body = attack * (-t * body_decay).exp() * (TAU * body_freq * t + phase_a).sin();
            let rattle = attack * (-t * rattle_decay).exp() * (0.5 * (TAU * rattle_freq * t + phase_b).sin() + 0.5 * white);
            *slot = (0.72 * body + 0.28 * rattle) * amp;
        }
        out
    }

    fn add_keystroke_events(
        &mut self,
        left: &mut [f64],
        right: &mut [f64],
        gain: f64,
        cps: f64,
        anti_ai: bool,
    ) {
        let sr = self.config.sample_rate as f64;
        let channels = self.config.channels;
        let n_frames = left.len();
        let mut pos = self.rng.uniform(0.0, sr * 0.12) as usize;

        while pos < n_frames {
            let mean_gap = 1.0 / cps.max(0.5);
            let gap_s = if self.rng.next_f64() < (if anti_ai { 0.35 } else { 0.22 }) {
                self.rng.uniform(0.015, 0.075)
            } else {
                self.rng.expovariate(1.0 / mean_gap).clamp(0.015, if anti_ai { 0.28 } else { 0.65 })
            };

            let profile = self.pick_profile();
            let pan = if channels == 2 {
                self.rng.uniform(-0.80, 0.80)
            } else {
                0.0
            };
            let gain_l = gain * (0.5 * (1.0 - pan)).sqrt();
            let gain_r = gain * (0.5 * (1.0 + pan)).sqrt();

            let mut press = if anti_ai && self.rng.next_f64() < 0.18 {
                // Inject decoy spacebar/Enter heavy thuds to mask word boundaries & key lengths
                self.synthesize_spacebar_thud()
            } else {
                self.synthesize_transient(profile, false)
            };
            if anti_ai {
                self.apply_micro_room_reflection(&mut press);
            }
            Self::mix_into(channels, left, right, pos, &press, gain_l, gain_r);

            let release_pos = pos + (sr * self.rng.uniform(0.055, 0.140)) as usize;
            if release_pos < n_frames && self.rng.next_f64() < 0.85 {
                let mut release = self.synthesize_transient(profile, true);
                if anti_ai {
                    self.apply_micro_room_reflection(&mut release);
                }
                Self::mix_into(
                    channels,
                    left,
                    right,
                    release_pos,
                    &release,
                    gain_l * 0.9,
                    gain_r * 0.9,
                );
            }

            // Anti-AI mode: occasionally inject an overlapping simultaneous decoy click
            if anti_ai && self.rng.next_f64() < 0.30 {
                let overlap_pos = pos.saturating_add((sr * self.rng.uniform(0.006, 0.032)) as usize);
                if overlap_pos < n_frames {
                    let ov_profile = self.pick_profile();
                    let mut ov = self.synthesize_transient(ov_profile, false);
                    self.apply_micro_room_reflection(&mut ov);
                    Self::mix_into(channels, left, right, overlap_pos, &ov, gain_l * 0.72, gain_r * 0.72);
                }
            }

            pos = pos.saturating_add((gap_s * sr) as usize);
        }
    }

    pub fn generate_pcm_int16(&mut self, duration_seconds: f64) -> Result<Vec<u8>, String> {
        if !(duration_seconds > 0.0 && duration_seconds.is_finite()) {
            return Err("duration_seconds must be positive.".to_string());
        }

        // Mix fresh OS entropy into PRNG state for every chunk
        self.rng.reseed();

        let sr = self.config.sample_rate as f64;
        let n_frames = (sr * duration_seconds) as usize;
        let channels = self.config.channels;
        let (noise_level, decoy_level, cps_base) = self.config.intensity.params();
        let mode = self.config.mode;
        let anti_ai = mode == Mode::AntiAi;

        let mut left = vec![0.0; n_frames];
        let mut right = if channels == 2 {
            vec![0.0; n_frames]
        } else {
            Vec::new()
        };

        // Layer 1: Band-shaped pink masking noise + presence shimmer (2-6 kHz)
        // In AntiAi mode, add non-stationary low-mid (120-520 Hz) drift masking to defeat
        // agentic spectral-gating / band-pass onset isolation scripts.
        if matches!(mode, Mode::Hybrid | Mode::Noise | Mode::AntiAi) {
            let noise_gain = noise_level * match mode {
                Mode::Noise => 1.25,
                Mode::AntiAi => 1.15,
                _ => 1.0,
            };
            let drift_step = TAU * self.rng.uniform(0.08, 0.22) / sr;
            let band_step_a = TAU * self.rng.uniform(0.35, 1.15) / sr;
            let band_step_b = TAU * self.rng.uniform(0.65, 1.85) / sr;
            for i in 0..n_frames {
                self.phase_drift += drift_step;
                let mod_amp = if anti_ai {
                    self.band_drift_a += band_step_a;
                    self.band_drift_b += band_step_b;
                    0.72 + 0.28 * self.phase_drift.sin() * (0.65 + 0.35 * self.band_drift_a.cos())
                } else {
                    0.85 + 0.15 * self.phase_drift.sin()
                };

                let wl = self.rng.uniform(-1.0, 1.0);
                let shimmer_l = (wl - 0.55 * self.prev_wl) * if anti_ai { 0.34 } else { 0.22 };
                self.prev_wl = wl;
                let pink_l = self.pink_l.process(wl);
                let mut sl = self.lp_l.process(self.hp_l.process(pink_l + shimmer_l));
                if anti_ai {
                    let low_tilt = 0.55 + 0.45 * self.band_drift_b.sin();
                    let low_l = self.low_lp_l.process(self.low_hp_l.process(pink_l * 1.45));
                    sl = sl * (0.85 + 0.25 * self.band_drift_a.sin()) + low_l * low_tilt;
                }
                left[i] += sl * noise_gain * mod_amp;

                if channels == 2 {
                    let wr = self.rng.uniform(-1.0, 1.0);
                    let shimmer_r = (wr - 0.55 * self.prev_wr) * if anti_ai { 0.34 } else { 0.22 };
                    self.prev_wr = wr;
                    let pink_r = self.pink_r.process(wr);
                    let mut sr_val = self.lp_r.process(self.hp_r.process(pink_r + shimmer_r));
                    if anti_ai {
                        let low_tilt_r = 0.55 + 0.45 * self.band_drift_b.cos();
                        let low_r = self.low_lp_r.process(self.low_hp_r.process(pink_r * 1.45));
                        sr_val = sr_val * (0.85 + 0.25 * self.band_drift_a.cos()) + low_r * low_tilt_r;
                    }
                    right[i] += sr_val * noise_gain * mod_amp;
                }
            }
        }

        // Layer 2: Procedural decoy keystrokes
        if matches!(mode, Mode::Hybrid | Mode::Decoy | Mode::AntiAi) {
            let decoy_gain = decoy_level * match mode {
                Mode::Decoy => 1.15,
                Mode::AntiAi => 1.10,
                _ => 1.0,
            };
            let cps = cps_base * match mode {
                Mode::Decoy => 1.2,
                Mode::AntiAi => 1.45,
                _ => 1.0,
            };
            self.add_keystroke_events(&mut left, &mut right, decoy_gain, cps, anti_ai);
        }

        // 8 ms fade-in/out to prevent clicks between streamed chunks
        let fade = ((sr * 0.008) as usize).min(n_frames / 4);
        for i in 0..fade {
            let w = i as f64 / fade as f64;
            left[i] *= w;
            left[n_frames - 1 - i] *= w;
            if channels == 2 {
                right[i] *= w;
                right[n_frames - 1 - i] *= w;
            }
        }

        let vol = self.config.volume;
        let mut out = Vec::with_capacity(n_frames * (channels as usize) * 2);
        if channels == 2 {
            for i in 0..n_frames {
                let sl = soft_limit(left[i] * vol).clamp(-1.0, 1.0);
                let sr_val = soft_limit(right[i] * vol).clamp(-1.0, 1.0);
                out.extend_from_slice(&((sl * 32767.0) as i16).to_le_bytes());
                out.extend_from_slice(&((sr_val * 32767.0) as i16).to_le_bytes());
            }
        } else {
            for sample in left {
                let s = soft_limit(sample * vol).clamp(-1.0, 1.0);
                out.extend_from_slice(&((s * 32767.0) as i16).to_le_bytes());
            }
        }

        Ok(out)
    }

    pub fn export_wav(&mut self, output_path: &Path, duration_seconds: f64, chunk_seconds: f64) -> Result<(), String> {
        if !(duration_seconds > 0.0 && duration_seconds.is_finite()) {
            return Err("duration_seconds must be positive.".to_string());
        }

        let mut remaining = duration_seconds;
        let mut pcm_chunks: Vec<Vec<u8>> = Vec::new();
        let mut data_len: u32 = 0;

        while remaining > 0.0 {
            let step = chunk_seconds.min(remaining);
            let chunk = self.generate_pcm_int16(step)?;
            data_len = data_len
                .checked_add(chunk.len() as u32)
                .ok_or_else(|| "WAV file exceeds 4 GiB RIFF limit.".to_string())?;
            pcm_chunks.push(chunk);
            remaining -= step;
        }

        let mut file = File::create(output_path).map_err(|e| format!("Failed to create WAV file: {e}"))?;
        write_wav_header(&mut file, self.config.sample_rate, self.config.channels, data_len)
            .map_err(|e| format!("Failed to write WAV header: {e}"))?;
        for chunk in pcm_chunks {
            file.write_all(&chunk)
                .map_err(|e| format!("Failed to write WAV samples: {e}"))?;
        }
        Ok(())
    }

    pub fn write_single_chunk_wav(&mut self, output_path: &Path, duration_seconds: f64) -> Result<(), String> {
        let pcm = self.generate_pcm_int16(duration_seconds)?;
        let mut file = File::create(output_path).map_err(|e| format!("Failed to create temp WAV: {e}"))?;
        write_wav_header(&mut file, self.config.sample_rate, self.config.channels, pcm.len() as u32)
            .map_err(|e| format!("Failed to write temp WAV header: {e}"))?;
        file.write_all(&pcm)
            .map_err(|e| format!("Failed to write temp WAV samples: {e}"))?;
        Ok(())
    }
}

pub fn write_wav_header<W: Write>(
    w: &mut W,
    sample_rate: u32,
    channels: u16,
    data_bytes: u32,
) -> io::Result<()> {
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * (channels as u32) * ((bits_per_sample / 8) as u32);
    let block_align = channels * (bits_per_sample / 8);
    let riff_size = 36u32.saturating_add(data_bytes);

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // PCM audio format
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&bits_per_sample.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    Ok(())
}
