use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::synth::{AcousticMaskSynthesizer, SynthConfig};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn command_exists(cmd: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(cmd);
        if candidate.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{cmd}.exe"));
            if exe.is_file() {
                return true;
            }
        }
    }
    false
}

pub fn detect_backends() -> Vec<String> {
    let mut found = Vec::new();
    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &["afplay", "ffplay", "play"]
    } else {
        &["pw-play", "paplay", "aplay", "ffplay", "play"]
    };
    for &cmd in candidates {
        if command_exists(cmd) {
            found.push(cmd.to_string());
        }
    }
    found
}

fn temp_wav_path() -> PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    env::temp_dir().join(format!("keyshield_rs_{pid}_{id}.wav"))
}

fn build_play_command(backend: &str, wav_path: &Path) -> Command {
    let mut cmd = Command::new(backend);
    match backend {
        "afplay" | "pw-play" | "paplay" => {
            cmd.arg(wav_path);
        }
        "aplay" | "play" => {
            cmd.arg("-q").arg(wav_path);
        }
        "ffplay" => {
            cmd.args(["-nodisp", "-autoexit", "-loglevel", "quiet"])
                .arg(wav_path);
        }
        _ => {
            cmd.arg(wav_path);
        }
    }
    cmd.stdout(Stdio::null()).stderr(Stdio::null());
    cmd
}

pub struct MaskPlayer {
    pub backend: String,
    chunk_seconds: f64,
    stop_flag: Arc<AtomicBool>,
}

impl MaskPlayer {
    pub fn new(backend: Option<&str>, chunk_seconds: f64) -> Result<Self, String> {
        let available = detect_backends();
        let selected = match backend {
            None => available.into_iter().next().ok_or_else(|| {
                "No usable audio playback backend found on this system. \
                 Install PipeWire/PulseAudio/ALSA/ffmpeg/sox or use --export file.wav."
                    .to_string()
            })?,
            Some(b) => {
                if !available.iter().any(|a| a == b) {
                    let list = if available.is_empty() {
                        "none".to_string()
                    } else {
                        available.join(", ")
                    };
                    return Err(format!(
                        "Selected audio backend not found: {b}. Available: {list}"
                    ));
                }
                b.to_string()
            }
        };

        Ok(Self {
            backend: selected,
            chunk_seconds: chunk_seconds.max(0.5),
            stop_flag: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    pub fn run(&self, config: SynthConfig, total_duration: Option<f64>) -> Result<usize, String> {
        let mut synth = AcousticMaskSynthesizer::new(config.clone())?;
        let mut played = 0usize;
        let mut elapsed = 0.0f64;
        let mut next_path: Option<PathBuf> = None;

        while !self.stop_flag.load(Ordering::Relaxed) {
            let mut step = self.chunk_seconds;
            if let Some(total) = total_duration {
                let remaining = total - elapsed;
                if remaining <= 0.0 {
                    break;
                }
                step = step.min(remaining);
            }

            let current_path = match next_path.take() {
                Some(p) => p,
                None => {
                    let p = temp_wav_path();
                    synth.write_single_chunk_wav(&p, step)?;
                    p
                }
            };

            let mut cmd = build_play_command(&self.backend, &current_path);
            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    let _ = fs::remove_file(&current_path);
                    return Err(format!("Failed to launch '{}': {e}", self.backend));
                }
            };

            // Pre-generate the next unique chunk in the background while current chunk plays
            let should_pregen = total_duration.map_or(true, |total| elapsed + step < total);
            let pregen_handle = if should_pregen {
                let next_step = match total_duration {
                    Some(total) => self.chunk_seconds.min(total - (elapsed + step)),
                    None => self.chunk_seconds,
                };
                let cfg_clone = config.clone();
                let stop_clone = Arc::clone(&self.stop_flag);
                Some(thread::spawn(move || -> Result<Option<PathBuf>, String> {
                    if stop_clone.load(Ordering::Relaxed) {
                        return Ok(None);
                    }
                    let mut bg_synth = AcousticMaskSynthesizer::new(cfg_clone)?;
                    let p = temp_wav_path();
                    bg_synth.write_single_chunk_wav(&p, next_step)?;
                    Ok(Some(p))
                }))
            } else {
                None
            };

            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) => {
                        if self.stop_flag.load(Ordering::Relaxed) {
                            let _ = child.kill();
                            let _ = child.wait();
                            break;
                        }
                        thread::sleep(Duration::from_millis(25));
                    }
                    Err(_) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }

            let _ = fs::remove_file(&current_path);

            if let Some(handle) = pregen_handle {
                if let Ok(Ok(Some(p))) = handle.join() {
                    next_path = Some(p);
                }
            }

            if self.stop_flag.load(Ordering::Relaxed) {
                break;
            }

            played += 1;
            elapsed += step;
        }

        if let Some(leftover) = next_path {
            let _ = fs::remove_file(leftover);
        }

        Ok(played)
    }
}
