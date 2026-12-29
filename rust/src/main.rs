mod analyze;
mod guard;
mod player;
mod synth;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use analyze::{analyze_wav, format_report};
use guard::{default_state_path, engage_privacy, format_shortcut_guide, release_privacy, toggle_privacy, DeviceResult, PrivacyState};
use player::{detect_backends, MaskPlayer};
use synth::{AcousticMaskSynthesizer, Intensity, Mode, Profile, SynthConfig};

struct CliArgs {
    mode: Mode,
    profile: Profile,
    intensity: Intensity,
    volume: f64,
    duration: Option<f64>,
    sample_rate: u32,
    mono: bool,
    backend: Option<String>,
    list_backends: bool,
    export: Option<String>,
    analyze: bool,
    analyze_file: Option<String>,
    interactive: bool,
    with_devices: bool,
    toggle: bool,
    privacy_status: bool,
    install_shortcut: bool,
    dry_run: bool,
    help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            mode: Mode::Hybrid,
            profile: Profile::Mixed,
            intensity: Intensity::Medium,
            volume: 0.70,
            duration: None,
            sample_rate: 44100,
            mono: false,
            backend: None,
            list_backends: false,
            export: None,
            analyze: false,
            analyze_file: None,
            interactive: false,
            with_devices: false,
            toggle: false,
            privacy_status: false,
            install_shortcut: false,
            dry_run: false,
            help: false,
        }
    }
}

fn print_help() {
    println!(
        "keyshield — Defend against AI acoustic keystroke side-channel attacks (Rust)\n\
         \n\
         USAGE:\n\
           keyshield [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           --mode <hybrid|decoy|noise|anti-ai>         Masking mode (default: hybrid; use anti-ai vs multimodal AI)\n\
           --profile <mixed|mechanical|laptop|membrane> Synthetic keyboard profile (default: mixed)\n\
           --intensity <low|medium|high|paranoid>      Masking intensity preset (default: medium)\n\
           --volume <0.0-1.0>                          Output volume (default: 0.70)\n\
           --duration <seconds>                        Stop automatically after N seconds\n\
           --sample-rate <22050|44100|48000>           Sample rate in Hz (default: 44100)\n\
           --mono                                      Generate mono instead of stereo\n\
           --backend <name>                            Force a playback backend\n\
           --list-backends                             List available audio backends and exit\n\
           --export <path.wav>                         Save masking audio to a WAV file\n\
           --analyze                                   Print Goertzel frequency-band report after --export\n\
           --analyze-file <path.wav>                   Analyze an existing 16-bit PCM WAV file and exit\n\
           --interactive                               Press Enter to toggle masking on/off\n\
           --with-devices                              In --interactive mode, also turn off mic + camera\n\
           --toggle                                    Toggle camera + mic privacy shield OFF/ON\n\
           --privacy-status                            Show whether privacy shield is currently active\n\
           --install-shortcut                          Print OS global shortcut setup guide for --toggle\n\
           --dry-run                                   Simulate mic/camera toggle safely\n\
           -h, --help                                  Show this help message and exit\n\
         \n\
         PRIVACY:\n\
           Zero keylogging — real keystrokes are never read, hooked, or recorded."
    );
}

fn next_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("Missing value for {flag}"))
}

fn parse_args(raw: &[String]) -> Result<CliArgs, String> {
    let mut parsed = CliArgs::default();
    let mut i = 0;

    while i < raw.len() {
        match raw[i].as_str() {
            "-h" | "--help" => parsed.help = true,
            "--mode" => parsed.mode = Mode::parse(next_value(raw, &mut i, "--mode")?)?,
            "--profile" => parsed.profile = Profile::parse(next_value(raw, &mut i, "--profile")?)?,
            "--intensity" => {
                parsed.intensity = Intensity::parse(next_value(raw, &mut i, "--intensity")?)?
            }
            "--volume" => {
                let v = next_value(raw, &mut i, "--volume")?
                    .parse::<f64>()
                    .map_err(|_| "--volume must be a number between 0.0 and 1.0.".to_string())?;
                if !(0.0..=1.0).contains(&v) {
                    return Err("--volume must be between 0.0 and 1.0.".to_string());
                }
                parsed.volume = v;
            }
            "--duration" => {
                let d = next_value(raw, &mut i, "--duration")?
                    .parse::<f64>()
                    .map_err(|_| "--duration must be a positive number.".to_string())?;
                if !(d > 0.0 && d.is_finite()) {
                    return Err("--duration must be greater than 0.".to_string());
                }
                parsed.duration = Some(d);
            }
            "--sample-rate" => {
                let sr = next_value(raw, &mut i, "--sample-rate")?
                    .parse::<u32>()
                    .map_err(|_| "--sample-rate must be 22050, 44100, or 48000.".to_string())?;
                if !matches!(sr, 22050 | 44100 | 48000) {
                    return Err("--sample-rate must be 22050, 44100, or 48000.".to_string());
                }
                parsed.sample_rate = sr;
            }
            "--mono" => parsed.mono = true,
            "--backend" => parsed.backend = Some(next_value(raw, &mut i, "--backend")?.to_string()),
            "--list-backends" => parsed.list_backends = true,
            "--export" => parsed.export = Some(next_value(raw, &mut i, "--export")?.to_string()),
            "--analyze" => parsed.analyze = true,
            "--analyze-file" => {
                parsed.analyze_file = Some(next_value(raw, &mut i, "--analyze-file")?.to_string())
            }
            "--interactive" => parsed.interactive = true,
            "--with-devices" => parsed.with_devices = true,
            "--toggle" => parsed.toggle = true,
            "--privacy-status" => parsed.privacy_status = true,
            "--install-shortcut" => parsed.install_shortcut = true,
            "--dry-run" => parsed.dry_run = true,
            other => return Err(format!("Unknown argument: {other} (try --help)")),
        }
        i += 1;
    }

    Ok(parsed)
}

fn print_banner(config: &SynthConfig, backend: Option<&str>) {
    println!("+--------------------------------------------------------+");
    println!("|  KeyShield Audio (Rust) — Acoustic Defense Active      |");
    println!("+--------------------------------------------------------+");
    println!(
        "  Mode / Profile : {} / {}",
        config.mode.as_str(),
        config.profile.as_str()
    );
    println!(
        "  Intensity      : {}  |  Volume: {}%",
        config.intensity.as_str(),
        (config.volume * 100.0).round() as u32
    );
    println!(
        "  Format         : {} Hz, {}",
        config.sample_rate,
        if config.channels == 1 {
            "Mono"
        } else {
            "Stereo"
        }
    );
    if let Some(b) = backend {
        println!("  Audio Backend  : {b}");
    }
    println!("  Privacy        : Zero keylogging — real keystrokes are never read.");
    println!();
}

fn print_device_results(results: &[DeviceResult]) {
    for r in results {
        let tag = if r.ok { "OK" } else { "SKIP" };
        println!("  [{tag}] {}: {}", r.device, r.message);
    }
}

fn run_interactive(
    config: SynthConfig,
    backend: Option<&str>,
    with_devices: bool,
    dry_run: bool,
) -> Result<(), String> {
    // Fail fast if no audio backend exists so we never falsely report shield ON
    let probe = MaskPlayer::new(backend, 1.8)?;
    let resolved_backend = probe.backend.clone();

    print_banner(&config, Some(&resolved_backend));
    if with_devices {
        println!("Device guard : Microphone + camera will turn OFF while shield is ON.\n");
    }
    println!("Controls: [Enter] = Toggle masking on/off | [q + Enter] = Quit\n");

    let stdin = io::stdin();
    let state_path = default_state_path();
    let mut devices_engaged = false;
    let mut active: Option<(Arc<std::sync::atomic::AtomicBool>, thread::JoinHandle<Result<usize, String>>)> = None;

    loop {
        let prompt = if active.is_some() {
            "[SHIELD ON]  Press Enter to stop: "
        } else {
            "[SHIELD OFF] Press Enter to start: "
        };
        print!("{prompt}");
        let _ = io::stdout().flush();

        let mut line = String::new();
        let bytes = stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| format!("Failed to read input: {e}"))?;
        if bytes == 0 {
            println!();
            break;
        }
        let cmd = line.trim().to_ascii_lowercase();
        if matches!(cmd.as_str(), "q" | "quit" | "exit") {
            break;
        }

        if let Some((stop_flag, handle)) = active.take() {
            stop_flag.store(true, Ordering::Relaxed);
            let _ = handle.join();
            if devices_engaged {
                let (_, res) = release_privacy(&state_path, Some(dry_run))?;
                print_device_results(&res);
                devices_engaged = false;
            }
            println!("  -> Acoustic masking stopped.");
        } else {
            if with_devices {
                let (_, res) = engage_privacy(dry_run, &state_path)?;
                print_device_results(&res);
                devices_engaged = true;
            }
            let player = MaskPlayer::new(Some(&resolved_backend), 1.8)?;
            let stop_flag = player.stop_handle();
            let cfg_clone = config.clone();
            let handle = thread::spawn(move || player.run(cfg_clone, None));
            active = Some((stop_flag, handle));
            println!("  -> Acoustic masking started. Safe to type sensitive credentials.");
        }
    }

    if let Some((stop_flag, handle)) = active.take() {
        stop_flag.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }
    if devices_engaged {
        if let Ok((_, res)) = release_privacy(&state_path, Some(dry_run)) {
            print_device_results(&res);
        }
    }

    println!("KeyShield Audio closed.");
    Ok(())
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let args = parse_args(&raw)?;

    if args.help {
        print_help();
        return Ok(());
    }

    if args.install_shortcut {
        println!("{}", format_shortcut_guide());
        return Ok(());
    }

    if args.privacy_status {
        let st = PrivacyState::load(&default_state_path());
        if st.active {
            println!("Privacy shield: ACTIVE (mic/camera OFF)");
        } else {
            println!("Privacy shield: INACTIVE (normal)");
        }
        return Ok(());
    }

    if args.toggle {
        let (st, results) = toggle_privacy(args.dry_run, &default_state_path())?;
        if st.active {
            println!("Privacy Shield: ON (password-entry mode — devices turned OFF)");
        } else {
            println!("Privacy Shield: OFF (devices restored)");
        }
        print_device_results(&results);
        return Ok(());
    }

    if args.list_backends {
        let backends = detect_backends();
        if backends.is_empty() {
            println!("No audio playback backends found. (Use --export to generate a WAV file.)");
        } else {
            println!("Available audio backends: {}", backends.join(", "));
        }
        return Ok(());
    }

    if let Some(path_str) = args.analyze_file.as_deref() {
        let report = analyze_wav(Path::new(path_str))?;
        println!("{}", format_report(&report));
        return Ok(());
    }

    let config = SynthConfig {
        sample_rate: args.sample_rate,
        channels: if args.mono { 1 } else { 2 },
        mode: args.mode,
        profile: args.profile,
        intensity: args.intensity,
        volume: args.volume,
    };
    config.validate()?;

    if let Some(out_path) = args.export.as_deref() {
        let duration = args.duration.unwrap_or(10.0);
        print_banner(&config, None);
        println!("Generating masking file: {out_path} ({duration:.1} s)...");
        let t0 = Instant::now();
        let mut synth = AcousticMaskSynthesizer::new(config)?;
        synth.export_wav(Path::new(out_path), duration, 2.0)?;
        println!("Done ({:.3} s): {out_path}", t0.elapsed().as_secs_f64());
        if args.analyze {
            println!();
            let report = analyze_wav(Path::new(out_path))?;
            println!("{}", format_report(&report));
        }
        return Ok(());
    }

    if args.interactive {
        return run_interactive(
            config,
            args.backend.as_deref(),
            args.with_devices,
            args.dry_run,
        );
    }

    let player = MaskPlayer::new(args.backend.as_deref(), 1.8)?;
    print_banner(&config, Some(&player.backend));
    if let Some(d) = args.duration {
        println!("Masking active for {d:.1} seconds... (Press Ctrl+C to stop)\n");
    } else {
        println!("Masking active... Press Ctrl+C to stop.\n");
    }

    let t0 = Instant::now();
    let chunks = player.run(config, args.duration)?;
    println!(
        "Protection stopped. Duration: {:.1} s | Unique blocks generated: {chunks}",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::Duration;

    fn unique_temp_path(name: &str) -> std::path::PathBuf {
        env::temp_dir().join(format!(
            "keyshield_rs_test_{}_{}_{name}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ))
    }

    #[test]
    fn chunks_are_non_repeating() {
        let mut synth = AcousticMaskSynthesizer::new(SynthConfig {
            sample_rate: 22050,
            mode: Mode::Hybrid,
            intensity: Intensity::Medium,
            ..Default::default()
        })
        .unwrap();
        let a = synth.generate_pcm_int16(0.5).unwrap();
        let b = synth.generate_pcm_int16(0.5).unwrap();
        assert_eq!(a.len(), b.len());
        assert_ne!(a, b, "Masking blocks must never repeat.");
    }

    #[test]
    fn all_modes_and_profiles_produce_valid_audio() {
        for mode in [Mode::Hybrid, Mode::Decoy, Mode::Noise, Mode::AntiAi] {
            for profile in [
                Profile::Mixed,
                Profile::Mechanical,
                Profile::Laptop,
                Profile::Membrane,
            ] {
                let mut synth = AcousticMaskSynthesizer::new(SynthConfig {
                    sample_rate: 22050,
                    channels: 1,
                    mode,
                    profile,
                    intensity: Intensity::High,
                    ..Default::default()
                })
                .unwrap();
                let pcm = synth.generate_pcm_int16(0.25).unwrap();
                assert_eq!(pcm.len(), (22050.0 * 0.25) as usize * 2);
            }
        }
    }

    #[test]
    fn anti_ai_mode_covers_full_keystroke_spectrum_without_clipping() {
        let path = unique_temp_path("anti_ai.wav");
        let mut synth = AcousticMaskSynthesizer::new(SynthConfig {
            sample_rate: 44100,
            channels: 2,
            mode: Mode::AntiAi,
            profile: Profile::Mixed,
            intensity: Intensity::High,
            volume: 0.80,
        })
        .unwrap();
        synth.export_wav(&path, 3.0, 1.5).unwrap();
        let report = analyze_wav(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(report.clipped_samples, 0);
        assert!(report.rms_dbfs > -32.0, "RMS too quiet: {}", report.rms_dbfs);
        assert!(report.body_pct > 15.0, "Low-mid chassis band under-masked: {}%", report.body_pct);
        assert!(report.mid_pct > 10.0, "Mid band under-masked: {}%", report.mid_pct);
        assert!(report.click_pct > 5.0, "Click band under-masked: {}%", report.click_pct);
    }

    #[test]
    fn export_and_analyze_no_clipping_and_strong_click_band() {
        let path = unique_temp_path("full.wav");
        let mut synth = AcousticMaskSynthesizer::new(SynthConfig {
            sample_rate: 44100,
            channels: 2,
            mode: Mode::Hybrid,
            profile: Profile::Mechanical,
            intensity: Intensity::Paranoid,
            volume: 0.85,
        })
        .unwrap();
        synth.export_wav(&path, 2.5, 1.25).unwrap();
        let report = analyze_wav(&path).unwrap();
        let _ = fs::remove_file(&path);

        assert!((report.duration_s - 2.5).abs() < 0.02);
        assert_eq!(report.channels, 2);
        assert_eq!(report.sample_rate, 44100);
        assert_eq!(report.clipped_samples, 0);
        assert!(report.rms_dbfs > -40.0);
        assert!(report.peak_dbfs <= 0.0);
        assert!(
            report.click_pct > 5.0,
            "Expected strong click-band energy, got {}%",
            report.click_pct
        );
    }

    #[test]
    fn silence_and_tiny_durations() {
        let silent = unique_temp_path("silent.wav");
        let mut s = AcousticMaskSynthesizer::new(SynthConfig {
            volume: 0.0,
            ..Default::default()
        })
        .unwrap();
        s.export_wav(&silent, 0.2, 1.0).unwrap();
        let r = analyze_wav(&silent).unwrap();
        let _ = fs::remove_file(&silent);
        assert_eq!(r.rms_dbfs, -180.0);
        assert_eq!(r.clipped_samples, 0);

        let tiny = unique_temp_path("tiny.wav");
        let mut s2 = AcousticMaskSynthesizer::new(SynthConfig::default()).unwrap();
        s2.export_wav(&tiny, 0.002, 1.0).unwrap();
        let r2 = analyze_wav(&tiny).unwrap();
        let _ = fs::remove_file(&tiny);
        assert!(r2.duration_s > 0.0);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(AcousticMaskSynthesizer::new(SynthConfig {
            volume: 1.5,
            ..Default::default()
        })
        .is_err());
        assert!(AcousticMaskSynthesizer::new(SynthConfig {
            channels: 3,
            ..Default::default()
        })
        .is_err());
        assert!(AcousticMaskSynthesizer::new(SynthConfig::default())
            .unwrap()
            .generate_pcm_int16(0.0)
            .is_err());
        assert!(parse_args(&["--duration".to_string(), "0".to_string()]).is_err());
        assert!(parse_args(&["--duration".to_string(), "-2".to_string()]).is_err());
        assert!(parse_args(&["--volume".to_string(), "1.2".to_string()]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn subprocess_player_stops_cleanly() {
        use std::os::unix::fs::PermissionsExt;
        let dir = env::temp_dir().join(format!("keyshield_rs_bin_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let fake_aplay = dir.join("aplay");
        fs::write(&fake_aplay, "#!/bin/sh\nsleep 5\nexit 0\n").unwrap();
        let mut perms = fs::metadata(&fake_aplay).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_aplay, perms).unwrap();

        let orig_path = env::var_os("PATH").unwrap_or_default();
        let mut new_path = std::ffi::OsString::from(&dir);
        new_path.push(":");
        new_path.push(&orig_path);
        env::set_var("PATH", &new_path);

        let player = MaskPlayer::new(Some("aplay"), 0.5).unwrap();
        let stop = player.stop_handle();
        let handle = thread::spawn(move || {
            player.run(
                SynthConfig {
                    sample_rate: 22050,
                    channels: 1,
                    intensity: Intensity::Low,
                    ..Default::default()
                },
                None,
            )
        });
        thread::sleep(Duration::from_millis(150));
        stop.store(true, Ordering::Relaxed);
        let res = handle.join().unwrap();

        env::set_var("PATH", orig_path);
        let _ = fs::remove_dir_all(&dir);
        assert!(res.is_ok());
    }

    #[test]
    fn privacy_toggle_cycle_and_shortcut_guide() {
        let state_path = unique_temp_path("privacy_state.txt");
        let _ = fs::remove_file(&state_path);

        // 1st toggle turns privacy shield ON (mic + camera OFF)
        let (st1, res1) = toggle_privacy(true, &state_path).unwrap();
        assert!(st1.active);
        assert_eq!(res1.len(), 2);
        assert!(res1.iter().all(|r| r.ok));
        assert!(PrivacyState::load(&state_path).active);

        // 2nd toggle turns privacy shield OFF (mic + camera restored)
        let (st2, res2) = toggle_privacy(true, &state_path).unwrap();
        assert!(!st2.active);
        assert!(res2.iter().all(|r| r.ok));
        assert!(!PrivacyState::load(&state_path).active);

        let _ = fs::remove_file(&state_path);

        let guide = format_shortcut_guide();
        assert!(guide.contains("--toggle"));
        assert!(guide.contains("GNOME"));
        assert!(guide.contains("macOS"));
        assert!(guide.contains("AutoHotkey"));
    }
}
