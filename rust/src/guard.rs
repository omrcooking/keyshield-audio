use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct DeviceResult {
    pub device: &'static str,
    pub ok: bool,
    pub message: String,
}

#[derive(Debug, Clone, Default)]
pub struct PrivacyState {
    pub active: bool,
    pub mic_backend: String,
    pub mic_prev_value: String,
    pub camera_backend: String,
    pub camera_disabled: bool,
    pub dry_run: bool,
}

pub fn default_state_path() -> PathBuf {
    env::temp_dir().join("keyshield_privacy_state.txt")
}

impl PrivacyState {
    pub fn load(path: &Path) -> Self {
        let Ok(content) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut st = Self::default();
        for line in content.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "active" => st.active = v.trim() == "1",
                    "mic_backend" => st.mic_backend = v.trim().to_string(),
                    "mic_prev_value" => st.mic_prev_value = v.trim().to_string(),
                    "camera_backend" => st.camera_backend = v.trim().to_string(),
                    "camera_disabled" => st.camera_disabled = v.trim() == "1",
                    "dry_run" => st.dry_run = v.trim() == "1",
                    _ => {}
                }
            }
        }
        st
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let body = format!(
            "active={}\nmic_backend={}\nmic_prev_value={}\ncamera_backend={}\ncamera_disabled={}\ndry_run={}\n",
            if self.active { "1" } else { "0" },
            self.mic_backend,
            self.mic_prev_value,
            self.camera_backend,
            if self.camera_disabled { "1" } else { "0" },
            if self.dry_run { "1" } else { "0" },
        );
        fs::write(path, body).map_err(|e| format!("Failed to save privacy state: {e}"))
    }
}

fn command_exists(cmd: &str) -> bool {
    let Some(path_var) = env::var_os("PATH") else {
        return false;
    };
    for dir in env::split_paths(&path_var) {
        if dir.join(cmd).is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            if dir.join(format!("{cmd}.exe")).is_file() {
                return true;
            }
        }
    }
    false
}

fn run_cmd(program: &str, args: &[&str]) -> Option<(bool, String)> {
    let out = Command::new(program).args(args).output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    Some((out.status.success(), stdout))
}

fn mute_mic(dry_run: bool) -> (DeviceResult, String, String) {
    if dry_run {
        return (
            DeviceResult {
                device: "microphone",
                ok: true,
                message: "[dry-run] Microphone muted".to_string(),
            },
            "dry-run".to_string(),
            "unmuted".to_string(),
        );
    }

    #[cfg(target_os = "macos")]
    if command_exists("osascript") {
        let prev_val = run_cmd("osascript", &["-e", "input volume of (get volume settings)"])
            .filter(|(ok, _)| *ok)
            .map(|(_, s)| s.trim().to_string())
            .unwrap_or_else(|| "100".to_string());
        if let Some((true, _)) = run_cmd("osascript", &["-e", "set volume input volume 0"]) {
            return (
                DeviceResult {
                    device: "microphone",
                    ok: true,
                    message: format!("Muted via osascript (saved volume {prev_val})"),
                },
                "osascript".to_string(),
                prev_val,
            );
        }
    }

    #[cfg(windows)]
    if command_exists("nircmd") {
        if let Some((true, _)) = run_cmd("nircmd", &["mutesysvolume", "1", "microphone"]) {
            return (
                DeviceResult {
                    device: "microphone",
                    ok: true,
                    message: "Muted via nircmd".to_string(),
                },
                "nircmd".to_string(),
                "0".to_string(),
            );
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if command_exists("wpctl") {
            let prev = run_cmd("wpctl", &["get-volume", "@DEFAULT_AUDIO_SOURCE@"])
                .map(|(_, s)| if s.contains("MUTED") { "1" } else { "0" })
                .unwrap_or("0");
            if let Some((true, _)) = run_cmd("wpctl", &["set-mute", "@DEFAULT_AUDIO_SOURCE@", "1"]) {
                return (
                    DeviceResult {
                        device: "microphone",
                        ok: true,
                        message: "Muted via PipeWire (wpctl)".to_string(),
                    },
                    "wpctl".to_string(),
                    prev.to_string(),
                );
            }
        }
        if command_exists("pactl") {
            let prev = run_cmd("pactl", &["get-source-mute", "@DEFAULT_SOURCE@"])
                .map(|(_, s)| if s.to_ascii_lowercase().contains("yes") { "1" } else { "0" })
                .unwrap_or("0");
            if let Some((true, _)) = run_cmd("pactl", &["set-source-mute", "@DEFAULT_SOURCE@", "1"]) {
                return (
                    DeviceResult {
                        device: "microphone",
                        ok: true,
                        message: "Muted via PulseAudio (pactl)".to_string(),
                    },
                    "pactl".to_string(),
                    prev.to_string(),
                );
            }
        }
        if command_exists("amixer") {
            let prev = run_cmd("amixer", &["get", "Capture"])
                .map(|(_, s)| if s.to_ascii_lowercase().contains("[off]") { "nocap" } else { "cap" })
                .unwrap_or("cap");
            if let Some((true, _)) = run_cmd("amixer", &["-q", "set", "Capture", "nocap"]) {
                return (
                    DeviceResult {
                        device: "microphone",
                        ok: true,
                        message: "Muted via ALSA (amixer)".to_string(),
                    },
                    "amixer".to_string(),
                    prev.to_string(),
                );
            }
        }
    }

    (
        DeviceResult {
            device: "microphone",
            ok: false,
            message: "No microphone mute backend found (wpctl/pactl/amixer/osascript/nircmd).".to_string(),
        },
        String::new(),
        String::new(),
    )
}

fn unmute_mic(backend: &str, prev_value: &str, dry_run: bool) -> DeviceResult {
    if dry_run || backend == "dry-run" {
        return DeviceResult {
            device: "microphone",
            ok: true,
            message: "[dry-run] Microphone restored".to_string(),
        };
    }

    match backend {
        "osascript" => {
            let vol = if prev_value.chars().all(|c| c.is_ascii_digit()) && !prev_value.is_empty() {
                prev_value
            } else {
                "100"
            };
            let expr = format!("set volume input volume {vol}");
            let ok = run_cmd("osascript", &["-e", &expr]).map(|(s, _)| s).unwrap_or(false);
            DeviceResult {
                device: "microphone",
                ok,
                message: if ok {
                    format!("Restored via osascript (volume {vol})")
                } else {
                    "Failed to restore mic via osascript".to_string()
                },
            }
        }
        "nircmd" => {
            let ok = run_cmd("nircmd", &["mutesysvolume", "0", "microphone"])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "microphone",
                ok,
                message: if ok { "Unmuted via nircmd" } else { "Failed to unmute mic via nircmd" }.to_string(),
            }
        }
        "wpctl" => {
            let target = if prev_value == "1" { "1" } else { "0" };
            let ok = run_cmd("wpctl", &["set-mute", "@DEFAULT_AUDIO_SOURCE@", target])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "microphone",
                ok,
                message: if ok {
                    "Restored via PipeWire (wpctl)"
                } else {
                    "Failed to restore mic via wpctl"
                }
                .to_string(),
            }
        }
        "pactl" => {
            let target = if prev_value == "1" { "1" } else { "0" };
            let ok = run_cmd("pactl", &["set-source-mute", "@DEFAULT_SOURCE@", target])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "microphone",
                ok,
                message: if ok {
                    "Restored via PulseAudio (pactl)"
                } else {
                    "Failed to restore mic via pactl"
                }
                .to_string(),
            }
        }
        "amixer" => {
            let target = if prev_value == "nocap" { "nocap" } else { "cap" };
            let ok = run_cmd("amixer", &["-q", "set", "Capture", target])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "microphone",
                ok,
                message: if ok {
                    format!("Restored via ALSA ({target})")
                } else {
                    "Failed to restore mic via amixer".to_string()
                },
            }
        }
        _ => DeviceResult {
            device: "microphone",
            ok: true,
            message: "No prior mic change to restore".to_string(),
        },
    }
}

fn disable_camera(dry_run: bool) -> (DeviceResult, String) {
    if dry_run {
        return (
            DeviceResult {
                device: "camera",
                ok: true,
                message: "[dry-run] Camera disabled".to_string(),
            },
            "dry-run".to_string(),
        );
    }

    #[cfg(target_os = "macos")]
    return (
        DeviceResult {
            device: "camera",
            ok: false,
            message: "macOS SIP blocks software camera unloading; use a physical shutter/cover.".to_string(),
        },
        String::new(),
    );

    #[cfg(windows)]
    {
        let ps = "Get-PnpDevice -Class Camera -Status OK -ErrorAction SilentlyContinue | Disable-PnpDevice -Confirm:$false -ErrorAction Stop";
        if let Some((true, _)) = run_cmd("powershell", &["-NoProfile", "-Command", ps]) {
            return (
                DeviceResult {
                    device: "camera",
                    ok: true,
                    message: "Disabled via PowerShell (PnP Camera)".to_string(),
                },
                "powershell-pnp".to_string(),
            );
        }
        return (
            DeviceResult {
                device: "camera",
                ok: false,
                message: "Windows camera disable requires Administrator PowerShell or a physical cover.".to_string(),
            },
            String::new(),
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if command_exists("modprobe") {
            let direct = run_cmd("modprobe", &["-r", "uvcvideo"]);
            if matches!(direct, Some((true, _))) {
                return (
                    DeviceResult {
                        device: "camera",
                        ok: true,
                        message: "Disabled via modprobe -r uvcvideo".to_string(),
                    },
                    "uvcvideo".to_string(),
                );
            }
            if command_exists("sudo") {
                if let Some((true, _)) = run_cmd("sudo", &["-n", "modprobe", "-r", "uvcvideo"]) {
                    return (
                        DeviceResult {
                            device: "camera",
                            ok: true,
                            message: "Disabled via sudo -n modprobe -r uvcvideo".to_string(),
                        },
                        "sudo-uvcvideo".to_string(),
                    );
                }
            }
            return (
                DeviceResult {
                    device: "camera",
                    ok: false,
                    message: "Linux camera disable needs root/NOPASSWD for 'modprobe -r uvcvideo' or a physical cover.".to_string(),
                },
                String::new(),
            );
        }
        (
            DeviceResult {
                device: "camera",
                ok: false,
                message: "No supported camera control tool found.".to_string(),
            },
            String::new(),
        )
    }
}

fn enable_camera(backend: &str, dry_run: bool) -> DeviceResult {
    if dry_run || backend == "dry-run" {
        return DeviceResult {
            device: "camera",
            ok: true,
            message: "[dry-run] Camera enabled".to_string(),
        };
    }

    match backend {
        "powershell-pnp" => {
            let ps = "Get-PnpDevice -Class Camera -Status Error,Disabled -ErrorAction SilentlyContinue | Enable-PnpDevice -Confirm:$false -ErrorAction Stop";
            let ok = run_cmd("powershell", &["-NoProfile", "-Command", ps])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "camera",
                ok,
                message: if ok {
                    "Re-enabled via PowerShell (PnP Camera)"
                } else {
                    "Failed to re-enable camera via PowerShell"
                }
                .to_string(),
            }
        }
        "uvcvideo" => {
            let ok = run_cmd("modprobe", &["uvcvideo"]).map(|(s, _)| s).unwrap_or(false);
            DeviceResult {
                device: "camera",
                ok,
                message: if ok {
                    "Re-enabled via modprobe uvcvideo"
                } else {
                    "Failed to re-enable camera via modprobe uvcvideo"
                }
                .to_string(),
            }
        }
        "sudo-uvcvideo" => {
            let ok = run_cmd("sudo", &["-n", "modprobe", "uvcvideo"])
                .map(|(s, _)| s)
                .unwrap_or(false);
            DeviceResult {
                device: "camera",
                ok,
                message: if ok {
                    "Re-enabled via sudo -n modprobe uvcvideo"
                } else {
                    "Failed to re-enable camera via sudo -n modprobe uvcvideo"
                }
                .to_string(),
            }
        }
        _ => DeviceResult {
            device: "camera",
            ok: true,
            message: "No prior camera change to restore".to_string(),
        },
    }
}

pub fn engage_privacy(dry_run: bool, state_path: &Path) -> Result<(PrivacyState, Vec<DeviceResult>), String> {
    let (mic_res, mic_backend, mic_prev) = mute_mic(dry_run);
    let (cam_res, cam_backend) = disable_camera(dry_run);
    let state = PrivacyState {
        active: true,
        mic_backend,
        mic_prev_value: mic_prev,
        camera_backend: cam_backend,
        camera_disabled: cam_res.ok,
        dry_run,
    };
    state.save(state_path)?;
    Ok((state, vec![mic_res, cam_res]))
}

pub fn release_privacy(state_path: &Path, dry_run: Option<bool>) -> Result<(PrivacyState, Vec<DeviceResult>), String> {
    let prev = PrivacyState::load(state_path);
    let eff_dry = dry_run.unwrap_or(prev.dry_run);
    let mic_res = unmute_mic(&prev.mic_backend, &prev.mic_prev_value, eff_dry);
    let cam_backend = if prev.camera_disabled {
        prev.camera_backend.as_str()
    } else {
        ""
    };
    let cam_res = enable_camera(cam_backend, eff_dry);
    let new_state = PrivacyState::default();
    new_state.save(state_path)?;
    Ok((new_state, vec![mic_res, cam_res]))
}

pub fn toggle_privacy(dry_run: bool, state_path: &Path) -> Result<(PrivacyState, Vec<DeviceResult>), String> {
    let current = PrivacyState::load(state_path);
    if current.active {
        release_privacy(state_path, Some(dry_run || current.dry_run))
    } else {
        engage_privacy(dry_run, state_path)
    }
}

pub fn format_shortcut_guide() -> String {
    let exe = env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "keyshield".to_string());
    let cmd = format!("{exe} --toggle");
    format!(
        "Global Password-Entry Shortcut Setup (Zero Keylogging)\n\
         ======================================================\n\
         Command to bind to your preferred hotkey (e.g. Ctrl+Alt+P or Super+Shift+P):\n\
           {cmd}\n\n\
         1) Linux (GNOME):\n\
            Settings -> Keyboard -> Keyboard Shortcuts -> Custom Shortcuts -> '+'\n\
            Name: KeyShield Privacy Toggle\n   Command: {cmd}\n   Shortcut: Ctrl+Alt+P\n\n\
         2) Linux (KDE Plasma):\n\
            System Settings -> Shortcuts -> Custom Shortcuts -> New -> Command/URL\n\
            Command: {cmd}\n\n\
         3) macOS (Shortcuts app):\n\
            New Shortcut -> 'Run Shell Script' -> paste:\n\
              {cmd}\n\
            Assign a keyboard shortcut in Shortcut Details (i) -> Add Keyboard Shortcut.\n\n\
         4) Windows (AutoHotkey v2):\n\
            ^!p::Run(\"{cmd}\", , \"Hide\")\n\n\
         Tip: On Linux, to allow instant camera disable without a password prompt:\n\
           echo \"$USER ALL=(root) NOPASSWD: /usr/sbin/modprobe -r uvcvideo, /usr/sbin/modprobe uvcvideo\" | sudo tee /etc/sudoers.d/keyshield-cam\n"
    )
}
