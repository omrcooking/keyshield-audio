"""Cross-platform microphone & camera privacy toggle for KeyShield Audio.

Provides a safe, zero-dependency Password Entry Mode toggle (--toggle) designed
to be bound to an OS global hotkey (e.g., Ctrl+Alt+P / Super+Shift+P) or run
inside --interactive mode.

Privacy guarantees:
- Zero keylogging: never reads, hooks, or monitors global keyboard input.
- Non-blocking privilege handling: uses non-interactive checks (e.g., sudo -n)
  so a hotkey press never hangs waiting for a password prompt.
- Exact state restoration: remembers prior mic mute/volume state before
  activating shield mode and restores it cleanly when toggled off.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


DEFAULT_STATE_FILE = Path(tempfile.gettempdir()) / "keyshield_privacy_state.json"


@dataclass
class DeviceResult:
    device: str
    ok: bool
    message: str


@dataclass
class PrivacyState:
    active: bool = False
    mic_backend: str | None = None
    mic_prev_value: str | None = None
    camera_backend: str | None = None
    camera_disabled: bool = False
    dry_run: bool = False

    def save(self, path: Path = DEFAULT_STATE_FILE) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_STATE_FILE) -> "PrivacyState":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls()
            return cls(
                active=bool(raw.get("active", False)),
                mic_backend=raw.get("mic_backend"),
                mic_prev_value=raw.get("mic_prev_value"),
                camera_backend=raw.get("camera_backend"),
                camera_disabled=bool(raw.get("camera_disabled", False)),
                dry_run=bool(raw.get("dry_run", False)),
            )
        except (OSError, json.JSONDecodeError, ValueError):
            return cls()


def _run(cmd: list[str], timeout: float = 4.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _mute_mic(dry_run: bool) -> tuple[DeviceResult, str | None, str | None]:
    if dry_run:
        return DeviceResult("microphone", True, "[dry-run] Microphone muted"), "dry-run", "unmuted"

    if sys.platform == "darwin" and shutil.which("osascript"):
        prev = _run(["osascript", "-e", "input volume of (get volume settings)"])
        prev_val = prev.stdout.strip() if prev and prev.returncode == 0 else "100"
        res = _run(["osascript", "-e", "set volume input volume 0"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, f"Muted via osascript (saved volume {prev_val})"), "osascript", prev_val
        return DeviceResult("microphone", False, "Failed to mute mic via osascript"), None, None

    if sys.platform.startswith("win"):
        if shutil.which("nircmd"):
            res = _run(["nircmd", "mutesysvolume", "1", "microphone"])
            if res and res.returncode == 0:
                return DeviceResult("microphone", True, "Muted via nircmd"), "nircmd", "0"
        return (
            DeviceResult(
                "microphone",
                False,
                "Windows mic mute requires nircmd (https://www.nirsoft.net/utils/nircmd.html) or manual mute.",
            ),
            None,
            None,
        )

    # Linux: PipeWire -> PulseAudio -> ALSA
    if shutil.which("wpctl"):
        prev = _run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SOURCE@"])
        prev_muted = "1" if (prev and "MUTED" in prev.stdout) else "0"
        res = _run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "1"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, "Muted via PipeWire (wpctl)"), "wpctl", prev_muted

    if shutil.which("pactl"):
        prev = _run(["pactl", "get-source-mute", "@DEFAULT_SOURCE@"])
        prev_muted = "1" if (prev and "yes" in prev.stdout.lower()) else "0"
        res = _run(["pactl", "set-source-mute", "@DEFAULT_SOURCE@", "1"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, "Muted via PulseAudio (pactl)"), "pactl", prev_muted

    if shutil.which("amixer"):
        prev = _run(["amixer", "get", "Capture"])
        prev_cap = "nocap" if (prev and "[off]" in prev.stdout.lower()) else "cap"
        res = _run(["amixer", "-q", "set", "Capture", "nocap"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, "Muted via ALSA (amixer)"), "amixer", prev_cap

    return DeviceResult("microphone", False, "No microphone mute backend found (wpctl/pactl/amixer/osascript)."), None, None


def _unmute_mic(backend: str | None, prev_value: str | None, dry_run: bool) -> DeviceResult:
    if dry_run or backend == "dry-run":
        return DeviceResult("microphone", True, "[dry-run] Microphone restored")

    if backend == "osascript":
        vol = prev_value if (prev_value and prev_value.isdigit()) else "100"
        res = _run(["osascript", "-e", f"set volume input volume {vol}"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, f"Restored via osascript (volume {vol})")
        return DeviceResult("microphone", False, "Failed to restore mic via osascript")

    if backend == "nircmd":
        res = _run(["nircmd", "mutesysvolume", "0", "microphone"])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, "Unmuted via nircmd")
        return DeviceResult("microphone", False, "Failed to unmute mic via nircmd")

    if backend == "wpctl":
        target = "1" if prev_value == "1" else "0"
        res = _run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", target])
        if res and res.returncode == 0:
            label = "kept muted (prior state)" if target == "1" else "unmuted"
            return DeviceResult("microphone", True, f"Restored via PipeWire ({label})")
        return DeviceResult("microphone", False, "Failed to restore mic via wpctl")

    if backend == "pactl":
        target = "1" if prev_value == "1" else "0"
        res = _run(["pactl", "set-source-mute", "@DEFAULT_SOURCE@", target])
        if res and res.returncode == 0:
            label = "kept muted (prior state)" if target == "1" else "unmuted"
            return DeviceResult("microphone", True, f"Restored via PulseAudio ({label})")
        return DeviceResult("microphone", False, "Failed to restore mic via pactl")

    if backend == "amixer":
        target = "nocap" if prev_value == "nocap" else "cap"
        res = _run(["amixer", "-q", "set", "Capture", target])
        if res and res.returncode == 0:
            return DeviceResult("microphone", True, f"Restored via ALSA ({target})")
        return DeviceResult("microphone", False, "Failed to restore mic via amixer")

    return DeviceResult("microphone", True, "No prior mic change to restore")


def _disable_camera(dry_run: bool) -> tuple[DeviceResult, str | None]:
    if dry_run:
        return DeviceResult("camera", True, "[dry-run] Camera disabled"), "dry-run"

    if sys.platform == "darwin":
        return (
            DeviceResult(
                "camera",
                False,
                "macOS SIP blocks software camera unloading; use a physical shutter/cover.",
            ),
            None,
        )

    if sys.platform.startswith("win"):
        ps = (
            "Get-PnpDevice -Class Camera -Status OK -ErrorAction SilentlyContinue | "
            "Disable-PnpDevice -Confirm:$false -ErrorAction Stop"
        )
        res = _run(["powershell", "-NoProfile", "-Command", ps], timeout=8.0)
        if res and res.returncode == 0:
            return DeviceResult("camera", True, "Disabled via PowerShell (PnP Camera)"), "powershell-pnp"
        return (
            DeviceResult(
                "camera",
                False,
                "Windows camera disable requires Administrator PowerShell or a physical cover.",
            ),
            None,
        )

    # Linux: unload uvcvideo kernel module non-interactively (never hangs for password)
    if shutil.which("modprobe"):
        if os.geteuid() == 0:
            cmd = ["modprobe", "-r", "uvcvideo"]
        elif shutil.which("sudo"):
            cmd = ["sudo", "-n", "modprobe", "-r", "uvcvideo"]
        else:
            cmd = []
        if cmd:
            res = _run(cmd)
            if res and res.returncode == 0:
                return DeviceResult("camera", True, "Disabled via modprobe -r uvcvideo"), "uvcvideo"
        return (
            DeviceResult(
                "camera",
                False,
                "Linux camera disable needs root/NOPASSWD for 'modprobe -r uvcvideo' or a physical cover.",
            ),
            None,
        )

    return DeviceResult("camera", False, "No supported camera control tool found."), None


def _enable_camera(backend: str | None, dry_run: bool) -> DeviceResult:
    if dry_run or backend == "dry-run":
        return DeviceResult("camera", True, "[dry-run] Camera enabled")

    if backend == "powershell-pnp":
        ps = (
            "Get-PnpDevice -Class Camera -Status Error,Disabled -ErrorAction SilentlyContinue | "
            "Enable-PnpDevice -Confirm:$false -ErrorAction Stop"
        )
        res = _run(["powershell", "-NoProfile", "-Command", ps], timeout=8.0)
        if res and res.returncode == 0:
            return DeviceResult("camera", True, "Re-enabled via PowerShell (PnP Camera)")
        return DeviceResult("camera", False, "Failed to re-enable camera via PowerShell")

    if backend == "uvcvideo":
        cmd = ["modprobe", "uvcvideo"] if os.geteuid() == 0 else ["sudo", "-n", "modprobe", "uvcvideo"]
        res = _run(cmd)
        if res and res.returncode == 0:
            return DeviceResult("camera", True, "Re-enabled via modprobe uvcvideo")
        return DeviceResult("camera", False, "Failed to re-enable camera via modprobe uvcvideo")

    return DeviceResult("camera", True, "No prior camera change to restore")


def engage_privacy(dry_run: bool = False, state_path: Path = DEFAULT_STATE_FILE) -> tuple[PrivacyState, list[DeviceResult]]:
    mic_res, mic_backend, mic_prev = _mute_mic(dry_run=dry_run)
    cam_res, cam_backend = _disable_camera(dry_run=dry_run)
    state = PrivacyState(
        active=True,
        mic_backend=mic_backend,
        mic_prev_value=mic_prev,
        camera_backend=cam_backend,
        camera_disabled=cam_res.ok,
        dry_run=dry_run,
    )
    state.save(state_path)
    return state, [mic_res, cam_res]


def release_privacy(state_path: Path = DEFAULT_STATE_FILE, dry_run: bool | None = None) -> tuple[PrivacyState, list[DeviceResult]]:
    prev = PrivacyState.load(state_path)
    effective_dry = prev.dry_run if dry_run is None else dry_run
    mic_res = _unmute_mic(prev.mic_backend, prev.mic_prev_value, dry_run=effective_dry)
    cam_res = _enable_camera(prev.camera_backend if prev.camera_disabled else None, dry_run=effective_dry)
    new_state = PrivacyState(active=False)
    new_state.save(state_path)
    return new_state, [mic_res, cam_res]


def toggle_privacy(dry_run: bool = False, state_path: Path = DEFAULT_STATE_FILE) -> tuple[PrivacyState, list[DeviceResult]]:
    current = PrivacyState.load(state_path)
    if current.active:
        return release_privacy(state_path=state_path, dry_run=dry_run or current.dry_run)
    return engage_privacy(dry_run=dry_run, state_path=state_path)


def format_shortcut_guide(script_path: str | None = None) -> str:
    exe = script_path or os.path.abspath(__file__.replace("guard.py", "keyshield.py"))
    cmd = f"python3 {exe} --toggle"
    return (
        "Global Password-Entry Shortcut Setup (Zero Keylogging)\n"
        "======================================================\n"
        f"Command to bind to your preferred hotkey (e.g. Ctrl+Alt+P or Super+Shift+P):\n"
        f"  {cmd}\n\n"
        "1) Linux (GNOME):\n"
        "   Settings -> Keyboard -> Keyboard Shortcuts -> Custom Shortcuts -> '+'\n"
        f"   Name: KeyShield Privacy Toggle\n   Command: {cmd}\n   Shortcut: Ctrl+Alt+P\n\n"
        "2) Linux (KDE Plasma):\n"
        "   System Settings -> Shortcuts -> Custom Shortcuts -> New -> Command/URL\n"
        f"   Command: {cmd}\n\n"
        "3) macOS (Shortcuts app):\n"
        "   New Shortcut -> 'Run Shell Script' -> paste:\n"
        f"     {cmd}\n"
        "   Assign a keyboard shortcut in Shortcut Details (i) -> Add Keyboard Shortcut.\n\n"
        "4) Windows (AutoHotkey v2):\n"
        f'   ^!p::Run("{cmd}", , "Hide")\n\n'
        "Tip: On Linux, to allow instant camera disable without a password prompt:\n"
        '  echo "$USER ALL=(root) NOPASSWD: /usr/sbin/modprobe -r uvcvideo, /usr/sbin/modprobe uvcvideo" | sudo tee /etc/sudoers.d/keyshield-cam\n'
    )
