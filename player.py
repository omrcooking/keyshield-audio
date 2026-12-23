"""Cross-platform non-repeating audio playback engine for KeyShield Audio.

Streams freshly generated randomized PCM chunks to the first available native
audio backend so masking audio never loops a static template.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from typing import Callable

from synth import AcousticMaskSynthesizer


def detect_backends() -> list[str]:
    """Returns available audio playback backends in priority order."""
    backends: list[str] = []

    try:
        import sounddevice  # type: ignore  # noqa: F401
        backends.append("sounddevice")
    except ImportError:
        pass

    if sys.platform.startswith("win"):
        try:
            import winsound  # type: ignore  # noqa: F401
            backends.append("winsound")
        except ImportError:
            pass

    if sys.platform == "darwin" and shutil.which("afplay"):
        backends.append("afplay")

    for cmd in ("pw-play", "paplay", "aplay", "ffplay", "play"):
        if shutil.which(cmd):
            backends.append(cmd)

    return backends


def _write_temp_wav(synth: AcousticMaskSynthesizer, duration_s: float) -> str:
    fd, path = tempfile.mkstemp(prefix="keyshield_", suffix=".wav")
    os.close(fd)
    try:
        pcm = synth.generate_pcm_int16(duration_s)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(synth.config.channels)
            wf.setsampwidth(2)
            wf.setframerate(synth.config.sample_rate)
            wf.writeframes(pcm)
        return path
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise


def _build_play_command(backend: str, wav_path: str) -> list[str]:
    if backend == "afplay":
        return ["afplay", wav_path]
    if backend == "pw-play":
        return ["pw-play", wav_path]
    if backend == "paplay":
        return ["paplay", wav_path]
    if backend == "aplay":
        return ["aplay", "-q", wav_path]
    if backend == "ffplay":
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path]
    if backend == "play":
        return ["play", "-q", wav_path]
    raise ValueError(f"Unsupported audio backend: {backend}")


class MaskPlayer:
    """Plays continuous, non-repeating masking chunks until stopped."""

    def __init__(
        self,
        synth: AcousticMaskSynthesizer,
        backend: str | None = None,
        chunk_seconds: float = 1.8,
        on_chunk: Callable[[int, float], None] | None = None,
    ) -> None:
        self.synth = synth
        available = detect_backends()
        if backend is None:
            if not available:
                raise RuntimeError(
                    "No usable audio playback backend found on this system. "
                    "Install 'sounddevice' (pip install sounddevice) or use "
                    "--export file.wav to generate a masking audio file."
                )
            self.backend = available[0]
        else:
            if backend not in available:
                raise RuntimeError(
                    f"Selected audio backend not found: {backend}. "
                    f"Available: {', '.join(available) or 'none'}"
                )
            self.backend = backend

        self.chunk_seconds = max(0.5, chunk_seconds)
        self.on_chunk = on_chunk
        self._stop_event = threading.Event()
        self._current_proc: subprocess.Popen[bytes] | None = None

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._current_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def run(self, total_duration: float | None = None) -> int:
        """Runs playback loop. Returns number of chunks played."""
        if self.backend == "sounddevice":
            return self._run_sounddevice(total_duration)
        if self.backend == "winsound":
            return self._run_winsound(total_duration)
        return self._run_subprocess_backend(total_duration)

    def _run_sounddevice(self, total_duration: float | None) -> int:
        import sounddevice as sd  # type: ignore
        import numpy as np  # type: ignore

        sr = self.synth.config.sample_rate
        ch = self.synth.config.channels
        played = 0
        elapsed = 0.0

        with sd.RawOutputStream(samplerate=sr, channels=ch, dtype="int16") as stream:
            while not self._stop_event.is_set():
                step = self.chunk_seconds
                if total_duration is not None:
                    remaining = total_duration - elapsed
                    if remaining <= 0:
                        break
                    step = min(step, remaining)

                pcm = self.synth.generate_pcm_int16(step)
                arr = np.frombuffer(pcm, dtype=np.int16)
                stream.write(arr.tobytes())
                played += 1
                elapsed += step
                if self.on_chunk:
                    self.on_chunk(played, elapsed)
        return played

    def _run_winsound(self, total_duration: float | None) -> int:
        import winsound  # type: ignore

        played = 0
        elapsed = 0.0
        while not self._stop_event.is_set():
            step = self.chunk_seconds
            if total_duration is not None:
                remaining = total_duration - elapsed
                if remaining <= 0:
                    break
                step = min(step, remaining)

            wav_path = _write_temp_wav(self.synth, step)
            try:
                winsound.PlaySound(wav_path, winsound.SND_FILENAME)
            finally:
                if os.path.exists(wav_path):
                    os.remove(wav_path)

            played += 1
            elapsed += step
            if self.on_chunk:
                self.on_chunk(played, elapsed)
        return played

    def _run_subprocess_backend(self, total_duration: float | None) -> int:
        played = 0
        elapsed = 0.0

        # Double-buffer: generate next chunk in background while current chunk plays
        next_path: str | None = None
        while not self._stop_event.is_set():
            step = self.chunk_seconds
            if total_duration is not None:
                remaining = total_duration - elapsed
                if remaining <= 0:
                    break
                step = min(step, remaining)

            if next_path is None:
                current_path = _write_temp_wav(self.synth, step)
            else:
                current_path = next_path
                next_path = None

            cmd = _build_play_command(self.backend, current_path)
            gen_result: dict[str, str] = {}

            def _pregenerate(next_step: float) -> None:
                if not self._stop_event.is_set():
                    gen_result["path"] = _write_temp_wav(self.synth, next_step)

            should_pregen = total_duration is None or (elapsed + step < total_duration)
            worker: threading.Thread | None = None
            try:
                self._current_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if should_pregen:
                    next_step = self.chunk_seconds
                    if total_duration is not None:
                        next_step = min(next_step, total_duration - (elapsed + step))
                    worker = threading.Thread(target=_pregenerate, args=(next_step,), daemon=True)
                    worker.start()

                while self._current_proc.poll() is None:
                    if self._stop_event.wait(0.05):
                        self._current_proc.terminate()
                        try:
                            self._current_proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            self._current_proc.kill()
                            self._current_proc.wait(timeout=2.0)
                        break

                if worker is not None:
                    worker.join(timeout=5.0)
                    next_path = gen_result.get("path")
            finally:
                self._current_proc = None
                if os.path.exists(current_path):
                    os.remove(current_path)

            if self._stop_event.is_set():
                break

            played += 1
            elapsed += step
            if self.on_chunk:
                self.on_chunk(played, elapsed)

        if next_path and os.path.exists(next_path):
            os.remove(next_path)

        return played
