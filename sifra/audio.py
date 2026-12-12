"""Audio helpers: content hash, duration, and a fast numpy waveform envelope."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass

import numpy as np


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class AudioInfo:
    duration: float | None
    peaks: np.ndarray | None  # normalised 0..1 envelope, len == bins
    bitrate_kbps: int | None = None


def sha256_file(path: str, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _duration_mutagen(path: str) -> float | None:
    try:
        from mutagen import File as MutagenFile

        f = MutagenFile(path)
        if f is not None and f.info is not None and getattr(f.info, "length", None):
            return float(f.info.length)
    except Exception:
        pass
    return None


def ffmpeg_exe() -> str | None:
    """Return system ffmpeg if on PATH, otherwise imageio-ffmpeg's bundled binary if available."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return None


def ffprobe_exe() -> str | None:
    return shutil.which("ffprobe")


def _duration_ffprobe(path: str) -> float | None:
    exe = ffprobe_exe()
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out else None
    except Exception:
        return None


def _envelope(samples: np.ndarray, bins: int) -> np.ndarray:
    samples = np.abs(samples.astype(np.float32))
    if samples.size == 0:
        return np.zeros(bins)
    edges = np.linspace(0, samples.size, bins + 1, dtype=int)
    starts = np.minimum(edges[:-1], samples.size - 1)
    peaks = np.maximum.reduceat(samples, starts)  # vectorised O(n)
    top = np.percentile(peaks, 98) or 1.0
    return np.clip(peaks / top, 0.04, 1.0)


def _peaks_ffmpeg(path: str, bins: int, rate: int = 2000) -> tuple[np.ndarray, float] | None:
    """Stream-decode to 2 kHz mono PCM: constant memory even for multi-GB files."""
    exe = ffmpeg_exe()
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "pipe:1"],
            capture_output=True, timeout=600)
        if proc.returncode != 0 or not proc.stdout:
            return None
        samples = np.frombuffer(proc.stdout, dtype=np.int16)
        return _envelope(samples, bins), samples.size / float(rate)
    except Exception:
        return None


def _peaks_wav(path: str, bins: int) -> tuple[np.ndarray, float] | None:
    try:
        if os.path.getsize(path) > 150 * 1024 * 1024:
            return None
        with wave.open(path) as w:
            rate, width, ch, frames = w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()
            if width not in (1, 2, 4):
                return None
            raw = w.readframes(frames)
        arr = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}[width]).astype(np.float32)
        if width == 1:
            arr -= 128
        if ch > 1:
            arr = arr[: arr.size // ch * ch].reshape(-1, ch).mean(axis=1)
        return _envelope(arr, bins), frames / float(rate)
    except Exception:
        return None


def extract_audio_from_video(video_path: str, digest: str, workdir: str) -> str:
    """Extract a mono 16 kHz MP3 audio track from a video file using FFmpeg."""
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("FFmpeg is required to extract audio from video files.")
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, f"{digest[:24]}_extracted.mp3")
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    # One fast pass to speech-grade audio. 48 kbps mono is plenty for transcription and
    # keeps long recordings small for faster Gemini uploads; -threads 0 uses all cores.
    cmd = [exe, "-v", "error", "-y", "-i", video_path, "-map", "0:a:0", "-vn",
           "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "48k",
           "-threads", "0", out]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
        raise RuntimeError("Could not extract an audio track from this video file.")
    return out


def make_preview(path: str, digest: str, workdir: str) -> str | None:
    """Small 32 kbps mono preview so the browser player stays smooth for huge recordings."""
    exe = ffmpeg_exe()
    if not exe:
        return None
    out = os.path.join(workdir, f"{digest[:16]}_preview.mp3")
    if os.path.exists(out):
        return out
    try:
        subprocess.run([exe, "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
                        "-b:a", "32k", out], check=True, capture_output=True, timeout=1800)
        return out
    except Exception:
        return None


def analyse_audio(path: str, ext: str, bins: int = 140) -> AudioInfo:
    duration = _duration_mutagen(path) or _duration_ffprobe(path)
    peaks = None
    res_ff = _peaks_ffmpeg(path, bins)
    if res_ff:
        peaks, duration = res_ff[0], duration or res_ff[1]
    if peaks is None and ext == ".wav":
        res = _peaks_wav(path, bins)
        if res:
            peaks, duration = res[0], duration or res[1]
    bitrate = int(os.path.getsize(path) * 8 / duration / 1000) if duration else None
    return AudioInfo(duration, peaks, bitrate)
