"""Audio preprocessing (ffmpeg / torchaudio fallback), WAV reading, and VAD chunking."""

from __future__ import annotations

import array
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Sequence


def find_ffmpeg(explicit_path: str | None = None) -> str | None:
    """Locate ``ffmpeg`` from explicit arg, env vars, PATH, or optional imageio-ffmpeg."""
    candidates = [
        explicit_path,
        os.environ.get("FUNASR_FFMPEG"),
        os.environ.get("FFMPEG_PATH"),
        shutil.which("ffmpeg"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isfile(candidate):
            return candidate
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def ensure_ffmpeg_on_path(ffmpeg_path: str | None) -> None:
    """Prepend ffmpeg's directory to PATH so child processes (e.g. FunASR) can find it."""
    if not ffmpeg_path:
        return
    folder = os.path.dirname(os.path.abspath(ffmpeg_path))
    current = os.environ.get("PATH", "")
    if folder and folder not in current.split(os.pathsep):
        os.environ["PATH"] = folder + os.pathsep + current


def to_wav16k(
    src: str | Path,
    dst: str | Path,
    ffmpeg_path: str | None = None,
    allow_torchaudio_fallback: bool = True,
) -> Path:
    """Convert any audio/video file to 16 kHz mono 16-bit PCM WAV."""
    src_path = str(src)
    dst_path = str(dst)
    if os.path.abspath(src_path) == os.path.abspath(dst_path):
        raise ValueError("Source and destination paths must differ (ffmpeg cannot edit in-place)")

    ffmpeg = find_ffmpeg(ffmpeg_path)
    last_err = ""
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            src_path,
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            dst_path,
        ]
        kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = subprocess.run(cmd, **kwargs)
        if proc.returncode == 0 and os.path.isfile(dst_path):
            return Path(dst_path)
        last_err = (proc.stderr or b"").decode("utf-8", "replace")[-400:].strip()

    if allow_torchaudio_fallback:
        try:
            import torchaudio  # type: ignore[import-not-found]

            wav, sr = torchaudio.load(src_path)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            torchaudio.save(dst_path, wav, 16000)
            return Path(dst_path)
        except Exception as exc:
            if not last_err:
                last_err = str(exc)
            else:
                last_err = f"ffmpeg failed ({last_err}); torchaudio fallback failed ({exc})"

    if not ffmpeg and not last_err:
        raise RuntimeError("ffmpeg not found on PATH and torchaudio fallback is unavailable")
    raise RuntimeError(f"Audio conversion to 16kHz WAV failed: {last_err}")


def pcm16_bytes_to_float32(raw: bytes) -> Any:
    """Decode little-endian signed 16-bit PCM bytes into normalized float32 samples."""
    if len(raw) % 2 != 0:
        raise ValueError("PCM16 byte stream length must be even")
    try:
        import numpy as np  # type: ignore[import-not-found]

        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    except ImportError:
        arr = array.array("h")
        arr.frombytes(raw)
        if sys.byteorder != "little":
            arr.byteswap()
        return [x / 32768.0 for x in arr]


def read_wav16k(path: str | Path) -> tuple[Any, float]:
    """Read a 16 kHz mono 16-bit PCM WAV file into ``(float32_samples, duration_s)``."""
    with wave.open(str(path), "rb") as wav_file:
        rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        width = wav_file.getsampwidth()
        nframes = wav_file.getnframes()
        raw = wav_file.readframes(nframes)
    if (rate, channels, width) != (16000, 1, 2):
        raise RuntimeError(f"Expected 16000Hz 1ch 16bit WAV, got {rate}Hz {channels}ch {width * 8}bit")
    return pcm16_bytes_to_float32(raw), nframes / float(rate)


def group_vad_segments(
    segments: Sequence[Sequence[int | float]],
    target_chunk_s: float = 150.0,
) -> list[list[tuple[int, int]]]:
    """Merge consecutive VAD ``[start_ms, end_ms]`` spans into silence-bounded chunks.

    Each returned chunk is a non-empty list of ``(start_ms, end_ms)`` tuples whose
    total span reaches at least ``target_chunk_s`` seconds (except possibly the last),
    never cutting in the middle of a VAD speech segment.
    """
    target_ms = max(1.0, float(target_chunk_s)) * 1000.0
    chunks: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for seg in segments:
        start_ms, end_ms = int(seg[0]), int(seg[1])
        current.append((start_ms, end_ms))
        if (end_ms - current[0][0]) >= target_ms:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks
