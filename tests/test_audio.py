"""Unit tests for audio helpers, VAD chunk grouping, and configuration."""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from funasr_web.audio import (
    find_ffmpeg,
    group_vad_segments,
    pcm16_bytes_to_float32,
    read_wav16k,
    to_wav16k,
)
from funasr_web.config import AppConfig, resolve_local_model_path


def _make_wav(path: Path, *, rate: int = 16000, channels: int = 1, duration_s: float = 0.2) -> Path:
    nframes = int(rate * duration_s)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        frame = struct.pack("<h", 1000) * channels
        w.writeframes(frame * nframes)
    return path


def test_group_vad_segments_respects_boundaries() -> None:
    segs = [
        [0, 50000],
        [52000, 100000],
        [105000, 160000],  # span reaches 160s >= 150s -> flush chunk 1
        [165000, 200000],
    ]
    chunks = group_vad_segments(segs, target_chunk_s=150.0)
    assert len(chunks) == 2
    assert chunks[0] == [(0, 50000), (52000, 100000), (105000, 160000)]
    assert chunks[1] == [(165000, 200000)]
    assert group_vad_segments([], target_chunk_s=150.0) == []


def test_pcm16_bytes_to_float32() -> None:
    raw = struct.pack("<3h", 0, 16384, -32768)
    samples = pcm16_bytes_to_float32(raw)
    assert pytest.approx(float(samples[0]), abs=1e-5) == 0.0
    assert pytest.approx(float(samples[1]), abs=1e-5) == 0.5
    assert pytest.approx(float(samples[2]), abs=1e-5) == -1.0

    with pytest.raises(ValueError):
        pcm16_bytes_to_float32(b"\x00\x01\x02")


def test_read_wav16k_valid_and_invalid(tmp_path: Path) -> None:
    good = _make_wav(tmp_path / "ok.wav", rate=16000, channels=1, duration_s=0.25)
    samples, dur = read_wav16k(good)
    assert len(samples) == 4000
    assert pytest.approx(dur, abs=1e-3) == 0.25

    bad = _make_wav(tmp_path / "stereo.wav", rate=44100, channels=2, duration_s=0.1)
    with pytest.raises(RuntimeError, match="16000Hz 1ch 16bit"):
        read_wav16k(bad)


def test_to_wav16k_rejects_inplace(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "a.wav")
    with pytest.raises(ValueError, match="must differ"):
        to_wav16k(wav, wav)


@pytest.mark.ffmpeg
@pytest.mark.skipif(not find_ffmpeg(), reason="ffmpeg not available on PATH")
def test_to_wav16k_real_ffmpeg_conversion(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "stereo44k.wav", rate=44100, channels=2, duration_s=0.3)
    dst = tmp_path / "mono16k.wav"
    out = to_wav16k(src, dst, allow_torchaudio_fallback=False)
    assert out.is_file()
    samples, dur = read_wav16k(out)
    assert len(samples) > 4000
    assert pytest.approx(dur, abs=0.05) == 0.3


def test_config_from_env_and_local_model_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FUNASR_WEB_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FUNASR_WEB_PORT", "8899")
    monkeypatch.setenv("ASR_IDLE_UNLOAD", "120")
    cfg = AppConfig.from_env()
    assert cfg.data_dir == tmp_path / "data"
    assert cfg.port == 8899
    assert cfg.idle_unload_seconds == 120

    # Local model directory supports direct child and iic/ nested layout
    nested = tmp_path / "models" / "iic" / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
    nested.mkdir(parents=True)
    assert resolve_local_model_path(tmp_path / "models", "speech_fsmn_vad_zh-cn-16k-common-pytorch") == str(
        nested
    )
    assert resolve_local_model_path(tmp_path / "models", "nonexistent") is None
