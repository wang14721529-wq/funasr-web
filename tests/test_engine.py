"""Unit tests for FunASRTranscriber configuration, device selection, and model resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from funasr_web.config import (
    AppConfig,
    DEFAULT_MODEL_ASR,
    DEFAULT_MODEL_PUNC,
    DEFAULT_MODEL_STREAM,
    DEFAULT_MODEL_VAD,
    LOCAL_ASR_DIRNAME,
    LOCAL_PUNC_DIRNAME,
    LOCAL_STREAM_DIRNAME,
    LOCAL_VAD_DIRNAME,
)
from funasr_web.engine import FunASRTranscriber, pick_device


def test_pick_device_explicit() -> None:
    assert pick_device("cpu") == "cpu"
    assert pick_device("cuda:0") == "cuda:0"
    assert pick_device("auto") in ("cpu", "cuda:0")


def test_resolve_model_specs_default_and_local(tmp_path: Path) -> None:
    engine_default = FunASRTranscriber(AppConfig(data_dir=tmp_path))
    assert engine_default._resolve_model_specs() == (
        DEFAULT_MODEL_ASR,
        DEFAULT_MODEL_VAD,
        DEFAULT_MODEL_PUNC,
    )
    assert engine_default._resolve_stream_spec() == DEFAULT_MODEL_STREAM
    assert engine_default.loaded_models() == []
    assert engine_default.unload() is False

    # Incomplete local models directory raises FileNotFoundError
    bad_dir = tmp_path / "incomplete"
    bad_dir.mkdir()
    engine_bad = FunASRTranscriber(AppConfig(data_dir=tmp_path, models_dir=bad_dir))
    with pytest.raises(FileNotFoundError, match="Missing model directories"):
        engine_bad._resolve_model_specs()

    # Complete local models directory (under iic/ layout) resolves cleanly
    models_root = tmp_path / "models"
    for name in (LOCAL_ASR_DIRNAME, LOCAL_VAD_DIRNAME, LOCAL_PUNC_DIRNAME, LOCAL_STREAM_DIRNAME):
        (models_root / "iic" / name).mkdir(parents=True)

    engine_local = FunASRTranscriber(AppConfig(data_dir=tmp_path, models_dir=models_root))
    asr, vad, punc = engine_local._resolve_model_specs()
    assert asr.endswith(LOCAL_ASR_DIRNAME)
    assert vad.endswith(LOCAL_VAD_DIRNAME)
    assert punc.endswith(LOCAL_PUNC_DIRNAME)
    assert engine_local._resolve_stream_spec().endswith(LOCAL_STREAM_DIRNAME)
