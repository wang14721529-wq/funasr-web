"""Configuration, official ModelScope model IDs, and runtime environment tuning."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Official FunASR / ModelScope model identifiers used by this project.
# Weights are NOT bundled; FunASR downloads them from ModelScope on first use,
# or loads them from a local directory when `models_dir` is provided.
DEFAULT_MODEL_ASR = "paraformer-zh"
DEFAULT_MODEL_VAD = "fsmn-vad"
DEFAULT_MODEL_PUNC = "ct-punc"
DEFAULT_MODEL_STREAM = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online"

# Full ModelScope repository names (used when resolving a local --models-dir).
MODELSCOPE_ASR_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
MODELSCOPE_VAD_ID = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
MODELSCOPE_PUNC_ID = "iic/punc_ct-transformer_cn-en-common-vocab471067-large"
MODELSCOPE_STREAM_ID = DEFAULT_MODEL_STREAM

LOCAL_ASR_DIRNAME = "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
LOCAL_VAD_DIRNAME = "speech_fsmn_vad_zh-cn-16k-common-pytorch"
LOCAL_PUNC_DIRNAME = "punc_ct-transformer_cn-en-common-vocab471067-large"
LOCAL_STREAM_DIRNAME = "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online"


def default_data_dir() -> Path:
    """Return the default writable directory for uploads and generated outputs."""
    env_data = os.environ.get("FUNASR_WEB_DATA_DIR")
    if env_data:
        return Path(env_data)
    env_root = os.environ.get("ASR_ROOT")
    if env_root:
        return Path(env_root) / "data"
    return Path.home() / ".funasr-web"


def configure_runtime_env(
    cache_dir: str | Path | None = None,
    blas_threads: int | str = 4,
) -> None:
    """Apply thread caps and optional model cache env vars before importing numpy/torch.

    Capping OpenBLAS/OMP/MKL threads prevents scipy-openblas bundled with numpy 2.x
    from reserving hundreds of MB of per-thread scratch buffers on high-core CPUs.
    """
    threads = str(blas_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", threads)
    os.environ.setdefault("OMP_NUM_THREADS", threads)
    os.environ.setdefault("MKL_NUM_THREADS", threads)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    resolved_cache: Path | None = None
    if cache_dir is not None:
        resolved_cache = Path(cache_dir)
    elif os.environ.get("FUNASR_CACHE_DIR"):
        resolved_cache = Path(os.environ["FUNASR_CACHE_DIR"])
    elif os.environ.get("ASR_ROOT"):
        resolved_cache = Path(os.environ["ASR_ROOT"])

    if resolved_cache is not None:
        os.environ.setdefault("MODELSCOPE_CACHE", str(resolved_cache / "modelscope"))
        os.environ.setdefault("FUNASR_CACHE", str(resolved_cache / "funasr"))
        os.environ.setdefault("HF_HOME", str(resolved_cache / "hf"))


def resolve_local_model_path(models_dir: str | Path, dirname: str) -> str | None:
    """Look up `<models_dir>/<dirname>` or `<models_dir>/iic/<dirname>`."""
    base = Path(models_dir)
    for candidate in (base / dirname, base / "iic" / dirname):
        if candidate.is_dir():
            return str(candidate)
    return None


@dataclass
class AppConfig:
    """Runtime configuration for the FunASR web server and engine."""

    host: str = "127.0.0.1"
    port: int = 7880
    device: str = "auto"
    stream_device: str = "auto"
    data_dir: Path = field(default_factory=default_data_dir)
    cache_dir: Path | None = None
    models_dir: Path | None = None
    ffmpeg_path: str | None = None
    idle_unload_seconds: int = 600
    blas_threads: int = 4
    model_asr: str = DEFAULT_MODEL_ASR
    model_vad: str = DEFAULT_MODEL_VAD
    model_punc: str = DEFAULT_MODEL_PUNC
    model_stream: str = DEFAULT_MODEL_STREAM
    warmup_stream: bool = False
    disable_update: bool = True

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "outputs"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> AppConfig:
        """Build an AppConfig populated from environment variables."""
        cache_env = os.environ.get("FUNASR_CACHE_DIR") or os.environ.get("ASR_ROOT")
        models_env = os.environ.get("FUNASR_MODELS_DIR")
        return cls(
            host=os.environ.get("FUNASR_WEB_HOST", "127.0.0.1"),
            port=int(os.environ.get("FUNASR_WEB_PORT", "7880")),
            device=os.environ.get("ASR_DEVICE", "auto") or "auto",
            stream_device=os.environ.get("ASR_STREAM_DEVICE", "auto") or "auto",
            data_dir=default_data_dir(),
            cache_dir=Path(cache_env) if cache_env else None,
            models_dir=Path(models_env) if models_env else None,
            ffmpeg_path=os.environ.get("FUNASR_FFMPEG") or os.environ.get("FFMPEG_PATH"),
            idle_unload_seconds=int(os.environ.get("ASR_IDLE_UNLOAD", "600")),
            blas_threads=int(os.environ.get("OPENBLAS_NUM_THREADS", "4")),
            model_asr=os.environ.get("FUNASR_MODEL_ASR", DEFAULT_MODEL_ASR),
            model_vad=os.environ.get("FUNASR_MODEL_VAD", DEFAULT_MODEL_VAD),
            model_punc=os.environ.get("FUNASR_MODEL_PUNC", DEFAULT_MODEL_PUNC),
            model_stream=os.environ.get("FUNASR_MODEL_STREAM", DEFAULT_MODEL_STREAM),
        )
