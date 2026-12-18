"""FunASR model management, offline/chunked transcription, and stateful streaming."""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from .audio import group_vad_segments, read_wav16k
from .config import (
    AppConfig,
    LOCAL_ASR_DIRNAME,
    LOCAL_PUNC_DIRNAME,
    LOCAL_STREAM_DIRNAME,
    LOCAL_VAD_DIRNAME,
    configure_runtime_env,
    resolve_local_model_path,
)
from .formatting import parse_result
from .memory import cleanup_after_task, trim_working_set


def pick_device(requested: str | None) -> str:
    """Resolve ``'auto'``/empty device strings to ``'cuda:0'`` when CUDA is available."""
    dev = (requested or "").strip()
    if dev and dev.lower() != "auto":
        return dev
    try:
        import torch  # type: ignore[import-not-found]

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


@runtime_checkable
class Transcriber(Protocol):
    """Minimal transcriber interface consumed by the Flask server and CLI."""

    def transcribe_file(
        self,
        wav_path: str | Path,
        *,
        device: str | None = None,
        hotword: str = "",
        batch_size_s: int = 300,
    ) -> tuple[str, list[dict[str, Any]]]: ...

    def transcribe_partial(
        self,
        audio_path: str | Path,
        *,
        device: str | None = None,
    ) -> str: ...

    def stream_feed(
        self,
        sid: str,
        samples: Any,
        *,
        is_final: bool = False,
        device: str | None = None,
    ) -> tuple[str, str]: ...

    def transcribe_chunked(
        self,
        wav_path: str | Path,
        *,
        device: str | None = None,
        hotword: str = "",
        batch_size_s: int = 300,
        chunk_seconds: float = 150.0,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]: ...

    def loaded_models(self) -> list[str]: ...

    def unload(self) -> bool: ...


class FunASRTranscriber:
    """Lazy-loading, single-slot FunASR engine (Paraformer + FSMN-VAD + CT-Punc + online streaming)."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig.from_env()
        self._model: Any = None
        self._model_device: str | None = None
        self._model_lock = threading.Lock()

        self._stream_models: dict[str, Any] = {}
        self._stream_sessions: dict[str, dict[str, Any]] = {}
        self._stream_lock = threading.Lock()
        self._stream_model_lock = threading.Lock()

    def _resolve_model_specs(self) -> tuple[str, str, str]:
        """Resolve (asr, vad, punc) from local models_dir if set, else ModelScope IDs."""
        if self.config.models_dir is not None:
            asr = resolve_local_model_path(self.config.models_dir, LOCAL_ASR_DIRNAME)
            vad = resolve_local_model_path(self.config.models_dir, LOCAL_VAD_DIRNAME)
            punc = resolve_local_model_path(self.config.models_dir, LOCAL_PUNC_DIRNAME)
            missing = [
                name
                for name, found in (
                    (LOCAL_ASR_DIRNAME, asr),
                    (LOCAL_VAD_DIRNAME, vad),
                    (LOCAL_PUNC_DIRNAME, punc),
                )
                if not found
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing model directories under {self.config.models_dir}: {', '.join(missing)}"
                )
            assert asr and vad and punc
            return asr, vad, punc
        return self.config.model_asr, self.config.model_vad, self.config.model_punc

    def _resolve_stream_spec(self) -> str:
        if self.config.models_dir is not None:
            local = resolve_local_model_path(self.config.models_dir, LOCAL_STREAM_DIRNAME)
            if local:
                return local
        return self.config.model_stream

    def get_model(self, device: str | None = None) -> Any:
        """Lazily load a single offline ASR+VAD+Punc pipeline instance.

        Keeping a single cached instance avoids duplicating multi-GB weights across
        CPU and GPU if different endpoints specify different devices.
        """
        configure_runtime_env(self.config.cache_dir, self.config.blas_threads)
        target_device = pick_device(device or self.config.device)

        with self._model_lock:
            if self._model is not None:
                if target_device != self._model_device:
                    print(
                        f"[warn] Requested device={target_device}, reusing already loaded "
                        f"model on {self._model_device} to avoid duplicating memory.",
                        flush=True,
                    )
                return self._model

            asr_spec, vad_spec, punc_spec = self._resolve_model_specs()
            from funasr import AutoModel  # type: ignore[import-not-found]

            print(f"[info] Loading FunASR offline models (device={target_device})...", flush=True)
            t0 = time.time()
            model = AutoModel(
                model=asr_spec,
                vad_model=vad_spec,
                punc_model=punc_spec,
                device=target_device,
                disable_update=self.config.disable_update,
            )
            self._model = model
            self._model_device = target_device
            print(f"[info] Models loaded in {time.time() - t0:.1f}s", flush=True)
            return model

    def get_stream_model(self, device: str | None = None) -> Any:
        """Lazily load the online streaming Paraformer model."""
        configure_runtime_env(self.config.cache_dir, self.config.blas_threads)
        target_device = pick_device(device or self.config.stream_device)
        with self._stream_model_lock:
            if target_device in self._stream_models:
                return self._stream_models[target_device]
            from funasr import AutoModel  # type: ignore[import-not-found]

            spec = self._resolve_stream_spec()
            model = AutoModel(
                model=spec,
                device=target_device,
                disable_update=self.config.disable_update,
            )
            self._stream_models[target_device] = model
            return model

    def loaded_models(self) -> list[str]:
        return [self._model_device] if self._model is not None and self._model_device else []

    def unload(self) -> bool:
        """Unload cached offline model weights and reclaim RAM/VRAM."""
        with self._model_lock:
            if self._model is None:
                return False
            self._model = None
            self._model_device = None
            gc.collect()
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            trim_working_set()
            return True

    def transcribe_file(
        self,
        wav_path: str | Path,
        *,
        device: str | None = None,
        hotword: str = "",
        batch_size_s: int = 300,
    ) -> tuple[str, list[dict[str, Any]]]:
        model = self.get_model(device)
        kwargs: dict[str, Any] = {}
        if hotword and hotword.strip():
            kwargs["hotword"] = hotword.strip()
        res = model.generate(input=str(wav_path), batch_size_s=batch_size_s, **kwargs)
        return parse_result(res)

    def transcribe_partial(
        self,
        audio_path: str | Path,
        *,
        device: str | None = None,
    ) -> str:
        model = self.get_model(device)
        res = model.generate(
            input=str(audio_path),
            cache={},
            language="zh",
            use_itn=True,
            batch_size_s=60,
        )
        if not res:
            return ""
        return (res[0].get("text") or "").strip()

    def stream_feed(
        self,
        sid: str,
        samples: Any,
        *,
        is_final: bool = False,
        device: str | None = None,
    ) -> tuple[str, str]:
        target_device = pick_device(device or self.config.stream_device)
        with self._stream_lock:
            sess = self._stream_sessions.get(sid)
            if sess is None:
                sess = {"cache": {}}
                self._stream_sessions[sid] = sess

            model = None
            last_exc: Exception | None = None
            candidates = [target_device, "cpu"] if target_device != "cpu" else ["cpu"]
            for dev in candidates:
                try:
                    model = self.get_stream_model(dev)
                    sess["device"] = dev
                    break
                except Exception as exc:
                    last_exc = exc
            if model is None:
                assert last_exc is not None
                raise last_exc

            res = model.generate(
                input=samples,
                cache=sess["cache"],
                is_final=is_final,
                chunk_size=[0, 8, 4],
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
            text = ""
            if res:
                text = (res[0].get("text") or "").strip()
            actual_device = str(sess.get("device", target_device))
            if is_final:
                self._stream_sessions.pop(sid, None)
        return text, actual_device

    def warmup_stream(self, device: str | None = None) -> float:
        """Pre-load the streaming model and run a 0.5s silence chunk."""
        import numpy as np  # type: ignore[import-not-found]

        t0 = time.time()
        dev = pick_device(device or self.config.stream_device)
        model = self.get_stream_model(dev)
        silence = np.zeros(int(16000 * 0.5), dtype=np.float32)
        model.generate(
            input=silence,
            cache={},
            is_final=False,
            chunk_size=[0, 8, 4],
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1,
        )
        return round(time.time() - t0, 2)

    def transcribe_chunked(
        self,
        wav_path: str | Path,
        *,
        device: str | None = None,
        hotword: str = "",
        batch_size_s: int = 300,
        chunk_seconds: float = 150.0,
        progress_cb: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        """Run VAD -> silence-bounded chunking -> chunk-by-chunk ASR+Punc with progress."""
        configure_runtime_env(self.config.cache_dir, self.config.blas_threads)
        t0 = time.time()
        dev = pick_device(device or self.config.device)
        asr_spec, vad_spec, punc_spec = self._resolve_model_specs()

        def emit(pct: int, msg: str) -> None:
            if progress_cb is not None:
                progress_cb(pct, msg)

        samples, duration = read_wav16k(wav_path)

        from funasr import AutoModel  # type: ignore[import-not-found]

        emit(8, "Running VAD segmentation")
        vad = AutoModel(
            model=vad_spec,
            device=dev,
            disable_update=self.config.disable_update,
            log_level="ERROR",
        )
        vres = vad.generate(input=str(wav_path), max_single_segment_time=30000)
        vad_segs = (vres[0].get("value") or []) if vres else []
        if not vad_segs:
            vad_segs = [[0, int(duration * 1000)]]

        chunks = group_vad_segments(vad_segs, target_chunk_s=chunk_seconds)
        total_chunks = max(1, len(chunks))
        emit(12, f"Split into {total_chunks} chunk(s), starting recognition")

        asr = AutoModel(
            model=asr_spec,
            punc_model=punc_spec,
            device=dev,
            disable_update=self.config.disable_update,
            log_level="ERROR",
        )
        kwargs: dict[str, Any] = {}
        if hotword and hotword.strip():
            kwargs["hotword"] = hotword.strip()

        out_segments_ms: list[dict[str, Any]] = []
        texts: list[str] = []
        for idx, group in enumerate(chunks, 1):
            chunk_start_ms, chunk_end_ms = group[0][0], group[-1][1]
            start_sample = int(chunk_start_ms * 16)
            end_sample = int(chunk_end_ms * 16)
            piece = samples[start_sample:end_sample]
            try:
                res = asr.generate(input=piece, batch_size_s=batch_size_s, **kwargs)
            except TypeError:
                res = asr.generate(input=piece, batch_size_s=batch_size_s)

            txt = ""
            if res:
                item = res[0]
                txt = (item.get("text") or "").strip()
                sent_info = item.get("sentence_info") or []
                for sent in sent_info:
                    stxt = (sent.get("text") or "").strip()
                    if not stxt:
                        continue
                    out_segments_ms.append(
                        {
                            "start": chunk_start_ms + float(sent.get("start") or 0),
                            "end": chunk_start_ms + float(sent.get("end") or 0),
                            "text": stxt,
                        }
                    )
                if txt and not sent_info:
                    out_segments_ms.append(
                        {
                            "start": float(chunk_start_ms),
                            "end": float(chunk_end_ms),
                            "text": txt,
                        }
                    )
            if txt:
                texts.append(txt)

            pct = 12 + int(83 * idx / total_chunks)
            emit(
                pct,
                f"Transcribing chunk {idx}/{total_chunks} "
                f"({int(chunk_end_ms / 1000)}s / {int(duration)}s)",
            )

        emit(96, "Finalizing transcript")
        full_text = "".join(texts)
        if not out_segments_ms and full_text:
            out_segments_ms = [{"start": 0.0, "end": round(duration * 1000.0, 1), "text": full_text}]

        cleanup_after_task()
        return {
            "text": full_text,
            "segments": out_segments_ms,
            "duration": round(duration, 1),
            "device": dev,
            "seconds": round(time.time() - t0, 1),
            "error": "" if full_text else "No speech detected",
        }
