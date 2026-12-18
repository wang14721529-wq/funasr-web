"""Flask web service and HTTP API for FunASR offline and streaming transcription."""

from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

from flask import Flask, Response, jsonify, request, send_file

from .audio import ensure_ffmpeg_on_path, find_ffmpeg, pcm16_bytes_to_float32, to_wav16k
from .config import AppConfig
from .engine import FunASRTranscriber, Transcriber
from .exporters import safe_filename, write_ass, write_docx, write_srt, write_txt
from .formatting import build_text
from .memory import cleanup_after_task, mem_snapshot, trim_working_set

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

AudioConverter = Callable[[str | Path, str | Path], Any]


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "on", "yes")


def _torch_info() -> tuple[str | None, bool, str | None]:
    try:
        import torch  # type: ignore[import-not-found]

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        return str(torch.__version__), cuda_ok, gpu_name
    except Exception:
        return None, False, None


def create_app(
    config: AppConfig | None = None,
    transcriber: Transcriber | None = None,
    *,
    audio_converter: AudioConverter | None = None,
    start_watchdog: bool = False,
    sync_tasks: bool = False,
) -> Flask:
    """Create and configure the Flask application.

    Parameters
    ----------
    config:
        Runtime settings (directories, default device, idle unload, etc.).
    transcriber:
        Injectable transcription backend; defaults to :class:`FunASRTranscriber`.
    audio_converter:
        Injectable audio-to-16kHz-WAV converter; defaults to ``to_wav16k``.
    start_watchdog:
        When ``True`` and ``config.idle_unload_seconds > 0``, starts a daemon
        thread that unloads idle models.
    sync_tasks:
        When ``True``, ``/api/transcribe`` executes tasks synchronously in the
        request thread (useful for deterministic unit tests).
    """
    cfg = config or AppConfig.from_env()
    cfg.ensure_dirs()

    ffmpeg_bin = find_ffmpeg(cfg.ffmpeg_path)
    ensure_ffmpeg_on_path(ffmpeg_bin)

    engine: Transcriber = transcriber if transcriber is not None else FunASRTranscriber(cfg)
    converter: AudioConverter = (
        audio_converter
        if audio_converter is not None
        else (lambda src, dst: to_wav16k(src, dst, ffmpeg_path=ffmpeg_bin))
    )

    app = Flask(__name__)
    tasks: dict[str, dict[str, Any]] = {}
    tasks_lock = threading.Lock()
    last_activity = [time.time()]

    app.config["FUNASR_CONFIG"] = cfg
    app.config["FUNASR_TASKS"] = tasks

    def touch_activity() -> None:
        last_activity[0] = time.time()

    def run_task(
        tid: str,
        src_path: Path,
        device: str,
        want_ts: bool,
        hotword: str,
        base_name: str,
    ) -> None:
        task = tasks[tid]
        touch_activity()
        try:
            task["status"] = "prep"
            task["message"] = "Converting audio to 16kHz mono WAV"
            wav_path = cfg.upload_dir / f"{tid}_16k.wav"
            converter(src_path, wav_path)

            if not engine.loaded_models():
                task["status"] = "loading"
                task["message"] = "Loading recognition model"
                if hasattr(engine, "get_model"):
                    engine.get_model(device)

            task["status"] = "transcribing"
            task["message"] = "Transcribing audio..."
            task["started_transcribe"] = time.time()

            full_text, segments = engine.transcribe_file(
                wav_path,
                device=device,
                hotword=hotword,
                batch_size_s=300,
            )

            if not full_text:
                task["status"] = "done"
                task["message"] = "Done, but no speech was detected"
                task["progress"] = 100
                task["text"] = ""
                task["plain"] = ""
                task["segments"] = []
                return

            txt_body = build_text(segments, full_text, with_timestamps=want_ts)
            txt_path = cfg.output_dir / f"{tid}_{base_name}.txt"
            docx_path = cfg.output_dir / f"{tid}_{base_name}.docx"
            write_txt(txt_path, txt_body)
            write_docx(docx_path, base_name, segments, full_text, with_timestamps=want_ts)

            task["status"] = "done"
            task["progress"] = 100
            task["message"] = f"Done ({len(segments)} segment(s))"
            task["text"] = txt_body
            task["plain"] = full_text
            task["segments"] = segments
            task["files"] = {"txt": str(txt_path), "docx": str(docx_path)}
        except Exception as exc:
            task["status"] = "error"
            task["message"] = f"{type(exc).__name__}: {exc}"
            task["trace"] = traceback.format_exc()
        finally:
            task["finished"] = time.time()
            cleanup_after_task()
            touch_activity()

    def idle_watchdog() -> None:
        if cfg.idle_unload_seconds <= 0:
            return
        while True:
            time.sleep(30)
            try:
                if not engine.loaded_models():
                    continue
                with tasks_lock:
                    busy = any(
                        t.get("status") in ("prep", "loading", "transcribing")
                        for t in tasks.values()
                    )
                if busy:
                    continue
                if time.time() - last_activity[0] < cfg.idle_unload_seconds:
                    continue
                print(
                    f"[info] Idle for {cfg.idle_unload_seconds}s, unloading model to free memory.",
                    flush=True,
                )
                engine.unload()
                last_activity[0] = time.time()
            except Exception:
                pass

    if start_watchdog and cfg.idle_unload_seconds > 0:
        threading.Thread(target=idle_watchdog, daemon=True).start()

    @app.route("/")
    def index() -> Response:
        html = STATIC_INDEX.read_text(encoding="utf-8")
        return Response(html, mimetype="text/html; charset=utf-8")

    @app.route("/api/transcribe", methods=["POST"])
    def api_transcribe() -> Any:
        if "file" not in request.files:
            return jsonify({"ok": False, "error": "No file uploaded"}), 400
        uploaded = request.files["file"]
        if not uploaded.filename:
            return jsonify({"ok": False, "error": "Empty filename"}), 400

        device = request.form.get("device") or cfg.device
        want_ts = _parse_bool(request.form.get("timestamp"), default=True)
        hotword = request.form.get("hotword", "")

        tid = uuid.uuid4().hex[:12]
        ext = os.path.splitext(uploaded.filename)[1] or ".audio"
        base_name = safe_filename(uploaded.filename, default="transcript")
        src_path = cfg.upload_dir / f"{tid}{ext}"
        uploaded.save(str(src_path))

        with tasks_lock:
            tasks[tid] = {
                "tid": tid,
                "name": base_name,
                "status": "queued",
                "progress": 0,
                "message": "Queued",
                "created": time.time(),
                "device": device,
                "want_ts": want_ts,
                "files": {},
            }

        if sync_tasks:
            run_task(tid, src_path, device, want_ts, hotword, base_name)
        else:
            threading.Thread(
                target=run_task,
                args=(tid, src_path, device, want_ts, hotword, base_name),
                daemon=True,
            ).start()
        return jsonify({"ok": True, "tid": tid})

    @app.route("/api/progress/<tid>")
    def api_progress(tid: str) -> Any:
        task = tasks.get(tid)
        if not task:
            return jsonify({"ok": False, "error": "Task not found"}), 404
        elapsed = 0.0
        if task.get("started_transcribe"):
            end = task.get("finished") or time.time()
            elapsed = round(end - task["started_transcribe"], 1)
        elif task.get("created"):
            elapsed = round(time.time() - task["created"], 1)
        return jsonify(
            {
                "ok": True,
                "status": task["status"],
                "progress": task.get("progress", 0),
                "message": task.get("message", ""),
                "elapsed": elapsed,
                "name": task.get("name", ""),
                "has_files": bool(task.get("files")),
            }
        )

    @app.route("/api/result/<tid>")
    def api_result(tid: str) -> Any:
        task = tasks.get(tid)
        if not task:
            return jsonify({"ok": False, "error": "Task not found"}), 404
        return jsonify(
            {
                "ok": True,
                "status": task["status"],
                "text": task.get("text", ""),
                "plain": task.get("plain", ""),
                "segments": task.get("segments", []),
                "message": task.get("message", ""),
                "trace": task.get("trace", ""),
            }
        )

    @app.route("/api/download/<tid>/<fmt>")
    def api_download(tid: str, fmt: str) -> Any:
        task = tasks.get(tid)
        if not task:
            return "Task not found", 404
        fmt_lower = (fmt or "").lower()

        if fmt_lower in ("srt", "ass"):
            if task.get("status") != "done":
                return "Task not completed", 404
            segments = task.get("segments") or []
            if not segments:
                return "No segments available for subtitle export", 400
            out_path = cfg.output_dir / f"{tid}_{task['name']}.{fmt_lower}"
            if fmt_lower == "srt":
                write_srt(out_path, segments)
                mimetype = "application/x-subrip"
            else:
                write_ass(out_path, segments, title=task.get("name", "Transcript"))
                mimetype = "text/x-ssa"
            return send_file(
                str(out_path),
                as_attachment=True,
                download_name=f"{task['name']}.{fmt_lower}",
                mimetype=mimetype,
            )

        if fmt_lower not in ("txt", "docx"):
            return f"Unsupported format: {fmt_lower}", 400

        files = task.get("files") or {}
        path = files.get(fmt_lower)
        if not path or not os.path.isfile(path):
            return "File not found", 404
        return send_file(path, as_attachment=True, download_name=f"{task['name']}.{fmt_lower}")

    @app.route("/api/partial", methods=["POST"])
    def api_partial() -> Any:
        if "file" not in request.files:
            return jsonify({"ok": False, "error": "No file uploaded"}), 400
        uploaded = request.files["file"]
        device = request.form.get("device") or cfg.device
        tmp_path = cfg.upload_dir / f"partial_{uuid.uuid4().hex[:8]}.wav"
        try:
            uploaded.save(str(tmp_path))
            text = engine.transcribe_partial(tmp_path, device=device)
            return jsonify({"ok": True, "text": text})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)[:200]}), 500
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            touch_activity()
            cleanup_after_task()

    @app.route("/api/stream/feed", methods=["POST"])
    def api_stream_feed() -> Any:
        sid = request.form.get("sid") or "default"
        device = request.form.get("device") or cfg.stream_device
        is_final = _parse_bool(request.form.get("final"), default=False)
        raw = request.files["file"].read() if "file" in request.files else b""
        if not raw:
            return jsonify({"ok": False, "error": "No audio data"}), 400
        try:
            samples = pcm16_bytes_to_float32(raw)
            text, used_device = engine.stream_feed(
                sid, samples, is_final=is_final, device=device
            )
            return jsonify({"ok": True, "text": text, "final": is_final, "device": used_device})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)[:200]}), 500
        finally:
            touch_activity()

    @app.route("/api/health")
    def api_health() -> Any:
        torch_ver, cuda_ok, gpu_name = _torch_info()
        return jsonify(
            {
                "ok": True,
                "ffmpeg": bool(ffmpeg_bin),
                "torch": torch_ver,
                "cuda_available": cuda_ok,
                "gpu": gpu_name,
                "model_cache": os.environ.get("MODELSCOPE_CACHE"),
                "models_loaded": engine.loaded_models(),
                "default_device": cfg.device,
                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS", str(cfg.blas_threads)),
                "idle_unload_seconds": cfg.idle_unload_seconds,
                "memory": mem_snapshot(),
            }
        )

    @app.route("/api/mem")
    def api_mem() -> Any:
        return jsonify(
            {
                "ok": True,
                "memory": mem_snapshot(),
                "models_loaded": engine.loaded_models(),
                "idle_unload_seconds": cfg.idle_unload_seconds,
            }
        )

    @app.route("/api/trim", methods=["GET", "POST"])
    def api_trim() -> Any:
        trim_working_set()
        return jsonify({"ok": True, "memory": mem_snapshot()})

    @app.route("/api/unload", methods=["POST", "GET"])
    def api_unload() -> Any:
        unloaded = engine.unload()
        return jsonify({"ok": True, "unloaded": unloaded})

    return app
