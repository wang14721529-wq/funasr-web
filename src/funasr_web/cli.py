"""Command-line interface for running the FunASR web server and offline chunked CLI."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from .audio import find_ffmpeg, to_wav16k
from .config import AppConfig, configure_runtime_env
from .engine import FunASRTranscriber, Transcriber
from .exporters import safe_filename, write_ass, write_docx, write_srt, write_txt
from .formatting import build_text
from .server import create_app


def _emit_progress(pct: int, msg: str) -> None:
    print(f"PROGRESS {int(pct)} {msg}", flush=True)


def run_transcribe_cli(
    args: argparse.Namespace,
    *,
    transcriber: Transcriber | None = None,
    audio_converter: Callable[[str | Path, str | Path], Any] | None = None,
) -> int:
    """Execute the ``transcribe`` subcommand (VAD-chunked long-audio transcription)."""
    cfg = AppConfig.from_env()
    if args.models_dir:
        cfg.models_dir = Path(args.models_dir)
    if args.cache_dir:
        cfg.cache_dir = Path(args.cache_dir)
    if args.ffmpeg:
        cfg.ffmpeg_path = args.ffmpeg
    if args.device:
        cfg.device = args.device

    configure_runtime_env(cfg.cache_dir, cfg.blas_threads)
    engine: Transcriber = transcriber if transcriber is not None else FunASRTranscriber(cfg)
    converter = (
        audio_converter
        if audio_converter is not None
        else (lambda src, dst: to_wav16k(src, dst, ffmpeg_path=cfg.ffmpeg_path))
    )

    progress_cb = _emit_progress if not args.quiet else None

    if progress_cb:
        progress_cb(3, "Converting audio to 16kHz mono WAV")

    tmpdir = Path(tempfile.mkdtemp(prefix="funasr_web_"))
    wav_path = tmpdir / "a16k.wav"
    try:
        converter(args.audio, wav_path)
        hotword_str = " ".join(args.hotword) if args.hotword else ""
        res = engine.transcribe_chunked(
            wav_path,
            device=args.device,
            hotword=hotword_str,
            batch_size_s=args.batch,
            chunk_seconds=args.chunk,
            progress_cb=progress_cb,
        )
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2
    finally:
        if not args.keep_wav:
            shutil.rmtree(tmpdir, ignore_errors=True)

    segments_ms = res.get("segments") or []
    full_text = res.get("text") or ""

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = args.format
    if fmt == "auto":
        ext = out_path.suffix.lower().lstrip(".")
        fmt = ext if ext in ("json", "txt", "srt", "ass", "docx") else "json"

    title = safe_filename(args.audio, default="transcript")
    if fmt == "json":
        json_segments = [
            {
                "start": round(float(s["start"]) / 1000.0, 2) if s.get("start") is not None else 0.0,
                "end": round(float(s["end"]) / 1000.0, 2) if s.get("end") is not None else 0.0,
                "text": s.get("text", ""),
            }
            for s in segments_ms
        ]
        payload = {
            "text": full_text,
            "segments": json_segments,
            "duration": res.get("duration", 0.0),
            "device": res.get("device", ""),
            "seconds": res.get("seconds", 0.0),
            "error": res.get("error", ""),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    elif fmt == "txt":
        write_txt(out_path, build_text(segments_ms, full_text, with_timestamps=args.timestamps))
    elif fmt == "srt":
        write_srt(out_path, segments_ms)
    elif fmt == "ass":
        write_ass(out_path, segments_ms, title=title)
    elif fmt == "docx":
        write_docx(out_path, title, segments_ms, full_text, with_timestamps=args.timestamps)
    else:
        print(json.dumps({"error": f"Unsupported output format: {fmt}"}, ensure_ascii=False))
        return 2

    if progress_cb:
        progress_cb(100, f"Done: {len(full_text)} chars / {res.get('seconds', 0.0)}s")
    print(
        json.dumps(
            {"ok": True, "chars": len(full_text), "seconds": res.get("seconds", 0.0)},
            ensure_ascii=False,
        )
    )
    return 0


def run_serve_cli(args: argparse.Namespace) -> int:
    """Execute the ``serve`` subcommand (Flask web UI + HTTP API)."""
    cfg = AppConfig.from_env()
    cfg.host = args.host
    cfg.port = args.port
    cfg.device = args.device
    cfg.stream_device = args.stream_device
    cfg.idle_unload_seconds = args.idle_unload
    cfg.blas_threads = args.blas_threads
    cfg.warmup_stream = args.warmup_stream
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.cache_dir:
        cfg.cache_dir = Path(args.cache_dir)
    if args.models_dir:
        cfg.models_dir = Path(args.models_dir)
    if args.ffmpeg:
        cfg.ffmpeg_path = args.ffmpeg

    configure_runtime_env(cfg.cache_dir, cfg.blas_threads)
    engine = FunASRTranscriber(cfg)
    app = create_app(cfg, transcriber=engine, start_watchdog=True)

    ffmpeg_bin = find_ffmpeg(cfg.ffmpeg_path)
    print("=" * 60)
    print(f" FunASR Web server:   http://{cfg.host}:{cfg.port}")
    print(f" Data directory:      {cfg.data_dir}")
    print(f" Default device:      {cfg.device}")
    print(f" FFmpeg:              {ffmpeg_bin or 'not found (torchaudio fallback)'}")
    print(f" Idle auto-unload:    {cfg.idle_unload_seconds}s (0 = disabled)")
    print("=" * 60, flush=True)

    if cfg.warmup_stream:
        def _warmup() -> None:
            try:
                sec = engine.warmup_stream(cfg.stream_device)
                print(f"[info] Streaming model warmed up in {sec}s", flush=True)
            except Exception as exc:
                print(f"[warn] Streaming warmup failed: {exc}", flush=True)

        threading.Thread(target=_warmup, daemon=True).start()

    app.run(host=cfg.host, port=cfg.port, debug=False, threaded=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="funasr-web",
        description="Offline Chinese speech-to-text web service and CLI built on FunASR.",
    )
    sub = parser.add_subparsers(dest="command")

    # ---- serve ----
    p_serve = sub.add_parser("serve", help="Start the Flask web UI and HTTP API server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=7880, help="Bind port (default: 7880)")
    p_serve.add_argument("--device", default="auto", help="Inference device: auto, cuda:0, cpu")
    p_serve.add_argument(
        "--stream-device",
        default="auto",
        help="Streaming model device: auto, cuda:0, cpu",
    )
    p_serve.add_argument("--data-dir", default=None, help="Directory for uploads and outputs")
    p_serve.add_argument(
        "--cache-dir",
        default=None,
        help="Root directory for MODELSCOPE_CACHE / FUNASR_CACHE / HF_HOME",
    )
    p_serve.add_argument(
        "--models-dir",
        default=None,
        help="Directory with pre-downloaded local ModelScope model folders",
    )
    p_serve.add_argument("--ffmpeg", default=None, help="Explicit path to ffmpeg executable")
    p_serve.add_argument(
        "--idle-unload",
        type=int,
        default=600,
        help="Unload cached models after N idle seconds (0 disables, default: 600)",
    )
    p_serve.add_argument(
        "--blas-threads",
        type=int,
        default=4,
        help="Cap OpenBLAS/OMP/MKL threads before importing numpy (default: 4)",
    )
    p_serve.add_argument(
        "--warmup-stream",
        action="store_true",
        help="Pre-load the streaming Paraformer model in the background on startup",
    )

    # ---- transcribe ----
    p_tr = sub.add_parser(
        "transcribe",
        help="Transcribe an audio/video file with VAD chunking and progress output.",
    )
    p_tr.add_argument("--audio", required=True, help="Input audio or video file path")
    p_tr.add_argument("--out", required=True, help="Output file path (.json/.txt/.srt/.ass/.docx)")
    p_tr.add_argument(
        "--format",
        choices=["auto", "json", "txt", "srt", "ass", "docx"],
        default="auto",
        help="Output format (default: infer from --out extension, fallback json)",
    )
    p_tr.add_argument("--device", default="auto", help="Inference device: auto, cuda:0, cpu")
    p_tr.add_argument(
        "--models-dir",
        default=None,
        help="Directory with pre-downloaded local ModelScope model folders",
    )
    p_tr.add_argument("--cache-dir", default=None, help="Model cache root directory")
    p_tr.add_argument("--ffmpeg", default=None, help="Explicit path to ffmpeg executable")
    p_tr.add_argument("--batch", type=int, default=300, help="FunASR batch_size_s (default: 300)")
    p_tr.add_argument("--hotword", nargs="*", default=None, help="Space-separated hotwords")
    p_tr.add_argument(
        "--chunk",
        type=float,
        default=150.0,
        help="Target VAD chunk length in seconds (default: 150.0)",
    )
    p_tr.add_argument(
        "--no-timestamps",
        dest="timestamps",
        action="store_false",
        default=True,
        help="Omit [start → end] prefixes in TXT/DOCX output",
    )
    p_tr.add_argument("--keep-wav", action="store_true", help="Keep temporary 16kHz WAV file")
    p_tr.add_argument("--quiet", action="store_true", help="Suppress PROGRESS lines on stdout")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return run_serve_cli(args)
    if args.command == "transcribe":
        return run_transcribe_cli(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
