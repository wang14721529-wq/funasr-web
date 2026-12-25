# funasr-web

[![CI](https://github.com/wang14721529-wq/funasr-web/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/funasr-web/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

![funasr-web demo](docs/demo.gif)

![funasr-web preview](docs/preview.png)

Offline Chinese speech-to-text web service and CLI built on [FunASR](https://github.com/modelscope/FunASR) (`paraformer-zh` + `fsmn-vad` + `ct-punc`), featuring hotwords, sentence timestamps, VAD-chunked long-audio transcription, streaming endpoints, and TXT / Word (`.docx`) / SRT / ASS export.

## Why

Running FunASR from raw scripts works for one-off jobs, but everyday transcription (lectures, meetings, video subtitles, voice commands) needs a lightweight local UI, clean subtitle/Word exports, progress reporting on hour-long recordings, and careful memory management so multi-GB model weights do not crowd out other desktop workloads.

`funasr-web` separates pure formatting/export/HTTP logic from the heavy PyTorch/FunASR backend:

- **Web UI + HTTP API** (`funasr-web serve`): drag-and-drop upload, hotwords, optional timestamps, live task polling, in-browser editing, and one-click download of `.docx`, `.txt`, `.srt`, and `.ass`.
- **VAD-chunked CLI** (`funasr-web transcribe`): runs FSMN-VAD first, merges segments along silence boundaries into target chunks (default 150 s), transcribes chunk by chunk with `PROGRESS <pct> <msg>` stdout updates, and exports JSON / TXT / SRT / ASS / DOCX.
- **Partial & stateful streaming APIs**: `/api/partial` for short-buffer recognition and `/api/stream/feed` backed by `paraformer-zh-streaming` with per-session cache.
- **Memory-friendly runtime**: single-slot offline model cache (prevents loading duplicate CPU + GPU copies), OpenBLAS/OMP thread cap, post-task GC + CUDA cache cleanup + Windows working-set trim, and configurable idle auto-unload (`/api/unload` or `ASR_IDLE_UNLOAD`).

## Features

- Audio/video preprocessing to 16 kHz mono PCM16 WAV via `ffmpeg` (with `torchaudio` fallback).
- Sentence-level timestamps from FunASR `sentence_info`, plus character-level alignment (`split_with_timestamp`) for single-segment audio.
- Custom hotwords (`hotword` form field / `--hotword` CLI flag).
- Export formats: plain text (`.txt`), Word document (`.docx`), SubRip (`.srt`), SubStation Alpha (`.ass`), and CLI JSON (`.json`).
- Health & memory inspection endpoints (`/api/health`, `/api/mem`, `/api/trim`, `/api/unload`).
- Zero external CDN dependencies in the web UI (100% offline).

## Requirements

- Python 3.9+
- `ffmpeg` on `PATH` (or passed via `--ffmpeg` / `FUNASR_FFMPEG`)
- For real ASR inference: PyTorch (CPU or CUDA), `funasr`, `modelscope`, `numpy`, `torchaudio`
- Models are **not** bundled and are downloaded automatically from official ModelScope repositories on first run (or loaded from a local directory via `--models-dir`).

### Official ModelScope Model IDs

| Role | FunASR alias | Official ModelScope ID |
| --- | --- | --- |
| Offline Chinese ASR | `paraformer-zh` | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` |
| Voice Activity Detection | `fsmn-vad` | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |
| Punctuation Restoration | `ct-punc` | `iic/punc_ct-transformer_cn-en-common-vocab471067-large` |
| Online Streaming ASR | `paraformer-zh-streaming` | `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online` |

You can also pre-download them manually via `modelscope download --model <ID> --local_dir <DIR>` and pass `--models-dir <PARENT_DIR>`.

## Install

Install the full ASR runtime (install the CUDA build of PyTorch first if you have an NVIDIA GPU, see https://pytorch.org/get-started/locally/):

```bash
pip install ".[asr]"
```

For lightweight development / unit testing without PyTorch or FunASR:

```bash
pip install -e ".[dev]"
```

## Usage

### 1. Start the Web UI & HTTP API

```bash
# Start on http://127.0.0.1:7880 (auto-selects CUDA if available, else CPU)
funasr-web serve

# Custom port, data directory, model cache directory, and 5-minute idle unload
funasr-web serve --host 127.0.0.1 --port 7880 \
  --data-dir ./asr_data \
  --cache-dir ./asr_cache \
  --idle-unload 300

# Use pre-downloaded local ModelScope folders (fully offline, no network)
funasr-web serve --models-dir /path/to/modelscope/iic
```

Then open `http://127.0.0.1:7880` in your browser.

### 2. HTTP API Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /` | Standalone web UI |
| `POST /api/transcribe` | Upload audio (`file`, optional `device`, `timestamp=1\|0`, `hotword`) → `{"ok": true, "tid": "..."}` |
| `GET /api/progress/<tid>` | Poll task status (`queued`, `prep`, `loading`, `transcribing`, `done`, `error`) |
| `GET /api/result/<tid>` | Fetch transcript text, plain text, millisecond segments, and error traceback |
| `GET /api/download/<tid>/<fmt>` | Download `txt`, `docx`, `srt`, or `ass` |
| `POST /api/partial` | Stateless partial recognition of an uploaded audio chunk (`file`, optional `device`) |
| `POST /api/stream/feed` | Stateful streaming PCM16 (16 kHz mono) feed (`sid`, `file`, `final=0\|1`, optional `device`) |
| `GET /api/health` | Engine status, ffmpeg availability, PyTorch/CUDA info, loaded models, memory snapshot |
| `GET /api/mem` | Process RAM / CUDA memory snapshot |
| `GET /api/trim` | Trigger Windows working-set trim (no-op on Linux/macOS) |
| `POST /api/unload` | Unload cached offline models to free RAM/VRAM |

Example with `curl`:

```bash
curl -F "file=@lecture.mp3" -F "hotword=达摩院 语音识别" -F "timestamp=1" \
  http://127.0.0.1:7880/api/transcribe
```

### 3. CLI Long-Audio Transcription

```bash
# Default JSON output (segments in seconds + PROGRESS lines on stdout)
funasr-web transcribe --audio lecture.mp3 --out lecture.json

# Export directly to SRT, ASS, TXT, or DOCX
funasr-web transcribe --audio talk.m4a --out talk.srt --hotword 专业术语 产品名
funasr-web transcribe --audio meeting.wav --out meeting.docx --chunk 120
funasr-web transcribe --audio clip.mp3 --out clip.txt --no-timestamps --quiet

# Use pre-downloaded local models
funasr-web transcribe --audio lecture.mp3 --out lecture.json \
  --models-dir /path/to/modelscope/iic --device cuda:0
```

## Configuration

| Environment Variable | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `FUNASR_WEB_HOST` | `--host` | `127.0.0.1` | Bind address for `serve` |
| `FUNASR_WEB_PORT` | `--port` | `7880` | Bind port for `serve` |
| `ASR_DEVICE` | `--device` | `auto` | Inference device (`auto`, `cuda:0`, `cpu`) |
| `ASR_STREAM_DEVICE` | `--stream-device` | `auto` | Streaming model device |
| `FUNASR_WEB_DATA_DIR` | `--data-dir` | `~/.funasr-web` | Upload & output directory |
| `FUNASR_CACHE_DIR` | `--cache-dir` | ModelScope default | Root for `MODELSCOPE_CACHE`, `FUNASR_CACHE`, `HF_HOME` |
| `FUNASR_MODELS_DIR` | `--models-dir` | *(none)* | Pre-downloaded local ModelScope model folders |
| `FUNASR_FFMPEG` / `FFMPEG_PATH` | `--ffmpeg` | `PATH` lookup | Explicit `ffmpeg` binary path |
| `ASR_IDLE_UNLOAD` | `--idle-unload` | `600` | Seconds of inactivity before unloading models (`0` disables) |
| `OPENBLAS_NUM_THREADS` | `--blas-threads` | `4` | OpenBLAS/OMP/MKL thread cap |

## Limitations

- Tuned for Mandarin Chinese (`paraformer-zh`); English words inside Chinese speech are supported, but other languages require swapping the model IDs (`FUNASR_MODEL_ASR`).
- Task history in the web service is stored in memory and resets on server restart.
- The single-slot offline cache keeps one loaded device instance at a time to avoid duplicating multi-GB weights; call `/api/unload` before switching devices.
- `/api/stream/feed` expects raw 16 kHz mono signed 16-bit little-endian PCM bytes (`pcm_s16le`), not compressed audio containers.
- Built on Flask's threaded development server; intended for local/LAN workstation use rather than public multi-tenant hosting.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

All core formatting, export, audio helper, CLI, and Flask HTTP API tests run on CPU without downloading models or requiring a GPU. The real `ffmpeg` transcoding test automatically skips if `ffmpeg` is absent.

## Roadmap

Tracked in [GitHub Issues](https://github.com/wang14721529-wq/funasr-web/issues):

- [#1](https://github.com/wang14721529-wq/funasr-web/issues/1) — Persist transcription job queue and progress records in SQLite
- [#2](https://github.com/wang14721529-wq/funasr-web/issues/2) — Opt-in live GPU streaming verification test and optional WebSocket transport
- [#3](https://github.com/wang14721529-wq/funasr-web/issues/3) — Multi-language model presets (Cantonese, Japanese, English)

## License

MIT
