# funasr-web

[![CI](https://github.com/wang14721529-wq/funasr-web/actions/workflows/ci.yml/badge.svg)](https://github.com/wang14721529-wq/funasr-web/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

![funasr-web demo](docs/demo.gif)

![funasr-web preview](docs/preview.png)

基于 [FunASR](https://github.com/modelscope/FunASR)（`paraformer-zh` + `fsmn-vad` + `ct-punc`）的离线中文语音转文字 Web 服务与命令行工具，支持热词、句级时间戳、长音频 VAD 分块进度上报、流式识别以及 TXT / Word（`.docx`）/ SRT / ASS 导出。

## 为什么做这个项目

直接写脚本调用 FunASR 适合一次性跑单文件，但在日常整理课程录音、会议纪要、视频字幕或接入语音指令时，往往需要开箱即用的本地网页、字幕与 Word 导出、小时级长音频的真实进度条，以及可控的内存占用（防止数 GB 权重常驻挤爆本机内存）。

`funasr-web` 将纯文本/字幕/导出/HTTP 路由层与重型模型层解耦：

- **Web 界面 + HTTP API**（`funasr-web serve`）：拖拽上传、热词、时间戳开关、任务进度轮询、在线编辑，以及一键导出 `.docx` / `.txt` / `.srt` / `.ass`。
- **长音频 VAD 分块 CLI**（`funasr-web transcribe`）：先用 FSMN-VAD 检测语音端点，再沿静音边界拼接为目标时长块（默认 150 秒）逐块识别，持续向 stdout 输出 `PROGRESS <百分比> <说明>`，支持导出 JSON / TXT / SRT / ASS / DOCX。
- **部分识别与真流式接口**：`/api/partial` 支持短音频实时部分识别；`/api/stream/feed` 基于 `paraformer-zh-streaming` 与会话级 `cache` 实现增量流式识别。
- **低内存占用策略**：离线模型单槽缓存（避免 CPU/GPU 重复加载两份）、OpenBLAS/OMP 线程上限控制、任务结束后 GC + CUDA 缓存清理 + Windows 工作集回收，以及可配置的空闲自动卸载（`ASR_IDLE_UNLOAD` / `/api/unload`）。

## 功能特性

- 通过 `ffmpeg` 自动将任意常见音视频转为 16 kHz 单声道 PCM16 WAV（缺少 `ffmpeg` 时可回退 `torchaudio`）。
- 优先使用 FunASR `sentence_info` 句级时间戳，单段音频自动按字级 `timestamp` 与标点精确对齐断句。
- 支持空格分隔的热词增强（Web 表单 `hotword` / CLI `--hotword`）。
- 导出格式：纯文本（`.txt`）、Word 文档（`.docx`）、SRT 字幕（`.srt`）、ASS 字幕（`.ass`）及 CLI JSON（`.json`）。
- 提供健康检查与内存管理接口（`/api/health`、`/api/mem`、`/api/trim`、`/api/unload`）。
- Web 页面零外部 CDN 依赖，可完全离线运行。

## 环境要求

- Python 3.9+
- `PATH` 中可用的 `ffmpeg`（或通过 `--ffmpeg` / `FUNASR_FFMPEG` 指定）
- 实际运行语音识别需要 PyTorch（CPU 或 CUDA）、`funasr`、`modelscope`、`numpy`、`torchaudio`
- 本仓库**不包含模型权重**，首次运行时自动从 ModelScope 官方仓库拉取，也可提前下载后通过 `--models-dir` 完全离线加载。

### 官方 ModelScope 模型 ID

| 用途 | FunASR 简称 | 官方 ModelScope ID |
| --- | --- | --- |
| 离线中文识别 | `paraformer-zh` | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` |
| 语音端点检测（VAD） | `fsmn-vad` | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |
| 标点恢复 | `ct-punc` | `iic/punc_ct-transformer_cn-en-common-vocab471067-large` |
| 在线流式识别 | `paraformer-zh-streaming` | `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online` |

如需离线预下载，可执行 `modelscope download --model <模型ID> --local_dir <本地目录>`，启动时传入 `--models-dir <父目录>`。

## 安装

安装完整 ASR 运行依赖（若有 NVIDIA 显卡，建议先按 https://pytorch.org/get-started/locally/ 安装对应 CUDA 版 PyTorch）：

```bash
pip install ".[asr]"
```

仅安装轻量核心与测试依赖（无需 PyTorch / FunASR）：

```bash
pip install -e ".[dev]"
```

## 使用方法

### 1. 启动 Web 服务

```bash
# 默认监听 http://127.0.0.1:7880（有 CUDA 时自动优先 GPU）
funasr-web serve

# 自定义端口、数据目录、模型缓存目录与空闲自动卸载时间（秒）
funasr-web serve --host 127.0.0.1 --port 7880 \
  --data-dir ./asr_data \
  --cache-dir ./asr_cache \
  --idle-unload 300

# 使用本地已下载的 ModelScope 模型目录（完全离线）
funasr-web serve --models-dir /path/to/modelscope/iic
```

启动后在浏览器访问 `http://127.0.0.1:7880`。

### 2. HTTP API 列表

| 方法与路径 | 说明 |
| --- | --- |
| `GET /` | 离线 Web 界面 |
| `POST /api/transcribe` | 上传音频（`file`，可选 `device`、`timestamp=1\|0`、`hotword`）→ `{"ok": true, "tid": "..."}` |
| `GET /api/progress/<tid>` | 查询任务状态（`queued` / `prep` / `loading` / `transcribing` / `done` / `error`） |
| `GET /api/result/<tid>` | 获取转写文本、纯文本、毫秒级分段与错误堆栈 |
| `GET /api/download/<tid>/<fmt>` | 下载 `txt` / `docx` / `srt` / `ass` |
| `POST /api/partial` | 无状态短音频部分识别（`file`，可选 `device`） |
| `POST /api/stream/feed` | 带会话缓存的真流式识别（`sid`、`file` 原始 16 kHz 单声道 PCM16、`final=0\|1`） |
| `GET /api/health` | 服务健康状态、ffmpeg/PyTorch/CUDA 信息、已加载模型与内存快照 |
| `GET /api/mem` | 查看进程内存与显存占用 |
| `GET /api/trim` | 手动触发 Windows 工作集回收（Linux/macOS 下为空操作） |
| `POST /api/unload` | 卸载缓存模型，释放系统内存与显存 |

### 3. 命令行长音频转写

```bash
# 默认输出 JSON（含秒级分段，stdout 输出 PROGRESS 进度行）
funasr-web transcribe --audio lecture.mp3 --out lecture.json

# 直接导出 SRT / ASS / TXT / DOCX
funasr-web transcribe --audio talk.m4a --out talk.srt --hotword 专业术语 产品名
funasr-web transcribe --audio meeting.wav --out meeting.docx --chunk 120
funasr-web transcribe --audio clip.mp3 --out clip.txt --no-timestamps --quiet

# 指定本地模型目录与 GPU
funasr-web transcribe --audio lecture.mp3 --out lecture.json \
  --models-dir /path/to/modelscope/iic --device cuda:0
```

## 配置项

| 环境变量 | CLI 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `FUNASR_WEB_HOST` | `--host` | `127.0.0.1` | Web 监听地址 |
| `FUNASR_WEB_PORT` | `--port` | `7880` | Web 监听端口 |
| `ASR_DEVICE` | `--device` | `auto` | 推理设备（`auto` / `cuda:0` / `cpu`） |
| `ASR_STREAM_DEVICE` | `--stream-device` | `auto` | 流式模型设备 |
| `FUNASR_WEB_DATA_DIR` | `--data-dir` | `~/.funasr-web` | 上传与产物目录 |
| `FUNASR_CACHE_DIR` | `--cache-dir` | ModelScope 默认 | 统一指定模型缓存根目录 |
| `FUNASR_MODELS_DIR` | `--models-dir` | *(无)* | 本地预下载模型目录 |
| `FUNASR_FFMPEG` / `FFMPEG_PATH` | `--ffmpeg` | `PATH` 查找 | 指定 `ffmpeg` 可执行文件路径 |
| `ASR_IDLE_UNLOAD` | `--idle-unload` | `600` | 空闲自动卸载秒数（`0` 表示关闭） |
| `OPENBLAS_NUM_THREADS` | `--blas-threads` | `4` | OpenBLAS / OMP / MKL 线程数上限 |

## 已知限制

- 默认模型面向中文普通话场景（支持中英混说）；其它语种需通过 `FUNASR_MODEL_ASR` 替换对应 FunASR 模型。
- Web 服务任务记录保存在内存中，重启后清空。
- 离线模型采用单槽缓存以控制内存占用，切换设备前需先调用 `/api/unload`。
- `/api/stream/feed` 仅接收原始 16 kHz 单声道 16-bit 小端 PCM 字节流（`pcm_s16le`），不接受压缩封装格式。
- 使用 Flask 内置多线程服务器，面向本地/内网单机工作站场景，不建议直接暴露公网。

## 开发与测试

```bash
pip install -e ".[dev]"
pytest -q
```

所有文本格式化、字幕与 Word 导出、音频工具、CLI 及 Flask HTTP API 单元测试均在纯 CPU 环境下运行，无需 GPU 或模型权重；若系统缺少 `ffmpeg`，对应转码测试会自动跳过。

## 路线图（Roadmap）

对应追踪于 [GitHub Issues](https://github.com/wang14721529-wq/funasr-web/issues)：

- [#1](https://github.com/wang14721529-wq/funasr-web/issues/1) — 使用轻量级 SQLite 持久化转录任务队列与进度状态
- [#2](https://github.com/wang14721529-wq/funasr-web/issues/2) — 补充真机 GPU 流式转写验证用例与可选 WebSocket 通道
- [#3](https://github.com/wang14721529-wq/funasr-web/issues/3) — 扩展粤语、日语、英语等多语种模型预设配置

## 许可证

MIT
