"""CLI argument parsing and chunked transcription output tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
from docx import Document

from funasr_web.cli import build_parser, run_transcribe_cli


class MockChunkedTranscriber:
    def __init__(self, *, missing_models: bool = False) -> None:
        self.missing_models = missing_models
        self.last_kwargs: dict[str, Any] = {}

    def transcribe_file(self, wav_path: str | Path, **kwargs: Any) -> tuple[str, list[dict[str, Any]]]:
        return "", []

    def transcribe_partial(self, audio_path: str | Path, **kwargs: Any) -> str:
        return ""

    def stream_feed(self, sid: str, samples: Any, **kwargs: Any) -> tuple[str, str]:
        return "", "cpu"

    def loaded_models(self) -> list[str]:
        return []

    def unload(self) -> bool:
        return False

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
        if self.missing_models:
            raise FileNotFoundError("Missing model directories")
        self.last_kwargs = {
            "device": device,
            "hotword": hotword,
            "batch_size_s": batch_size_s,
            "chunk_seconds": chunk_seconds,
        }
        if progress_cb:
            progress_cb(50, "Transcribing chunk 1/1")
        return {
            "text": "第一句。第二句。",
            "segments": [
                {"start": 500.0, "end": 2250.0, "text": "第一句。"},
                {"start": 2500.0, "end": 4000.0, "text": "第二句。"},
            ],
            "duration": 4.2,
            "device": device or "cpu",
            "seconds": 0.3,
            "error": "",
        }


def _copy_converter(src: str | Path, dst: str | Path) -> Path:
    shutil.copyfile(src, dst)
    return Path(dst)


def test_parser_serve_and_transcribe_defaults() -> None:
    parser = build_parser()
    serve_args = parser.parse_args(["serve", "--port", "9000", "--idle-unload", "0"])
    assert serve_args.command == "serve"
    assert serve_args.port == 9000
    assert serve_args.idle_unload == 0

    tr_args = parser.parse_args(
        ["transcribe", "--audio", "a.mp3", "--out", "r.json", "--hotword", "词1", "词2"]
    )
    assert tr_args.command == "transcribe"
    assert tr_args.hotword == ["词1", "词2"]
    assert tr_args.chunk == 150.0


def test_cli_transcribe_json_and_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    out_json = tmp_path / "result.json"

    parser = build_parser()
    args = parser.parse_args(
        [
            "transcribe",
            "--audio",
            str(audio),
            "--out",
            str(out_json),
            "--device",
            "cpu",
            "--hotword",
            "专有名词",
            "术语",
        ]
    )
    mock = MockChunkedTranscriber()
    code = run_transcribe_cli(args, transcriber=mock, audio_converter=_copy_converter)
    assert code == 0
    assert mock.last_kwargs["hotword"] == "专有名词 术语"

    stdout = capsys.readouterr().out
    assert "PROGRESS 3 " in stdout
    assert "PROGRESS 50 " in stdout
    assert "PROGRESS 100 " in stdout

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["text"] == "第一句。第二句。"
    # JSON output exposes seconds for compatibility with downstream callers.
    assert payload["segments"][0] == {"start": 0.5, "end": 2.25, "text": "第一句。"}
    assert payload["segments"][1] == {"start": 2.5, "end": 4.0, "text": "第二句。"}
    assert payload["duration"] == 4.2


def test_cli_transcribe_txt_srt_ass_docx_and_missing_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"RIFF")
    parser = build_parser()
    mock = MockChunkedTranscriber()

    # SRT
    srt_out = tmp_path / "talk.srt"
    args = parser.parse_args(["transcribe", "--audio", str(audio), "--out", str(srt_out), "--quiet"])
    assert run_transcribe_cli(args, transcriber=mock, audio_converter=_copy_converter) == 0
    assert "PROGRESS " not in capsys.readouterr().out
    assert "00:00:00,500 --> 00:00:02,250" in srt_out.read_text(encoding="utf-8")

    # ASS
    ass_out = tmp_path / "talk.ass"
    args = parser.parse_args(["transcribe", "--audio", str(audio), "--out", str(ass_out), "--quiet"])
    assert run_transcribe_cli(args, transcriber=mock, audio_converter=_copy_converter) == 0
    assert "Dialogue: 0,0:00:00.50,0:00:02.25" in ass_out.read_text(encoding="utf-8")

    # TXT without timestamps
    txt_out = tmp_path / "talk.txt"
    args = parser.parse_args(
        ["transcribe", "--audio", str(audio), "--out", str(txt_out), "--no-timestamps", "--quiet"]
    )
    assert run_transcribe_cli(args, transcriber=mock, audio_converter=_copy_converter) == 0
    assert txt_out.read_text(encoding="utf-8") == "第一句。\n第二句。"

    # DOCX
    docx_out = tmp_path / "talk.docx"
    args = parser.parse_args(["transcribe", "--audio", str(audio), "--out", str(docx_out), "--quiet"])
    assert run_transcribe_cli(args, transcriber=mock, audio_converter=_copy_converter) == 0
    doc = Document(str(docx_out))
    assert any("[00:00.50 → 00:02.25] 第一句。" in p.text for p in doc.paragraphs)

    # Missing models directory returns exit code 2
    args = parser.parse_args(["transcribe", "--audio", str(audio), "--out", str(tmp_path / "x.json")])
    code = run_transcribe_cli(
        args, transcriber=MockChunkedTranscriber(missing_models=True), audio_converter=_copy_converter
    )
    assert code == 2
