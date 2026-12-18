"""HTTP API and Flask integration tests with a mock transcriber (no GPU/models required)."""

from __future__ import annotations

import io
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Callable

from docx import Document

from funasr_web.config import AppConfig
from funasr_web.server import create_app


class MockTranscriber:
    """In-memory mock implementing the Transcriber protocol for deterministic tests."""

    def __init__(self, *, fail: bool = False, empty: bool = False) -> None:
        self.fail = fail
        self.empty = empty
        self.loaded = False
        self.calls: list[dict[str, Any]] = []
        self.stream_sessions: dict[str, list[int]] = {}

    def transcribe_file(
        self,
        wav_path: str | Path,
        *,
        device: str | None = None,
        hotword: str = "",
        batch_size_s: int = 300,
    ) -> tuple[str, list[dict[str, Any]]]:
        self.loaded = True
        self.calls.append({"wav_path": str(wav_path), "device": device, "hotword": hotword})
        if self.fail:
            raise RuntimeError("simulated inference error")
        if self.empty:
            return "", []
        text = "你好，欢迎使用离线语音转写。测试完成。"
        if hotword:
            text = f"{hotword}：{text}"
        segs = [
            {"start": 0, "end": 1800, "text": f"{hotword + '：' if hotword else ''}你好，欢迎使用离线语音转写。"},
            {"start": 2000, "end": 3200, "text": "测试完成。"},
        ]
        return text, segs

    def transcribe_partial(
        self,
        audio_path: str | Path,
        *,
        device: str | None = None,
    ) -> str:
        self.loaded = True
        return "部分识别结果"

    def stream_feed(
        self,
        sid: str,
        samples: Any,
        *,
        is_final: bool = False,
        device: str | None = None,
    ) -> tuple[str, str]:
        chunks = self.stream_sessions.setdefault(sid, [])
        chunks.append(len(samples))
        label = f"chunk-{len(chunks)}" + ("-final" if is_final else "")
        if is_final:
            self.stream_sessions.pop(sid, None)
        return label, device or "cpu"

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
        return {
            "text": "mock",
            "segments": [{"start": 0.0, "end": 1000.0, "text": "mock"}],
            "duration": 1.0,
            "device": device or "cpu",
            "seconds": 0.1,
            "error": "",
        }

    def loaded_models(self) -> list[str]:
        return ["cpu"] if self.loaded else []

    def unload(self) -> bool:
        if not self.loaded:
            return False
        self.loaded = False
        return True


def _copy_converter(src: str | Path, dst: str | Path) -> Path:
    shutil.copyfile(src, dst)
    return Path(dst)


def test_index_and_health_and_memory_routes(tmp_path: Path) -> None:
    mock = MockTranscriber()
    app = create_app(
        AppConfig(data_dir=tmp_path, device="cpu"),
        transcriber=mock,
        audio_converter=_copy_converter,
        sync_tasks=True,
    )
    client = app.test_client()

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "FunASR Web" in r_idx.get_data(as_text=True)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.get_json()
    assert data["ok"] is True
    assert data["models_loaded"] == []
    assert data["default_device"] == "cpu"

    r_mem = client.get("/api/mem")
    assert r_mem.status_code == 200
    assert r_mem.get_json()["ok"] is True

    r_trim = client.get("/api/trim")
    assert r_trim.status_code == 200
    assert r_trim.get_json()["ok"] is True

    # Unload when nothing is loaded -> False
    assert client.post("/api/unload").get_json() == {"ok": True, "unloaded": False}


def test_transcribe_full_lifecycle_and_all_downloads(tmp_path: Path) -> None:
    mock = MockTranscriber()
    app = create_app(
        AppConfig(data_dir=tmp_path, device="cpu"),
        transcriber=mock,
        audio_converter=_copy_converter,
        sync_tasks=True,
    )
    client = app.test_client()

    # Validation errors
    assert client.post("/api/transcribe").status_code == 400
    assert (
        client.post("/api/transcribe", data={"file": (io.BytesIO(b"123"), "")}).status_code == 400
    )

    # Submit real upload
    resp = client.post(
        "/api/transcribe",
        data={
            "file": (io.BytesIO(b"FAKEWAV"), "lecture_01.wav"),
            "device": "cpu",
            "timestamp": "1",
            "hotword": "达摩院",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    tid = resp.get_json()["tid"]
    assert mock.calls[0]["hotword"] == "达摩院"

    # Progress & result
    prog = client.get(f"/api/progress/{tid}").get_json()
    assert prog["ok"] is True
    assert prog["status"] == "done"
    assert prog["has_files"] is True

    res = client.get(f"/api/result/{tid}").get_json()
    assert res["ok"] is True
    assert "达摩院" in res["plain"]
    assert len(res["segments"]) == 2
    assert "[00:00.00 → 00:01.80]" in res["text"]

    # Downloads: TXT, DOCX, SRT, ASS
    r_txt = client.get(f"/api/download/{tid}/txt")
    assert r_txt.status_code == 200
    assert "达摩院" in r_txt.get_data(as_text=True)

    r_docx = client.get(f"/api/download/{tid}/docx")
    assert r_docx.status_code == 200
    doc = Document(io.BytesIO(r_docx.get_data()))
    assert doc.paragraphs[0].text == "lecture_01"
    assert any("测试完成。" in p.text for p in doc.paragraphs)

    r_srt = client.get(f"/api/download/{tid}/srt")
    assert r_srt.status_code == 200
    srt_text = r_srt.get_data(as_text=True)
    assert "00:00:00,000 --> 00:00:01,800" in srt_text
    assert "测试完成。" in srt_text

    r_ass = client.get(f"/api/download/{tid}/ass")
    assert r_ass.status_code == 200
    ass_text = r_ass.get_data(as_text=True)
    assert "Title: lecture_01" in ass_text
    assert "Dialogue: 0,0:00:02.00,0:00:03.20,Default,,0,0,0,,测试完成。" in ass_text

    # Unsupported format & unknown task
    assert client.get(f"/api/download/{tid}/pdf").status_code == 400
    assert client.get("/api/progress/nonexistent").status_code == 404
    assert client.get("/api/result/nonexistent").status_code == 404
    assert client.get("/api/download/nonexistent/txt").status_code == 404

    # Model is now loaded; unload returns True
    assert client.get("/api/health").get_json()["models_loaded"] == ["cpu"]
    assert client.post("/api/unload").get_json() == {"ok": True, "unloaded": True}
    assert client.get("/api/health").get_json()["models_loaded"] == []


def test_transcribe_error_and_empty_speech_and_async_mode(tmp_path: Path) -> None:
    # Error task preserves traceback
    err_app = create_app(
        AppConfig(data_dir=tmp_path / "err", device="cpu"),
        transcriber=MockTranscriber(fail=True),
        audio_converter=_copy_converter,
        sync_tasks=True,
    )
    c_err = err_app.test_client()
    tid = c_err.post(
        "/api/transcribe",
        data={"file": (io.BytesIO(b"x"), "bad.wav")},
        content_type="multipart/form-data",
    ).get_json()["tid"]
    res = c_err.get(f"/api/result/{tid}").get_json()
    assert res["status"] == "error"
    assert "simulated inference error" in res["message"]
    assert "RuntimeError" in res["trace"]

    # Empty speech task -> SRT returns 400
    empty_app = create_app(
        AppConfig(data_dir=tmp_path / "empty", device="cpu"),
        transcriber=MockTranscriber(empty=True),
        audio_converter=_copy_converter,
        sync_tasks=True,
    )
    c_empty = empty_app.test_client()
    tid2 = c_empty.post(
        "/api/transcribe",
        data={"file": (io.BytesIO(b"x"), "silence.wav")},
        content_type="multipart/form-data",
    ).get_json()["tid"]
    assert c_empty.get(f"/api/download/{tid2}/srt").status_code == 400

    # Background thread mode (sync_tasks=False) finishes cleanly
    async_app = create_app(
        AppConfig(data_dir=tmp_path / "async", device="cpu"),
        transcriber=MockTranscriber(),
        audio_converter=_copy_converter,
        sync_tasks=False,
    )
    c_async = async_app.test_client()
    tid3 = c_async.post(
        "/api/transcribe",
        data={"file": (io.BytesIO(b"x"), "async.wav")},
        content_type="multipart/form-data",
    ).get_json()["tid"]
    deadline = time.time() + 5.0
    status = "queued"
    while time.time() < deadline:
        status = c_async.get(f"/api/progress/{tid3}").get_json()["status"]
        if status == "done":
            break
        time.sleep(0.02)
    assert status == "done"


def test_partial_and_stream_feed_routes(tmp_path: Path) -> None:
    mock = MockTranscriber()
    app = create_app(
        AppConfig(data_dir=tmp_path, device="cpu"),
        transcriber=mock,
        audio_converter=_copy_converter,
    )
    client = app.test_client()

    # /api/partial
    assert client.post("/api/partial").status_code == 400
    r_part = client.post(
        "/api/partial",
        data={"file": (io.BytesIO(b"RIFF"), "chunk.wav"), "device": "cpu"},
        content_type="multipart/form-data",
    )
    assert r_part.status_code == 200
    assert r_part.get_json() == {"ok": True, "text": "部分识别结果"}
    # Temp partial file must be cleaned up
    assert list((tmp_path / "uploads").glob("partial_*.wav")) == []

    # /api/stream/feed
    assert client.post("/api/stream/feed").status_code == 400
    assert (
        client.post(
            "/api/stream/feed",
            data={"sid": "s1", "file": (io.BytesIO(b"\x01\x02\x03"), "pcm")},
            content_type="multipart/form-data",
        ).status_code
        == 400
    )

    pcm = struct.pack("<4h", 0, 1000, -1000, 500)
    r1 = client.post(
        "/api/stream/feed",
        data={"sid": "s1", "final": "0", "device": "cpu", "file": (io.BytesIO(pcm), "pcm")},
        content_type="multipart/form-data",
    )
    assert r1.status_code == 200
    assert r1.get_json() == {"ok": True, "text": "chunk-1", "final": False, "device": "cpu"}
    assert "s1" in mock.stream_sessions

    r2 = client.post(
        "/api/stream/feed",
        data={"sid": "s1", "final": "1", "device": "cpu", "file": (io.BytesIO(pcm), "pcm")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 200
    assert r2.get_json() == {"ok": True, "text": "chunk-2-final", "final": True, "device": "cpu"}
    assert "s1" not in mock.stream_sessions
