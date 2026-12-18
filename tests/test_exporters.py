"""Unit tests for TXT, SRT, ASS, and Word (.docx) exporters."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from funasr_web.exporters import safe_filename, write_ass, write_docx, write_srt, write_txt


def test_safe_filename_sanitizes_paths_and_illegal_chars() -> None:
    assert safe_filename("lesson 01.mp3") == "lesson 01"
    assert safe_filename("课堂录音:第1节?.m4a") == "课堂录音第1节"
    assert safe_filename("../../escape.wav") == "escape"
    assert safe_filename("..") == "transcript"
    assert safe_filename("...") == "transcript"
    assert safe_filename("") == "transcript"


def test_write_txt_srt_ass(tmp_path: Path) -> None:
    segs = [{"start": 0, "end": 1200, "text": "你好世界。"}]
    txt_p = write_txt(tmp_path / "out.txt", "你好世界。")
    srt_p = write_srt(tmp_path / "out.srt", segs)
    ass_p = write_ass(tmp_path / "out.ass", segs, title="测试字幕")

    assert txt_p.read_text(encoding="utf-8") == "你好世界。"
    assert "00:00:00,000 --> 00:00:01,200" in srt_p.read_text(encoding="utf-8")
    assert "Title: 测试字幕" in ass_p.read_text(encoding="utf-8")


def test_write_docx_with_and_without_timestamps(tmp_path: Path) -> None:
    segs = [
        {"start": 0, "end": 1500, "text": "第一句。"},
        {"start": 2000, "end": 3500, "text": "第二句。"},
    ]

    with_ts_path = write_docx(
        tmp_path / "with_ts.docx", "会议记录", segs, "第一句。第二句。", with_timestamps=True
    )
    doc = Document(str(with_ts_path))
    texts = [p.text for p in doc.paragraphs]
    assert texts[0] == "会议记录"
    assert any("[00:00.00 → 00:01.50] 第一句。" in t for t in texts)
    assert any("[00:02.00 → 00:03.50] 第二句。" in t for t in texts)

    plain_path = write_docx(
        tmp_path / "plain.docx", "纯文本", segs, "第一句。第二句。", with_timestamps=False
    )
    doc2 = Document(str(plain_path))
    texts2 = [p.text for p in doc2.paragraphs]
    assert "第一句。" in texts2
    assert "第二句。" in texts2
    assert not any("→" in t for t in texts2)
