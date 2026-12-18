"""Exporters for TXT, SRT, ASS, and Word (.docx) transcripts."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .formatting import build_ass, build_srt, fmt_ts

_INVALID_FILENAME_CHARS = set(r'\/:*?"<>|')


def safe_filename(filename: str, default: str = "transcript") -> str:
    """Strip extension and unsafe path characters from an uploaded filename."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    cleaned = "".join(c for c in stem if c not in _INVALID_FILENAME_CHARS and ord(c) >= 32)
    cleaned = cleaned.strip().strip(".")
    if not cleaned or cleaned in (".", ".."):
        return default
    return cleaned


def write_txt(path: str | Path, content: str) -> Path:
    """Write UTF-8 plain text to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def write_srt(path: str | Path, segments: Sequence[Mapping[str, Any]]) -> Path:
    """Write an ``.srt`` subtitle file to ``path``."""
    return write_txt(path, build_srt(segments))


def write_ass(
    path: str | Path,
    segments: Sequence[Mapping[str, Any]],
    title: str = "Transcript",
) -> Path:
    """Write an ``.ass`` subtitle file to ``path``."""
    return write_txt(path, build_ass(segments, title=title))


def write_docx(
    path: str | Path,
    title: str,
    segments: Sequence[Mapping[str, Any]],
    full_text: str,
    with_timestamps: bool = True,
) -> Path:
    """Write a Word (``.docx``) document containing the transcript."""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.add_heading(title, level=1)

    meta = doc.add_paragraph()
    run = meta.add_run(
        f"转写时间：{time.strftime('%Y-%m-%d %H:%M:%S')}    "
        "引擎：FunASR Paraformer（中文）"
    )
    run.font.size = Pt(9)
    doc.add_paragraph("─" * 40)

    has_ts = bool(with_timestamps and segments and segments[0].get("start") is not None)
    if has_ts:
        for seg in segments:
            para = doc.add_paragraph()
            ts_run = para.add_run(
                f"[{fmt_ts(seg.get('start'))} → {fmt_ts(seg.get('end'))}] "
            )
            ts_run.bold = True
            ts_run.font.size = Pt(9)
            para.add_run(str(seg.get("text", "")))
    else:
        for seg in segments:
            doc.add_paragraph(str(seg.get("text", "")))
        if not segments and full_text:
            doc.add_paragraph(full_text)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(target))
    return target
