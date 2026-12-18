"""Offline Chinese speech-to-text web service and CLI built on FunASR."""

from __future__ import annotations

__version__ = "1.0.0"

from .config import AppConfig
from .formatting import (
    build_ass,
    build_srt,
    build_text,
    fmt_ass_ts,
    fmt_srt_ts,
    fmt_ts,
    parse_result,
    split_with_timestamp,
)

__all__ = [
    "AppConfig",
    "__version__",
    "build_ass",
    "build_srt",
    "build_text",
    "fmt_ass_ts",
    "fmt_srt_ts",
    "fmt_ts",
    "parse_result",
    "split_with_timestamp",
]
