"""Pure text, timestamp, segmentation, and subtitle formatting logic."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

# Characters excluded from Paraformer character-level timestamp alignment.
PUNCTUATION = set("，。！？；：、,.!?;:\"'“”‘’《》（）()[]{} \t\r\n")
SENTENCE_END = set("。！？!?；;")

DEFAULT_ASS_STYLE = (
    "Style: Default,Microsoft YaHei,48,&H00FFFFFF,&H00000000,"
    "&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,5,10,10,10,1"
)


def fmt_ts(ms: Any) -> str:
    """Format milliseconds as ``MM:SS.ss`` or ``HH:MM:SS.ss``."""
    try:
        val = float(ms)
    except (TypeError, ValueError):
        return ""
    val = max(0.0, val)
    s = val / 1000.0
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{sec:05.2f}"
    return f"{m:02d}:{sec:05.2f}"


def fmt_srt_ts(ms: Any) -> str:
    """Format milliseconds as SRT timecode ``HH:MM:SS,mmm``."""
    val = max(0.0, float(ms))
    total_ms = int(val)
    h = total_ms // 3600000
    m = (total_ms % 3600000) // 60000
    s = (total_ms % 60000) // 1000
    ms_part = total_ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms_part:03d}"


def fmt_ass_ts(ms: Any) -> str:
    """Format milliseconds as ASS timecode ``H:MM:SS.cc`` (centiseconds)."""
    val = max(0.0, float(ms))
    h = int(val // 3600000)
    m = int((val % 3600000) // 60000)
    s = int((val % 60000) // 1000)
    cs = int(round((val % 1000) / 10))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def split_with_timestamp(
    text: str,
    timestamps: Sequence[Sequence[float | int]] | None,
) -> list[dict[str, Any]]:
    """Split punctuated text into timed sentences using character-level timestamps.

    FunASR ``paraformer-zh`` emits one ``[start_ms, end_ms]`` entry per non-punctuation
    character. Splitting on sentence-ending punctuation and counting non-punctuation
    characters maps each sentence to its corresponding time span.
    """
    ts = list(timestamps or [])
    sents: list[dict[str, Any]] = []
    buf: list[str] = []
    idx = 0

    def flush() -> None:
        nonlocal idx
        sentence = "".join(buf).strip()
        buf.clear()
        if not sentence:
            return
        n = sum(1 for c in sentence if c not in PUNCTUATION)
        if n > 0:
            end_i = idx + n - 1
            st = ts[idx][0] if idx < len(ts) else None
            en = ts[end_i][1] if 0 <= end_i < len(ts) else None
            idx += n
        else:
            st, en = None, None
        sents.append({"start": st, "end": en, "text": sentence})

    for ch in text:
        buf.append(ch)
        if ch in SENTENCE_END:
            flush()
    flush()
    return sents


def parse_result(res: Any) -> tuple[str, list[dict[str, Any]]]:
    """Parse raw FunASR ``AutoModel.generate`` output into ``(full_text, segments)``.

    Each segment is ``{"start": ms | None, "end": ms | None, "text": str}``.
    """
    if not res:
        return "", []
    item = res[0] if isinstance(res, list) else res
    if not isinstance(item, Mapping):
        return "", []

    full_text = (item.get("text") or "").strip()

    # 1) Prefer sentence_info emitted by FunASR when VAD splits long audio.
    sents: list[dict[str, Any]] = []
    for seg in item.get("sentence_info") or []:
        txt = (seg.get("text") or "").strip()
        if not txt:
            continue
        sents.append(
            {
                "start": seg.get("start"),
                "end": seg.get("end"),
                "text": txt,
            }
        )

    # 2) Fall back to character-level timestamps on single-segment audio.
    if not sents and full_text:
        sents = split_with_timestamp(full_text, item.get("timestamp") or [])

    return full_text, sents


def build_text(
    segments: Sequence[Mapping[str, Any]],
    full_text: str,
    with_timestamps: bool = True,
) -> str:
    """Render transcript text with optional ``[start → end]`` line prefixes."""
    lines: list[str] = []
    has_ts = bool(with_timestamps and segments and segments[0].get("start") is not None)
    if has_ts:
        for seg in segments:
            prefix = f"[{fmt_ts(seg.get('start'))} → {fmt_ts(seg.get('end'))}]"
            lines.append(f"{prefix} {seg.get('text', '')}")
    else:
        for seg in segments:
            lines.append(str(seg.get("text", "")))
    return "\n".join(lines) if lines else full_text


def _seg_timing(seg: Mapping[str, Any], cursor_ms: float) -> tuple[float, float]:
    """Resolve ``(start_ms, end_ms)`` for a segment, falling back to 3s sequential spans."""
    s = seg.get("start")
    e = seg.get("end")
    if s is None:
        s = cursor_ms
    if e is None:
        e = float(s) + 3000.0
    start_ms = max(0.0, float(s))
    end_ms = max(start_ms + 1.0, float(e))
    return start_ms, end_ms


def build_srt(segments: Sequence[Mapping[str, Any]]) -> str:
    """Build SubRip (``.srt``) subtitle text from millisecond-timed segments."""
    out: list[str] = []
    cursor = 0.0
    for index, seg in enumerate(segments, 1):
        start_ms, end_ms = _seg_timing(seg, cursor)
        cursor = end_ms
        out.append(str(index))
        out.append(f"{fmt_srt_ts(start_ms)} --> {fmt_srt_ts(end_ms)}")
        out.append(str(seg.get("text", "")).strip())
        out.append("")
    return "\n".join(out)


def build_ass(
    segments: Sequence[Mapping[str, Any]],
    title: str = "Transcript",
) -> str:
    """Build SubStation Alpha (``.ass``) subtitle text from millisecond-timed segments."""
    out = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        DEFAULT_ASS_STYLE,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    cursor = 0.0
    for seg in segments:
        start_ms, end_ms = _seg_timing(seg, cursor)
        cursor = end_ms
        text = str(seg.get("text", "")).strip().replace("\n", "\\N")
        out.append(
            f"Dialogue: 0,{fmt_ass_ts(start_ms)},{fmt_ass_ts(end_ms)},Default,,0,0,0,,{text}"
        )
    return "\n".join(out)
