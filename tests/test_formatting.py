"""Unit tests for timestamp formatting, segmentation, and SRT/ASS generation."""

from __future__ import annotations

from funasr_web.formatting import (
    build_ass,
    build_srt,
    build_text,
    fmt_ass_ts,
    fmt_srt_ts,
    fmt_ts,
    parse_result,
    split_with_timestamp,
)


def test_fmt_ts_variants() -> None:
    assert fmt_ts(0) == "00:00.00"
    assert fmt_ts(12500) == "00:12.50"
    assert fmt_ts(3661250) == "01:01:01.25"
    assert fmt_ts(-500) == "00:00.00"
    assert fmt_ts(None) == ""
    assert fmt_ts("not-a-number") == ""


def test_fmt_srt_and_ass_ts() -> None:
    assert fmt_srt_ts(0) == "00:00:00,000"
    assert fmt_srt_ts(3723456) == "01:02:03,456"
    assert fmt_srt_ts(-10) == "00:00:00,000"

    assert fmt_ass_ts(0) == "0:00:00.00"
    assert fmt_ass_ts(3723456) == "1:02:03.46"
    # 999 ms rounds to 100 centiseconds -> clamped to .99
    assert fmt_ass_ts(999) == "0:00:00.99"


def test_split_with_timestamp_aligns_non_punctuation_chars() -> None:
    # 6 non-punctuation chars: 你好世界再见
    text = "你好，世界。再见！"
    ts = [
        [0, 100],
        [100, 200],
        [300, 400],
        [400, 500],
        [800, 900],
        [900, 1100],
    ]
    sents = split_with_timestamp(text, ts)
    assert sents == [
        {"start": 0, "end": 500, "text": "你好，世界。"},
        {"start": 800, "end": 1100, "text": "再见！"},
    ]


def test_split_with_timestamp_handles_punctuation_only_and_missing_ts() -> None:
    sents = split_with_timestamp("。你好", [[100, 200], [200, 350]])
    assert sents[0] == {"start": None, "end": None, "text": "。"}
    assert sents[1] == {"start": 100, "end": 350, "text": "你好"}

    sents_no_ts = split_with_timestamp("第一句。第二句。", [])
    assert len(sents_no_ts) == 2
    assert sents_no_ts[0]["start"] is None
    assert sents_no_ts[1]["end"] is None


def test_parse_result_prefers_sentence_info() -> None:
    raw = [
        {
            "text": "大家好。欢迎使用。",
            "sentence_info": [
                {"start": 100, "end": 900, "text": "大家好。"},
                {"start": 1000, "end": 2200, "text": "欢迎使用。"},
            ],
            "timestamp": [[0, 50]],
        }
    ]
    full, sents = parse_result(raw)
    assert full == "大家好。欢迎使用。"
    assert len(sents) == 2
    assert sents[0]["start"] == 100
    assert sents[1]["end"] == 2200


def test_parse_result_fallback_and_empty() -> None:
    assert parse_result([]) == ("", [])
    assert parse_result(None) == ("", [])

    full, sents = parse_result(
        {
            "text": "测试。",
            "timestamp": [[10, 120], [120, 260]],
        }
    )
    assert full == "测试。"
    assert sents == [{"start": 10, "end": 260, "text": "测试。"}]


def test_build_text_with_and_without_timestamps() -> None:
    segs = [
        {"start": 0, "end": 1500, "text": "第一句。"},
        {"start": 1600, "end": 3200, "text": "第二句。"},
    ]
    with_ts = build_text(segs, "第一句。第二句。", with_timestamps=True)
    assert with_ts == "[00:00.00 → 00:01.50] 第一句。\n[00:01.60 → 00:03.20] 第二句。"

    plain = build_text(segs, "第一句。第二句。", with_timestamps=False)
    assert plain == "第一句。\n第二句。"

    assert build_text([], "兜底全文", with_timestamps=True) == "兜底全文"


def test_build_srt_and_missing_timing_fallback() -> None:
    segs = [
        {"start": 500, "end": 2500, "text": "第一行"},
        {"start": None, "end": None, "text": "第二行"},
    ]
    srt = build_srt(segs)
    lines = srt.splitlines()
    assert lines[0] == "1"
    assert lines[1] == "00:00:00,500 --> 00:00:02,500"
    assert lines[2] == "第一行"
    assert lines[4] == "2"
    assert lines[5] == "00:00:02,500 --> 00:00:05,500"
    assert lines[6] == "第二行"


def test_build_ass_escapes_newlines() -> None:
    segs = [{"start": 1000, "end": 4250, "text": "上行\n下行"}]
    ass = build_ass(segs, title="Demo")
    assert "Title: Demo" in ass
    assert "[V4+ Styles]" in ass
    assert "Dialogue: 0,0:00:01.00,0:00:04.25,Default,,0,0,0,,上行\\N下行" in ass
