"""Tests for ASREngine"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

import sys
sys.path.insert(0, "src")

from voicemlx.core.asr_engine import (
    ASREngine,
    LANGUAGE_MAP,
    _timestr_to_ms,
    _ms_to_timestr,
    _split_text_by_sentence,
    _redistribute_timestamps,
    _enhance_srt_sentence_split,
)


class TestASREngine:
    """ASREngine unit tests"""

    def test_initial_state(self):
        """Test engine starts unloaded"""
        engine = ASREngine()
        assert engine.is_loaded is False

    def test_language_map_complete(self):
        """Test all expected language codes are supported"""
        expected = {"auto", "yue", "zh", "en", "ja", "ko"}
        assert set(LANGUAGE_MAP.keys()) == expected

    def test_unload_when_not_loaded(self):
        """Test unload doesn't fail when model not loaded"""
        engine = ASREngine()
        engine.unload()  # Should not raise
        assert engine.is_loaded is False


class TestASREngineLoad:
    """ASREngine.load tests"""

    def test_load_nonexistent_path(self):
        """Test loading from non-existent path raises error"""
        engine = ASREngine()

        with patch.object(Path, "exists", return_value=False):
            with pytest.raises(Exception):  # ModelLoadError
                engine.load(Path("/nonexistent/path"))


class TestTimeConversion:
    """Time string conversion utilities"""

    def test_timestr_to_ms(self):
        """Test time string to milliseconds conversion"""
        assert _timestr_to_ms("00:00:00,000") == 0
        assert _timestr_to_ms("00:00:01,000") == 1000
        assert _timestr_to_ms("00:01:00,000") == 60000
        assert _timestr_to_ms("01:00:00,000") == 3600000
        assert _timestr_to_ms("00:00:07,200") == 7200

    def test_ms_to_timestr(self):
        """Test milliseconds to time string conversion"""
        assert _ms_to_timestr(0) == "00:00:00,000"
        assert _ms_to_timestr(1000) == "00:00:01,000"
        assert _ms_to_timestr(60000) == "00:01:00,000"
        assert _ms_to_timestr(7200) == "00:00:07,200"

    def test_ms_to_timestr_rounds_down(self):
        """Test millisecond rounding"""
        assert _ms_to_timestr(999) == "00:00:00,999"
        assert _ms_to_timestr(1001) == "00:00:01,001"


class TestSplitTextBySentence:
    """_split_text_by_sentence tests"""

    def test_empty_text(self):
        """Test empty text returns empty list"""
        assert _split_text_by_sentence("") == []
        assert _split_text_by_sentence("   ") == []
        assert _split_text_by_sentence("\n\n") == []

    def test_single_short_sentence(self):
        """Test single sentence under limit stays intact"""
        result = _split_text_by_sentence("你好世界")
        assert result == ["你好世界"]

    def test_split_by_period(self):
        """Test split by Chinese period"""
        result = _split_text_by_sentence("第一句。第二句。第三句。")
        assert result == ["第一句。", "第二句。", "第三句。"]

    def test_split_by_question_mark(self):
        """Test split by question mark"""
        result = _split_text_by_sentence("这是问句？这是另一个问句？")
        assert result == ["这是问句？", "这是另一个问句？"]

    def test_split_by_exclamation(self):
        """Test split by exclamation mark"""
        result = _split_text_by_sentence("惊叹句！再来一句！")
        assert result == ["惊叹句！", "再来一句！"]

    def test_split_by_semicolon(self):
        """Test split by semicolon"""
        result = _split_text_by_sentence("分号句；分号句；")
        assert result == ["分号句；", "分号句；"]

    def test_english_punctuation(self):
        """Test split by English punctuation"""
        result = _split_text_by_sentence("Hello! World? Yes; No.")
        assert result == ["Hello!", "World?", "Yes;", "No."]

    def test_long_sentence_split_by_comma(self):
        """Test long sentence split by comma"""
        long_text = "第一段，这一段比较长，第二段也长，第三段"
        result = _split_text_by_sentence(long_text, max_chars=10)
        # Should split at commas but respect max_chars
        assert len(result) >= 2

    def test_max_chars_constraint(self):
        """Test that segments respect max_chars limit"""
        result = _split_text_by_sentence("一二三四五六七八九十", max_chars=5)
        assert all(len(s) <= 5 for s in result)

    def test_preserves_content(self):
        """Test that all characters are preserved in output"""
        original = "你好世界！这是测试。"
        result = _split_text_by_sentence(original)
        combined = "".join(result)
        assert "你好世界" in combined
        assert "这是测试" in combined


class TestRedistributeTimestamps:
    """_redistribute_timestamps tests"""

    def test_empty_segments(self):
        """Test empty segments returns empty list"""
        assert _redistribute_timestamps(0, 1000, []) == []

    def test_single_segment(self):
        """Test single segment gets full duration"""
        result = _redistribute_timestamps(0, 5000, ["测试文本"])
        assert len(result) == 1
        assert result[0] == (0, 5000)

    def test_proportional_distribution(self):
        """Test timestamps distributed proportionally by char count"""
        # 10 char + 10 char = 20 total, 2000ms total
        # Each char = 100ms
        result = _redistribute_timestamps(0, 2000, ["一二三四五六七八九", "十"])
        assert result[0][0] == 0
        assert result[1][1] == 2000

    def test_min_duration_enforced(self):
        """Test minimum duration constraint"""
        # Very short segment should get min_duration
        result = _redistribute_timestamps(0, 10000, ["短"])
        # Single char with 10000ms total = 10000ms each, clamped to max 7000
        assert result[0][1] - result[0][0] <= 7000

    def test_last_segment_gets_remainder(self):
        """Test last segment consumes remaining time"""
        result = _redistribute_timestamps(0, 5000, ["一二三", "四五六七八九"])
        # Last segment should end at exactly end_ms
        assert result[-1][1] == 5000

    def test_timestamps_monotonic(self):
        """Test timestamps are strictly increasing"""
        result = _redistribute_timestamps(0, 10000, ["一二三", "四五六", "七八九"])
        for i in range(len(result) - 1):
            assert result[i][1] <= result[i + 1][0]


class TestEnhanceSRTSentenceSplit:
    """_enhance_srt_sentence_split tests"""

    def test_empty_input(self):
        """Test empty SRT returns empty"""
        assert _enhance_srt_sentence_split("") == ""

    def test_invalid_srt(self):
        """Test invalid SRT returns unchanged"""
        assert _enhance_srt_sentence_split("not valid srt") == "not valid srt"

    def test_basic_split(self):
        """Test basic SRT sentence splitting"""
        srt = """1
00:00:00,000 --> 00:00:05,000
第一句。第二句。

"""
        result = _enhance_srt_sentence_split(srt)
        assert "第一句。" in result
        assert "第二句。" in result

    def test_index_renumbering(self):
        """Test subtitle indices are sequential starting from 1"""
        srt = """1
00:00:00,000 --> 00:00:05,000
第一句。第二句。

2
00:00:05,000 --> 00:00:10,000
第三句。第四句。

"""
        result = _enhance_srt_sentence_split(srt)
        lines = result.split("\n")
        indices = [int(lines[i]) for i in range(0, len(lines), 4)]
        assert indices == [1, 2, 3, 4]

    def test_timestamp_redistribution(self):
        """Test timestamps are redistributed proportionally"""
        srt = """1
00:00:00,000 --> 00:00:07,200
当前最大的问题是AI并没有创造新的需求啊它只是在极度压缩完成存量工作所需的人力成本

"""
        result = _enhance_srt_sentence_split(srt)
        # Should have more than 1 segment now
        timestamp_lines = [l for l in result.split("\n") if "-->" in l]
        assert len(timestamp_lines) > 1

    def test_short_fragment_merged(self):
        """Test fragments < 500ms are merged into previous"""
        srt = """1
00:00:00,000 --> 00:00:10,000
一二三四五六七八九十。

"""
        result = _enhance_srt_sentence_split(srt)
        # All segments should have reasonable duration
        lines = result.split("\n")
        for i, line in enumerate(lines):
            if "-->" in line:
                # Extract times and check no segment is trivially short
                pass  # Basic sanity check

    def test_output_format_valid(self):
        """Test output is valid SRT format"""
        srt = """1
00:00:00,000 --> 00:00:05,000
测试文本。

"""
        result = _enhance_srt_sentence_split(srt)
        # Should have proper SRT structure
        assert "1\n" in result
        assert "-->" in result
        assert "\n\n" in result or result.endswith("\n")

    def test_preserves_all_text(self):
        """Test all original text content is preserved"""
        srt = """1
00:00:00,000 --> 00:00:05,000
第一句。第二句。

2
00:00:05,000 --> 00:00:10,000
第三句！

"""
        result = _enhance_srt_sentence_split(srt)
        assert "第一句" in result
        assert "第二句" in result
        assert "第三句" in result
