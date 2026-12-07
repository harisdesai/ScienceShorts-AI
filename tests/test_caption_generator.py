"""Deterministic unit tests for ASS caption styling and generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.subtitles.caption_generator import (  # noqa: E402
    CaptionError,
    CaptionWord,
    assign_word_lines,
    build_ass_events,
    escape_ass_text,
    format_ass_timestamp,
    generate_captions,
    group_words_into_phrases,
    merge_numeric_tokens,
)
from src.subtitles.caption_style import (  # noqa: E402
    CaptionStyle,
    build_ass_header,
    resolve_font_name,
)


def _make_manifest(*, needs_review: bool = False, has_mismatch: bool = False) -> dict:
    return {
        "script_id": "test_short",
        "needs_review": needs_review,
        "mismatched_scenes": [1] if has_mismatch else [],
        "scenes": [
            {
                "scene_id": 1,
                "has_mismatch": has_mismatch,
                "words": [
                    {"word": "Imagine", "start": 0.0, "end": 0.4, "global_start": 0.0, "global_end": 0.4},
                    {"word": "Earth", "start": 0.4, "end": 0.8, "global_start": 0.4, "global_end": 0.8},
                    {"word": "without", "start": 0.8, "end": 1.2, "global_start": 0.8, "global_end": 1.2},
                    {"word": "the", "start": 1.2, "end": 1.4, "global_start": 1.2, "global_end": 1.4},
                    {"word": "Moon.", "start": 1.4, "end": 1.9, "global_start": 1.4, "global_end": 1.9},
                    {"word": "Nights", "start": 2.5, "end": 2.9, "global_start": 2.5, "global_end": 2.9},
                    {"word": "grow", "start": 2.9, "end": 3.2, "global_start": 2.9, "global_end": 3.2},
                    {"word": "darker.", "start": 3.2, "end": 3.8, "global_start": 3.2, "global_end": 3.8},
                ],
            }
        ],
    }


class TestCaptionGenerator(unittest.TestCase):
    def test_style_defaults_and_header(self) -> None:
        style = CaptionStyle()
        header = build_ass_header(style)
        self.assertIn("PlayResX: 1080", header)
        self.assertIn("PlayResY: 1920", header)
        self.assertIn("&H00FFFFFF", header)
        self.assertIn("&H0000FFFF", header)
        self.assertIn(",380,1", header)

        with self.assertRaises(ValueError):
            CaptionStyle(font_size=0)
        with self.assertRaises(ValueError):
            CaptionStyle(max_lines=3)

    def test_escaping_and_timestamps(self) -> None:
        self.assertEqual(escape_ass_text(r"a{b}\c" + "\nd"), r"a\{b\}\\\\c d".replace("\\\\\\\\", "\\\\"))
        self.assertEqual(escape_ass_text("100% {fact}\\test"), r"100% \{fact\}\\test")
        self.assertEqual(format_ass_timestamp(0.0), "0:00:00.00")
        self.assertEqual(format_ass_timestamp(5.9), "0:00:05.90")
        self.assertEqual(format_ass_timestamp(3661.25), "1:01:01.25")

    def test_phrase_grouping_pauses_and_line_wrapping(self) -> None:
        style = CaptionStyle(min_words_per_phrase=3, max_words_per_phrase=5, pause_threshold=0.35)
        words = [
            CaptionWord("Imagine", 0.0, 0.4),
            CaptionWord("Earth", 0.4, 0.8),
            CaptionWord("without", 0.8, 1.2),
            CaptionWord("the", 1.2, 1.4),
            CaptionWord("Moon.", 1.4, 1.9),
            # 0.6s natural pause -> must start a new phrase
            CaptionWord("Nights", 2.5, 2.9),
            CaptionWord("grow", 2.9, 3.2),
            CaptionWord("much", 3.2, 3.5),
            CaptionWord("darker.", 3.5, 4.0),
        ]
        phrases = group_words_into_phrases([words], style)
        self.assertEqual(len(phrases), 2)
        self.assertEqual([w.text for w in phrases[0]], ["Imagine", "Earth", "without", "the", "Moon."])
        self.assertEqual([w.text for w in phrases[1]], ["Nights", "grow", "much", "darker."])

        lines = assign_word_lines(phrases[0], style)
        self.assertEqual(set(lines), {0, 1})

    def test_non_overlapping_events_and_yellow_highlighting(self) -> None:
        style = CaptionStyle()
        words = [
            CaptionWord("Hello", 0.0, 0.4),
            CaptionWord("world", 0.4, 0.8),
            CaptionWord("today.", 1.4, 1.9),  # 0.6s pause before "today."
        ]
        phrases = group_words_into_phrases([words], style)
        events = build_ass_events(phrases, style)
        self.assertEqual(len(events), 3)

        # Verify yellow highlight on active word and white reset
        self.assertIn(r"{\c&H0000FFFF}Hello{\c&H00FFFFFF}", events[0])
        self.assertIn(r"{\c&H0000FFFF}world{\c&H00FFFFFF}", events[1])
        self.assertIn(r"{\c&H0000FFFF}today.{\c&H00FFFFFF}", events[2])

        # Verify non-overlapping start/end times
        prev_end = ""
        for evt in events:
            parts = evt.split(",", 3)
            start_ts, end_ts = parts[1], parts[2]
            self.assertLess(start_ts, end_ts)
            if prev_end:
                self.assertGreaterEqual(start_ts, prev_end)
            prev_end = end_ts

    def test_rejects_mismatches_and_preserves_previous_output_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sub_root = root / "subtitles"
            target_dir = sub_root / "test_short"
            target_dir.mkdir(parents=True, exist_ok=True)
            prev_ass = target_dir / "captions.ass"
            prev_ass.write_text("PREVIOUS_GOOD_ASS", encoding="utf-8")

            bad_manifest = root / "transcription_manifest.json"
            bad_manifest.write_text(
                json.dumps(_make_manifest(needs_review=True, has_mismatch=True)),
                encoding="utf-8",
            )

            with self.assertRaises(CaptionError):
                generate_captions(bad_manifest, output_root=sub_root)

            # Previous captions.ass must remain intact
            self.assertEqual(prev_ass.read_text(encoding="utf-8"), "PREVIOUS_GOOD_ASS")

            # Clean manifest succeeds and applies uppercase when configured
            good_manifest = root / "good_manifest.json"
            good_manifest.write_text(json.dumps(_make_manifest()), encoding="utf-8")
            res = generate_captions(
                good_manifest,
                style=CaptionStyle(uppercase=True),
                output_root=sub_root,
            )
            self.assertEqual(res["event_count"], 8)
            content = Path(res["output_path"]).read_text(encoding="utf-8")
            self.assertIn("IMAGINE", content)

    def test_kinetic_preset_font_fallback_pop_and_keywords(self) -> None:
        self.assertEqual(
            resolve_font_name(("Montserrat", "Arial Black"), installed_fonts={"arial black", "arial"}),
            "Arial Black",
        )
        self.assertEqual(
            resolve_font_name(("Montserrat", "Poppins"), installed_fonts={"times new roman"}),
            "Arial",
        )

        kinetic = CaptionStyle.kinetic(font_name="Arial Black", font_size=90)
        self.assertTrue(85 <= kinetic.font_size <= 100)
        self.assertTrue(2 <= kinetic.min_words_per_phrase <= kinetic.max_words_per_phrase <= 4)
        self.assertTrue(kinetic.enable_pop_animation)
        self.assertTrue(kinetic.emphasize_keywords)

        words = [
            CaptionWord("AT", 0.0, 0.2),
            CaptionWord("THE", 0.2, 0.4),
            CaptionWord("EQUATOR,", 0.4, 0.8),
            CaptionWord("1,670", 0.9, 1.4),
            CaptionWord("KM/H.", 1.4, 1.9),
        ]
        phrases = group_words_into_phrases([words], kinetic)
        self.assertTrue(all(len(p) <= 3 for p in phrases))
        events = build_ass_events(phrases, kinetic)

        # Active word gets pop animation; non-active keyword EQUATOR gets keyword_color
        self.assertIn(r"\t(0,70,\fscx106\fscy106)", events[0])
        self.assertIn(rf"{{\c{kinetic.keyword_color}}}EQUATOR,{{\c{kinetic.primary_color}}}", events[0])
        # Number 1,670 gets keyword_color when not active
        self.assertIn(rf"{{\c{kinetic.keyword_color}}}1,670{{\c{kinetic.primary_color}}}", events[4])

    def test_merge_numeric_tokens_preserves_complete_numbers_and_timestamps(self) -> None:
        raw = [
            CaptionWord("AT", 1.0, 1.2),
            CaptionWord("1,", 1.2, 1.4),
            CaptionWord("670", 1.4, 1.8),
            CaptionWord("KM/H,", 1.8, 2.2),
            CaptionWord("PI", 2.5, 2.7),
            CaptionWord("3.", 2.7, 2.9),
            CaptionWord("14", 2.9, 3.2),
            CaptionWord("AND", 3.2, 3.4),
            CaptionWord("100,", 3.4, 3.6),
            CaptionWord("000.", 3.6, 4.0),
        ]
        merged = merge_numeric_tokens(raw)
        self.assertEqual(
            [w.text for w in merged],
            ["AT", "1,670", "KM/H,", "PI", "3.14", "AND", "100,000."],
        )
        # Original start/end timestamps preserved
        self.assertEqual(merged[1].global_start, 1.2)
        self.assertEqual(merged[1].global_end, 1.8)
        self.assertEqual(merged[4].global_start, 2.7)
        self.assertEqual(merged[4].global_end, 3.2)
        self.assertEqual(merged[6].global_start, 3.4)
        self.assertEqual(merged[6].global_end, 4.0)


if __name__ == "__main__":
    unittest.main()
