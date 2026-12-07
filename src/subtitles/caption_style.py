"""Configurable ASS subtitle styling for 1080x1920 YouTube Shorts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CaptionStyle:
    """Typography, color, safe-area positioning, and phrase-wrapping settings."""

    play_res_x: int = 1080
    play_res_y: int = 1920
    font_name: str = "Arial"
    font_size: int = 62
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    outline_color: str = "&H00000000"
    back_color: str = "&H80000000"
    bold: bool = True
    outline: float = 4.0
    shadow: float = 2.0
    alignment: int = 2
    margin_l: int = 80
    margin_r: int = 80
    margin_v: int = 380
    uppercase: bool = False
    min_words_per_phrase: int = 3
    max_words_per_phrase: int = 5
    max_chars_per_line: int = 24
    max_lines: int = 2
    pause_threshold: float = 0.35

    def __post_init__(self) -> None:
        if self.play_res_x <= 0 or self.play_res_y <= 0:
            raise ValueError("play_res_x and play_res_y must be positive")
        if not isinstance(self.font_name, str) or not self.font_name.strip():
            raise ValueError("font_name must be a non-empty string")
        if self.font_size <= 0:
            raise ValueError("font_size must be positive")
        if not (1 <= self.alignment <= 9):
            raise ValueError("alignment must be between 1 and 9")
        if self.margin_l < 0 or self.margin_r < 0 or self.margin_v < 0:
            raise ValueError("margins must be non-negative")
        if self.min_words_per_phrase < 1 or self.max_words_per_phrase < self.min_words_per_phrase:
            raise ValueError("Invalid min_words_per_phrase / max_words_per_phrase")
        if self.max_chars_per_line < 10:
            raise ValueError("max_chars_per_line must be >= 10")
        if self.max_lines < 1 or self.max_lines > 2:
            raise ValueError("max_lines must be 1 or 2")
        if self.pause_threshold <= 0:
            raise ValueError("pause_threshold must be positive")


def build_ass_header(style: CaptionStyle) -> str:
    """Build [Script Info], [V4+ Styles], and [Events] header for an ASS file."""
    bold_flag = -1 if style.bold else 0
    return "\n".join(
        [
            "[Script Info]",
            "Title: ScienceShorts-AI Captions",
            "ScriptType: v4.00+",
            f"PlayResX: {style.play_res_x}",
            f"PlayResY: {style.play_res_y}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            (
                f"Style: Default,{style.font_name},{style.font_size},"
                f"{style.primary_color},{style.highlight_color},"
                f"{style.outline_color},{style.back_color},"
                f"{bold_flag},0,0,0,100,100,0,0,1,"
                f"{style.outline},{style.shadow},"
                f"{style.alignment},{style.margin_l},{style.margin_r},{style.margin_v},1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
