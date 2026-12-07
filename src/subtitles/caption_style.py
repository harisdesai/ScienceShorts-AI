"""Configurable ASS subtitle styling for 1080x1920 YouTube Shorts."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_KINETIC_FONTS: tuple[str, ...] = (
    "Montserrat",
    "Poppins",
    "Arial Black",
    "Impact",
    "Segoe UI",
    "Arial",
)

DEFAULT_SCIENTIFIC_KEYWORDS: frozenset[str] = frozenset(
    {
        "earth",
        "sun",
        "moon",
        "equator",
        "atmosphere",
        "oceans",
        "momentum",
        "solar",
        "orbit",
        "orbiting",
        "rotating",
        "rotation",
        "spinning",
        "gravity",
        "tides",
        "kilometers",
        "hour",
        "year",
        "winds",
        "flooding",
        "hypothetical",
        "climate",
        "seasons",
        "planet",
        "space",
    }
)


def _installed_windows_font_names() -> set[str]:
    """Read installed font display names from the Windows registry if available."""
    names: set[str] = set()
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts",
        ) as key:
            count = winreg.QueryInfoKey(key)[1]
            for i in range(count):
                val_name, _val_data, _ = winreg.EnumValue(key, i)
                clean = val_name.split("(")[0].strip().lower()
                if clean:
                    names.add(clean)
    except Exception:
        pass
    return names


def resolve_font_name(
    preferred: tuple[str, ...] | str = DEFAULT_KINETIC_FONTS,
    *,
    installed_fonts: set[str] | None = None,
    fallback: str = "Arial",
) -> str:
    """Return the first available font from preferred candidates, or fallback."""
    candidates = (preferred,) if isinstance(preferred, str) else tuple(preferred)
    available = _installed_windows_font_names() if installed_fonts is None else {
        f.lower() for f in installed_fonts
    }
    if not available:
        return fallback
    for candidate in candidates:
        low = candidate.strip().lower()
        if any(low == inst or inst.startswith(f"{low} ") for inst in available):
            return candidate.strip()
    return fallback


@dataclass(frozen=True)
class CaptionStyle:
    """Typography, color, safe-area positioning, and phrase-wrapping settings."""

    play_res_x: int = 1080
    play_res_y: int = 1920
    font_name: str = "Arial"
    font_size: int = 62
    primary_color: str = "&H00FFFFFF"
    highlight_color: str = "&H0000FFFF"
    keyword_color: str = "&H007FFFFF"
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
    enable_pop_animation: bool = False
    pop_scale_percent: int = 106
    emphasize_keywords: bool = False
    keywords: frozenset[str] = field(default_factory=lambda: DEFAULT_SCIENTIFIC_KEYWORDS)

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
        if self.pop_scale_percent < 100 or self.pop_scale_percent > 125:
            raise ValueError("pop_scale_percent must be between 100 and 125")

    @classmethod
    def kinetic(
        cls,
        *,
        font_name: str | None = None,
        font_size: int = 90,
        uppercase: bool = True,
        margin_v: int = 400,
    ) -> "CaptionStyle":
        """Create the premium mobile-first kinetic caption preset (85-100px, 2-4 words)."""
        resolved_font = font_name or resolve_font_name(DEFAULT_KINETIC_FONTS)
        return cls(
            font_name=resolved_font,
            font_size=font_size,
            primary_color="&H00FFFFFF",
            highlight_color="&H0000FFFF",
            keyword_color="&H007FFFFF",
            outline_color="&H00000000",
            back_color="&H90000000",
            bold=True,
            outline=6.0,
            shadow=3.0,
            alignment=2,
            margin_l=90,
            margin_r=90,
            margin_v=margin_v,
            uppercase=uppercase,
            min_words_per_phrase=2,
            max_words_per_phrase=3,
            max_chars_per_line=16,
            max_lines=2,
            pause_threshold=0.35,
            enable_pop_animation=True,
            pop_scale_percent=106,
            emphasize_keywords=True,
        )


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
