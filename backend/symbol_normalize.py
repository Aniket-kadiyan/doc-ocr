"""Light OCR cleanup — normalize symbols without inventing Ø/±."""

from __future__ import annotations

import re

from angle_utils import normalize_primes
from page_value_filters import canonical_hole_glyphs


# Katakana the recogniser reads as something else, fixed only where the
# surrounding Japanese decides it; no rule fires in a value. Measured on
# 81810200044, no scale, contrast, denoise or model read "キー" right (0 of
# 20 crops): the long-vowel bar "ー" is the same stroke as the kanji "一"
# and a dash, and after "#4422" the recogniser's prior turns "キ" into "≠"
# or "+".
_KATAKANA = "\u30a1-\u30fa"
_KANJI = "\u3400-\u4dff\u4e00-\u9fff"
_BAR = "一ー\\-−‐"
# "≠" or "+" before a bar and a kanji: no notation puts a math sign there,
# and "キー" (key, as in "キー溝" keyway) is the word it was.
_KI_BEFORE_BAR = re.compile(rf"[≠+](?=[{_BAR}][{_KANJI}])")
# A bar after katakana and before more Japanese is the long-vowel mark: the
# kanji "一" does not follow katakana inside a word.
_LONG_VOWEL = re.compile(rf"(?<=[{_KATAKANA}])[一\-−‐](?=[\u3041-\u30ff{_KANJI}])")
# "キー満" is no word, and "满" is simplified Chinese, not Japanese: the
# keyway "キー溝" with its water radical misread.
_KEYWAY = re.compile(r"キー[满清満]")


def fix_katakana_confusions(text: str) -> str:
    """"#4422≠一溝" as "#4422キー溝", where only Japanese can stand."""

    t = _KI_BEFORE_BAR.sub("キ", text)
    t = _LONG_VOWEL.sub("ー", t)
    return _KEYWAY.sub("キー溝", t)


def fix_engineering_symbols_light(text: str) -> str:
    """Spacing and explicit symbols; phi→Ø only at line start."""
    if not text:
        return ""

    t = canonical_hole_glyphs(normalize_primes(text.strip()))
    t = t.replace("+/−", "±").replace("+/-", "±").replace("＋", "+")
    # Leading diameter / radius markers only (not φ inside numbers)
    t = re.sub(r"^[\s]*(?:⊕|∅|⌀|[φΦø])", "Ø", t)
    t = re.sub(r"^[\s]*([Rr])(?=\d)", r"R", t)
    t = re.sub(r"\s*([±°Ø'\"])\s*", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return fix_katakana_confusions(t)

