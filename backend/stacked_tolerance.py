"""
Assemble a callout written as a value with its deviations stacked beside it.

A fit or limit dimension is drawn as one value followed by two smaller numbers
stacked vertically — the upper and lower deviation::

        Ø20H10 +0.084     →  Ø20H10 +0.084/0
                   0

Flat reading order destroys this. Sorting the parts into rows puts the upper
deviation on the value's own row (it straddles the row boundary) and the lower
one after it, so the recogniser emits ``+0.08420H100``. The parts are easy to
tell apart geometrically, so we read them by position instead: the big box is
the value, and the two smaller numeric boxes to its right, one above the other,
are its deviations.

Works in whatever frame the boxes are given in, so the caller passes the boxes
of a callout that has already been levelled along its leader line.
"""

from __future__ import annotations

import re
from typing import Any

Box = dict[str, Any]

# Every part must be read confidently: the assembled string is trusted over the
# recogniser's own (scrambled) read, so a shaky part would be worse than useless.
_PART_CONFIDENCE_MIN = 0.75
# A limit pair has no value box to anchor it, and an upside-down crop reads
# mirrored glyphs as numbers ("90" over ".75" at 0.84), so its rows must be
# read surely.
_LIMIT_CONFIDENCE_MIN = 0.85
# A deviation is smaller than its value but not a speck (a stray tick, a comma).
_MIN_DEVIATION_FRAC = 0.18
# A value box that swallowed its lower deviation is two rows tall, so the
# upper deviation's lone "0" is a smaller share of it.
_MERGED_DEVIATION_FRAC = 0.12
# A detected part this much shorter than the tallest is a sliver of a stroke.
_SPECK_FRAC = 0.1
_DEVIATION = re.compile(r"[+\-−–]?\d*[.,]?\d+")
_SIGNED_DEVIATION = re.compile(r"[+\-−–]\d*[.,]?\d+")
# A value whose lower deviation was detected on its own line: "25,32-0,05".
_TRAILING_DEVIATION = re.compile(r"(.*\d)\s*([+\-−–]\d*[.,]?\d+)")


def _has_digit(text: str) -> bool:
    return any(c.isdigit() for c in text or "")


def _center(box: Box) -> tuple[float, float]:
    return (box["x"] + box["w"] / 2.0, box["y"] + box["h"] / 2.0)


def _vertical_overlap(a: Box, b: Box) -> float:
    top = max(a["y"], b["y"])
    bottom = min(a["y"] + a["h"], b["y"] + b["h"])
    return max(0.0, bottom - top)


def _without_specks(boxes: list[Box]) -> list[Box]:
    """Drop slivers the detector boxes in a stroke's edge: a tenth of the
    tallest part's height or less is no digit."""

    tallest = max((b["h"] for b in boxes), default=0.0)
    return [b for b in boxes if b["h"] > tallest * _SPECK_FRAC]


def _joined_fragments(boxes: list[Box]) -> list[Box]:
    """Join a value the detector split along its line ("9" ".87", "059,"
    ",97"): parts of one height, side by side on one row. Deviations are
    signed or smaller, and limits sit one over the other, so they stay."""

    def text(box: Box) -> str:
        return (box.get("text") or "").strip()

    def joins(prev: Box, box: Box) -> bool:
        return (
            not _SIGNED_DEVIATION.fullmatch(text(prev))
            and not _SIGNED_DEVIATION.fullmatch(text(box))
            and _has_digit(text(prev))
            and _has_digit(text(box))
            and 0.65 <= box["h"] / prev["h"] <= 1 / 0.65
            # Level on one row: a Ø spanning both limit rows is not.
            and abs(_center(prev)[1] - _center(box)[1]) <= 0.15 * max(prev["h"], box["h"])
            # A lost point leaves a gap of up to about a third of a glyph.
            and box["x"] - (prev["x"] + prev["w"]) <= 0.4 * max(prev["h"], box["h"])
        )

    out: list[Box] = []
    for box in sorted(boxes, key=lambda b: b["x"]):
        # The partner on this row, which the other row's box may follow.
        at = next((i for i in range(len(out) - 1, -1, -1) if joins(out[i], box)), None)
        if at is None:
            out.append(box)
            continue
        prev = out[at]
        left, right = text(prev), text(box)
        gap = box["x"] - (prev["x"] + prev["w"])
        # Overlapping boxes read their shared glyph twice: "059," ",97".
        if gap < 0 and left and right and left[-1] == right[0]:
            right = right[1:]
        # Digits split at a clear gap had the decimal point between them,
        # lost with the split: "40" "1" is 40.1.
        elif gap > 0.15 * max(prev["h"], box["h"]) and left.isdigit() and right.isdigit():
            right = "." + right
        x0, y0 = min(prev["x"], box["x"]), min(prev["y"], box["y"])
        x1 = max(prev["x"] + prev["w"], box["x"] + box["w"])
        y1 = max(prev["y"] + prev["h"], box["y"] + box["h"])
        out[at] = {**prev, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                   "text": left + right, "conf": min(prev["conf"], box["conf"])}
    return out


def stacked_deviation_text(boxes: list[Box]) -> str | None:
    """
    Read ``boxes`` as ``value upper/lower``, or return ``None``.

    ``None`` means the parts do not form that pattern, and the caller should
    keep whatever the recogniser produced. The pattern is deliberately narrow:
    exactly one clear value box and exactly two numeric boxes stacked to its
    right, all read confidently, all overlapping the value's own line — so a
    neighbouring callout that crept into the crop is excluded rather than
    glued on.
    """
    usable = _joined_fragments(_without_specks([
        b
        for b in boxes
        if b.get("w", 0) > 1
        and b.get("h", 0) > 1
        and _has_digit(b.get("text", ""))
        and float(b.get("conf") or 0.0) >= _PART_CONFIDENCE_MIN
    ]))
    # Two parts when the value's box swallowed its lower deviation.
    if len(usable) < 2:
        return None

    def text(box: Box) -> str:
        return (box.get("text") or "").strip()

    # The value is the largest part that is not itself a signed deviation: a
    # drawing that sets its deviations at full size ("Ø85" with "-0,01" over
    # "-0,03", 34341600549) can make a deviation the largest box.
    values = [b for b in usable if not _SIGNED_DEVIATION.fullmatch(text(b))]
    main = max(values or usable, key=lambda b: b["w"] * b["h"])
    main_cx, _ = _center(main)
    min_height = main["h"] * _MIN_DEVIATION_FRAC

    # A deviation is a signed decimal; a label under the value ("nucleo 2")
    # is not one.
    candidates = [
        b
        for b in usable
        if b is not main
        and _DEVIATION.fullmatch(text(b))
        and _center(b)[0] > main_cx
        and b["h"] >= min_height
        and _vertical_overlap(b, main) > 0
    ]
    # Nothing may sit left of the value: that would make it a middle fragment,
    # not the start of the callout.
    # A fragment under a quarter of the value's height is no prefix.
    if any(
        _center(b)[0] < main_cx
        for b in usable
        if b is not main and b not in candidates and b["h"] >= main["h"] * 0.25
    ):
        return None

    value = text(main)
    merged = _TRAILING_DEVIATION.fullmatch(value)
    if merged and not candidates:
        # With the lower deviation on the value's line, the upper one is on
        # the line above and may clear the value's box ("0" over "25,30-0,02"),
        # or sit inside its top as a small glyph ("0" over "16,58-0,01").
        candidates = [
            b
            for b in usable
            if b is not main
            and _DEVIATION.fullmatch(text(b))
            and _center(b)[0] > main_cx
            and b["h"] >= main["h"] * _MERGED_DEVIATION_FRAC
            and -main["h"] <= main["y"] - (b["y"] + b["h"]) <= main["h"] * _MIN_DEVIATION_FRAC
        ]
    if len(candidates) == 1 and merged and _center(candidates[0])[1] < _center(main)[1]:
        # The lower deviation detected on the value's own line, the upper one
        # alone above it: "25,32-0,05" with "0" over it.
        value, low = merged.group(1).strip(), merged.group(2)
        up = text(candidates[0])
    elif len(candidates) == 2:
        candidates.sort(key=lambda b: _center(b)[1])
        upper, lower = candidates
        # The two deviations are stacked, not side by side.
        if _center(lower)[1] - _center(upper)[1] < min(upper["h"], lower["h"]) * 0.5:
            return None
        # One under the other: "2.5" read without its point puts the "5"
        # beside "+0.2", not under it.
        if min(upper["x"] + upper["w"], lower["x"] + lower["w"]) <= max(upper["x"], lower["x"]):
            return None
        up, low = text(upper), text(lower)
    else:
        return None
    if not value or not up or not low:
        return None
    # "-003" is "-0,03" read without its comma: no deviation is written so.
    if any(re.fullmatch(r"[+\-−–]?0\d+", t) for t in (up, low)):
        return None
    unsigned = [t[0] not in "+-−–" for t in (up, low)]
    if all(unsigned):
        # Two unsigned numbers are limits ("24xR" .009 over .006), never
        # deviations ("6.5" 0 over -0.5 with the signs lost reads "6 0/5").
        # Composing drops the space, so after a digit they would run into
        # the value: "Ø80G6 (80.03 over 80.01)" became "Ø80G680.03/80.01".
        if value[-1].isdigit():
            return None
    else:
        try:
            upper_value, lower_value = (float(t.replace(",", ".")) for t in (up, low))
        except ValueError:
            return None
        # Only a zero goes unsigned beside a signed partner; any other bare
        # number lost its sign ("-0,01" over "03"), and the pair is unknown.
        if any(bare and number != 0.0 for bare, number in zip(unsigned, (upper_value, lower_value))):
            return None
        # The upper deviation is the larger.
        if upper_value <= lower_value:
            return None
        if unsigned[0]:
            # "0" over "-0.05": signed, or "Ø18 0/-0.05" composes to Ø180.
            up = "+" + up
    return f"{value} {up}/{low}"


# The value at the start of a line read, after its Ø (often read as a 0).
_LINE_NOMINAL = re.compile(r"[ØøΦφ⌀∅]?(\d[\d.,]*)")


def value_contradicts_line(value: str, line_read: str) -> bool:
    """
    Whether the line read shows the assembled value lost something.

    The line read scrambles deviations but usually starts with the value
    intact. A value that is a strict tail of it lost its leading digits to a
    neighbouring box ("4" from "054-0.013"), and a degree sign the line read
    never saw is part of a deviation glyph ("16,58°").
    """

    if "°" in value and "°" not in line_read:
        return True
    line = _LINE_NOMINAL.match(line_read.strip())
    value_digits = re.sub(r"\D", "", value)
    if line is None or not value_digits:
        return False
    nominal = re.sub(r"\D", "", line.group(1))
    readings = {nominal, nominal[1:]} if nominal.startswith("0") else {nominal}
    if value_digits in readings:
        return False
    # "2" from "2.2±0.3" lost only its point, which the caller restores.
    return any(
        reading.endswith(value_digits) and not reading.startswith(value_digits)
        for reading in readings
    )


# A limit's two numbers: unsigned decimals (".501", "66.16"); a part read
# without its point ("501") is repaired from its partner below.
_LIMIT_PART = re.compile(r"\d*[.,]?\d+")
# The ring of a Ø on its own often reads as a zero ("0" left of 33.30 over
# 33.27); a lone zero before two limits has no other meaning.
_PREFIX_SYMBOLS = {"Ø": "Ø", "∅": "Ø", "⌀": "Ø", "φ": "Ø", "ø": "Ø", "0": "Ø", "O": "Ø", "R": "R"}
# The two numbers of a dual dimension differ by the inch, within rounding.
_MM_PER_INCH = 25.4
_DUAL_UNIT_SLACK = 0.02
# Rows may share this much of the shorter one's height.
_ROW_OVERLAP_MAX = 0.3


def _limit_number(text: str, partner: str) -> str:
    if "." in text or "," in text or not text.isdigit():
        return text
    digits = re.sub(r"\D", "", partner)
    point = partner.replace(",", ".").find(".")
    if point < 0 or len(digits) != len(text):
        return text
    # "501" under-read from ".501": take the partner's point position.
    lead = len(re.sub(r"\D", "", partner[:point]))
    return text[:lead] + "." + text[lead:]


def _has_leading_point(gray: Any, box: Box) -> bool:
    """Whether a lone dot sits just left of ``box``'s digits, on its baseline.

    The detector drops the point of ".114" though it boxes the digits; the
    dot is a small blob, separate from the first digit, in the bottom part of
    the row.
    """

    import numpy as np

    h = box["h"]
    x0, x1 = int(max(0, box["x"] - 0.5 * h)), int(min(gray.shape[1], box["x"] + 0.6 * h))
    y0, y1 = int(max(0, box["y"])), int(min(gray.shape[0], box["y"] + h))
    band = gray[y0:y1, x0:x1]
    if band.size == 0:
        return False
    lightest, darkest = float(band.max()), float(band.min())
    if lightest - darkest < 40:
        return False
    ink = band < lightest - 0.3 * (lightest - darkest)
    columns = ink.any(axis=0)
    # The first run of inked columns is the dot, if it is narrow, a gap
    # follows it, and its ink lies in the lower part of the row.
    start = int(np.argmax(columns)) if columns.any() else -1
    if start < 0:
        return False
    end = start
    while end < len(columns) and columns[end]:
        end += 1
    if end >= len(columns) or end - start > 0.3 * h:
        return False
    # The next ink is the box's first digit: a "1" between the dot and the
    # box means the detector dropped more than the point (".155" as "55").
    after = end + int(np.argmax(columns[end:])) if columns[end:].any() else -1
    if after < 0 or x0 + after < box["x"] - 0.15 * h:
        return False
    rows = np.nonzero(ink[:, start:end].any(axis=1))[0]
    return bool(rows.min() >= 0.5 * band.shape[0] and rows.max() - rows.min() <= 0.3 * h)


def with_leading_points(boxes: list[Box], gray: Any) -> list[Box]:
    """``boxes`` with a "." put back before bare integers that show a dot."""

    return [
        {**b, "text": "." + b["text"].strip()}
        if (b.get("text") or "").strip().isdigit() and _has_leading_point(gray, b)
        else b
        for b in boxes
    ]


def stacked_limit_text(boxes: list[Box]) -> str | None:
    """
    Read ``boxes`` as a limit dimension ``max/min``, or return ``None``.

    The maximum is written over the minimum, both at full size and aligned
    one under the other (".501" over ".498", "66.16" over "65.41"). A single
    box to their left may carry the prefix (Ø, R, "2X"). Anything else in the
    crop means it is not this pattern.
    """
    usable = _joined_fragments(
        _without_specks([b for b in boxes if b.get("w", 0) > 1 and b.get("h", 0) > 1])
    )
    rows = [
        b
        for b in usable
        if _LIMIT_PART.fullmatch((b.get("text") or "").strip())
        and float(b.get("conf") or 0.0) >= _LIMIT_CONFIDENCE_MIN
    ]
    if len(rows) != 2:
        return None
    upper, lower = sorted(rows, key=lambda b: _center(b)[1])
    # Stacked: barely overlapping rows, similar height, overlapping columns.
    # Tightly set rows touch: the boxes of "16.00" over "15.99" share a few
    # pixels.
    if _vertical_overlap(upper, lower) > _ROW_OVERLAP_MAX * min(upper["h"], lower["h"]):
        return None
    if not 0.6 <= upper["h"] / lower["h"] <= 1.6:
        return None
    if min(upper["x"] + upper["w"], lower["x"] + lower["w"]) - max(upper["x"], lower["x"]) <= 0:
        return None

    others = [b for b in usable if b is not upper and b is not lower]
    prefix = ""
    if others:
        if len(others) > 1:
            return None
        box = others[0]
        if box["x"] + box["w"] / 2.0 >= min(upper["x"], lower["x"]):
            return None
        text = (box.get("text") or "").strip()
        count = re.fullmatch(r"(\d+)\s*[xX×]\s*([RØ]?)", text)
        if count:
            prefix = f"{count.group(1)}X{count.group(2)} "
        else:
            # A low-confidence symbol box: trust only its shape class, and
            # leave anything unrecognised to the caller's own Ø evidence.
            prefix = _PREFIX_SYMBOLS.get(text, "")

    up = (upper.get("text") or "").strip()
    low = (lower.get("text") or "").strip()
    up, low = _limit_number(up, low), _limit_number(low, up)
    # Both limits are decimals: "3" over "8" is a fraction, and "0,500" over
    # "0" a cut-off crop.
    if not all(any(c in part for c in ".,") for part in (up, low)):
        return None
    try:
        high, small = float(up.replace(",", ".")), float(low.replace(",", "."))
    except ValueError:
        return None
    if high <= small:
        return None
    # A dual dimension with its bracketed inches read without the brackets:
    # "52.23" over "2.056" is one length in mm and in inches, not a limit.
    if small > 0 and abs(high / small / _MM_PER_INCH - 1.0) < _DUAL_UNIT_SLACK:
        return None
    return f"{prefix}{up}/{low}"
