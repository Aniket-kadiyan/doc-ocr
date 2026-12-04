"""Read a callout that spans more than one line, or carries a stacked deviation.

The batch recogniser reads a crop as one text line: it scales the whole crop
to one line height. A callout printed in two rows ("※10 +0.1/0 (#4422キー溝)"
over "(KEY WAY)") is then squashed into noise, and a deviation pair stacked
inside a line ("+0.1" over "0") is flattened into "+01".

This reader takes one line detection, two reads of the widest line to tell
which way up a turned crop is, one pass over the lines and candidate pairs,
and a second over the text around a pair only when one reads. Crops are read
one at a time: on CPU a padded batch costs more than its crops singly.

* A turned box cannot say 90 from 270 degrees. The widest line is read both
  ways up, and the surer read decides; the lines of one callout share a
  direction.
* Inside each line, a stacked pair is found from geometry alone: two rows
  of glyphs of one size, one over the other, with no glyph crossing between
  them (see ``stacked_runs``). The two parts are read separately and kept
  only if both read as deviations, so the dots of a 氵 radical or two
  strokes of a leader can never pose as a tolerance.
* The text around a pair is read on its own, and a mark the short read lost
  ("※") is taken back from the whole line's read.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from PIL import Image

# White border the line detector needs around a crop's text.
DETECT_PAD = 12
# A part no bigger than this, in the tallest glyph's heights, is a point or
# a speck: it rides along inside a pair's crop but never shapes one.
SPECK_FRAC = 0.15
# A glyph at least this tall for its width can seed a pair; a rule or a
# minus sign cannot (an underline lies under a value like a lower row).
SEED_MIN_ASPECT = 0.4
# Glyphs of one row of a pair sit closer than this, in band heights.
RUN_GAP_FRAC = 0.6
# How far a glyph may reach past a band and still belong to it, in band
# heights: a "+" is set a little low, and a scan's slight tilt walks a row's
# baseline down ("+0.05" on 81810200044: "0" ends at 41 px, "05" at 46).
BAND_SLACK_FRAC = 0.4
# A part wider than this many glyph heights is a leader or a rule, not a glyph.
RULE_MIN_GLYPHS = 3.0
# One stacked part, as read: an optional sign, then a number.
_DEVIATION = re.compile(r"[+\-−–±]?\d*[.,]?\d+")
_ZEROS = str.maketrans("oO", "00")
_SIGNS = str.maketrans({"−": "-", "–": "-", "±": ""})
# Paper added either side of a detected line, in line heights.
LINE_REACH_FRAC = 0.25
# A box this close beside a taller one, in the taller one's heights, and
# centred within its height, is part of its line.
LINE_JOIN_GAP_FRAC = 1.0
# A box this much shorter than the line it overlaps is part of it (a stack's
# row is about half the line); a neighbouring line is nearer its height.
LINE_PART_FRAC = 0.65
# A line read less surely than this is a neighbour's stroke or a leader
# read as text ("1", "II P"), not part of the callout. Real lines read
# above 0.85; a stacked pair's parts are checked by their grammar instead.
LINE_MIN_CONFIDENCE = 0.75
# A line cut by the crop's edge with less than this of its height inside the
# crop is a neighbour's text; the callout's own lines grazing a tight box
# keep nearly all of theirs.
CUT_LINE_INSIDE_FRAC = 0.6
# A part narrower than this, in glyph heights, and longer than a glyph is an
# extension line, not text.
STROKE_MAX_FRAC = 0.15
# The same judged without the page around the crop (a box the user drew),
# against the callout's whole lines' median height: its lines differ in size.
CUT_LINE_ESTIMATE_FRAC = 0.5
# The most lines one callout spans: value, its text, and their translations
# ("91 (KEYWAY) ※20.1 +0.05/0 (#4422キー溝) (… THIS DRAWING)" is four).
MAX_CALLOUT_LINES = 4


def _ink(gray: np.ndarray) -> np.ndarray | None:
    darkest, lightest = np.percentile(gray, 1), np.percentile(gray, 99)
    if lightest - darkest < 40:
        return None
    return (gray < lightest - 0.45 * (lightest - darkest)).astype(np.uint8)


def stacked_runs(line: Image.Image) -> list[tuple[int, int, int, int, int]]:
    """Every stacked pair inside one upright text line, as
    ``(x0, x1, top, split, bottom)`` in the line's pixels.

    Judged from the pair's own glyphs, not the line's: a pair can sit lower
    than its value ("6-※R8" with "+0.05" over "0" hangs below the value's
    middle). A pair is seeded by two glyphs one wholly over the other with
    nothing bridging the gap between them (the dots of "※" sit inside its
    cross), then grown sideways over glyphs that lie within either row, and
    stopped by anything crossing the gap: a glyph of the value or the text.
    """

    import cv2

    ink = _ink(np.asarray(line.convert("L"), dtype=np.float32))
    if ink is None:
        return []
    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes = [tuple(int(v) for v in stats[i][:4]) for i in range(1, count) if stats[i][4] >= 3]
    if not boxes:
        return []
    tallest = max(h for _x, _y, _w, h in boxes)
    parts = sorted(
        (b for b in boxes if max(b[2], b[3]) > SPECK_FRAC * tallest), key=lambda b: b[0]
    )

    def x_overlap(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        return min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0])

    def within(part: tuple[int, ...], band: list[int], seed_height: int) -> float:
        """How much of ``part`` lies in ``band``, 0 when it cannot join: a
        glyph taller than the row's own glyphs is the value's ("8" of "R8"
        beside "+0.05"), however well it lines up."""
        if part[3] > (1.0 + BAND_SLACK_FRAC) * seed_height:
            return 0.0
        inside = (min(part[1] + part[3], band[1]) - max(part[1], band[0])) / part[3]
        return inside if inside >= 1.0 - BAND_SLACK_FRAC else 0.0

    found: list[tuple[int, int, int, int, int]] = []
    for upper in parts:
        for lower in parts:
            if (
                lower is upper
                or not x_overlap(upper, lower)
                or lower[1] < upper[1] + upper[3]
                or min(upper[3], lower[3]) < SEED_MIN_ASPECT * max(upper[2], lower[2])
                or any(x0 <= upper[0] < x1 for x0, x1, *_r in found)
            ):
                continue
            gap = (upper[1] + upper[3], lower[1])
            # No glyph crosses the gap within the pair's width.
            if any(
                p[1] < gap[0] and p[1] + p[3] > gap[1] and x_overlap(p, upper) and x_overlap(p, lower)
                and p[2] <= RULE_MIN_GLYPHS * max(upper[3], lower[3])
                for p in parts
            ):
                continue
            bands = [[upper[1], upper[1] + upper[3]], [lower[1], lower[1] + lower[3]]]
            # Both rows are set in one size: the taller seed is the glyph
            # height ("+" over "0" seeds a pair whose digits are the 0's).
            glyph = max(upper[3], lower[3])
            members = {upper, lower}
            x0, x1 = min(upper[0], lower[0]), max(upper[0] + upper[2], lower[0] + lower[2])
            grown = True
            while grown:
                grown = False
                for part in parts:
                    if part in members:
                        continue
                    reach = RUN_GAP_FRAC * max(b[1] - b[0] for b in bands)
                    if part[0] > x1 + reach or part[0] + part[2] < x0 - reach:
                        continue
                    fits = [within(part, b, glyph) for b in bands]
                    if not any(fits):
                        continue
                    band = bands[fits.index(max(fits))]
                    members.add(part)
                    band[0], band[1] = min(band[0], part[1]), max(band[1], part[1] + part[3])
                    x0, x1 = min(x0, part[0]), max(x1, part[0] + part[2])
                    grown = True
            # The rows may overlap by a scan's tilt, no more. A glyph of the
            # value or the text crossing the split inside the grown pair: the
            # bands were two halves of ordinary glyphs. A part wider than a
            # few glyphs is a leader or a rule, which may run under a pair.
            split = (bands[0][1] + bands[1][0]) // 2
            if (
                bands[0][1] - bands[1][0] > BAND_SLACK_FRAC * glyph
                or any(a < x1 and x0 < b for a, b, *_r in found)
                or any(
                    p not in members
                    and p[2] <= RULE_MIN_GLYPHS * glyph
                    and p[0] < x1 and p[0] + p[2] > x0
                    and p[1] + 1 < split < p[1] + p[3] - 1
                    for p in parts
                )
            ):
                continue
            found.append((x0, x1, bands[0][0], split, bands[1][1]))
    return sorted(found)


def _without_cut_neighbours(
    padded: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    context: Image.Image | None,
) -> list[tuple[int, int, int, int]]:
    """``boxes`` without the lines of a neighbouring callout the crop cuts
    through ("(OVERALL LENGTH)" above "※270 0/-0.1", its lower half read
    "YOVCOAL LENCTLN").

    A line with ink on the crop's top or bottom row is cut. How much of it
    the crop holds is measured in ``context`` (the same crop with paper
    beyond those edges, centred on it) by following its ink past the edge:
    a line of the callout grazing a tight box loses the tops of its brackets,
    a neighbour most of its height. Without context it is estimated against
    the callout's whole lines, more loosely: a callout's lines differ in
    size ("(KEYWAY)" is half its kanji line's height).
    """

    ink = _ink(np.asarray(padded.convert("L"), dtype=np.float32))
    if ink is None:
        return boxes
    top_row, bottom_row = DETECT_PAD, padded.height - DETECT_PAD - 1
    outer = None if context is None else _ink(np.asarray(context.convert("L"), dtype=np.float32))
    if outer is not None:
        dx = (context.width - (padded.width - 2 * DETECT_PAD)) // 2 - DETECT_PAD
        dy = (context.height - (padded.height - 2 * DETECT_PAD)) // 2 - DETECT_PAD

    def ink_height(box: tuple[int, int, int, int]) -> int:
        rows = np.flatnonzero(ink[box[1] : box[3], box[0] : box[2]].any(axis=1))
        return int(rows[-1] - rows[0] + 1) if rows.size else 0

    def edges(box: tuple[int, int, int, int]) -> list[int]:
        return [
            row
            for row in (top_row, bottom_row)
            if box[1] <= row < box[3] and ink[row, box[0] : box[2]].any()
        ]

    def beyond(box: tuple[int, int, int, int], row: int, glyph_limit: float) -> int:
        """How far the ink crossing ``row`` in the line's columns reaches
        past it, in the context, up to a glyph's height. A leader or frame
        (wider than a few glyphs) and an extension line (a thin stroke longer
        than a glyph) cross edges whatever the text is, and are not counted;
        anything else past the edge is text the crop cuts, a neighbour line
        or one running across ("Ra1.6" turned, above "※20.1")."""
        edge, x0, x1 = row + dy, box[0] + dx, box[2] + dx
        reach = 0
        for left, top, width, height in parts:
            if not (top <= edge < top + height and left < x1 and x0 < left + width):
                continue
            if width > RULE_MIN_GLYPHS * glyph_limit or (
                width < STROKE_MAX_FRAC * glyph_limit and height > glyph_limit
            ):
                continue
            past = top + height - 1 - edge if row == bottom_row else edge - top
            reach = max(reach, min(past, glyph_limit))
        return reach

    if outer is not None:
        import cv2

        count, _labels, stats, _centres = cv2.connectedComponentsWithStats(outer, connectivity=8)
        parts = [tuple(int(v) for v in stats[i][:4]) for i in range(1, count)]

    whole = [ink_height(box) for box in boxes if not edges(box)]
    kept = []
    for box in boxes:
        cut_at = edges(box)
        if not cut_at:
            kept.append(box)
            continue
        height = ink_height(box)
        if outer is not None:
            # No glyph is taller than the tallest line around it.
            glyph_limit = max([height, *whole])
            inside = height / max(height + sum(beyond(box, row, glyph_limit) for row in cut_at), 1)
            keep = inside >= CUT_LINE_INSIDE_FRAC
        else:
            keep = not whole or height >= CUT_LINE_ESTIMATE_FRAC * float(np.median(whole))
        if keep:
            kept.append(box)
    return kept


def _apart(boxes: list[tuple[int, int, int, int]], padded: Image.Image) -> list[tuple[int, int, int, int]]:
    """``boxes`` with each pair of lines that overlap, one over the other,
    cut apart at the emptiest row between them. Tightly set lines get boxes
    reaching into each other, and a crop holding the next line's tops reads
    both ("(E-AYPは本E S ALCORDING…)" for "（キー溝の位相は本図のこと）" over
    "(KEY WAY PHASE IS ACCORDING…)")."""

    ink = _ink(np.asarray(padded.convert("L"), dtype=np.float32))
    if ink is None:
        return boxes
    out = [list(box) for box in boxes]
    for upper in out:
        for lower in out:
            centred_lower = (lower[1] + lower[3]) > (upper[1] + upper[3])
            if (
                lower is upper
                or not centred_lower
                or lower[1] >= upper[3]
                or min(upper[2], lower[2]) <= max(upper[0], lower[0])
            ):
                continue
            x0, x1 = min(upper[0], lower[0]), max(upper[2], lower[2])
            band = ink[lower[1] : upper[3], x0:x1].sum(axis=1)
            cut = lower[1] + int(np.argmin(band))
            # Never past either line's middle: that is a merged box, not two.
            if not (upper[1] + upper[3]) / 2 < cut < (lower[1] + lower[3]) / 2:
                continue
            upper[3], lower[1] = cut, cut
    return [tuple(box) for box in out]


def _pair_crops(line: Image.Image, run: tuple[int, int, int, int, int]) -> list[Image.Image]:
    """A stacked pair's upper and lower parts."""

    x0, x1, top, mid, bottom = run
    return [
        line.crop((max(x0 - 1, 0), max(top - 1, 0), x1 + 1, mid)),
        line.crop((max(x0 - 1, 0), mid, x1 + 1, min(bottom + 1, line.height))),
    ]


def _text_crops(line: Image.Image, runs: list[tuple[int, int, int, int, int]]) -> list[Image.Image]:
    """The line's text between its stacked pairs, one crop before each pair
    and one after the last; a crop too thin to hold a glyph is ``None``."""

    edges = [0] + [v for x0, x1, *_rest in runs for v in (x0, x1 + 1)] + [line.width]
    return [
        line.crop((a, 0, b, line.height)) if b - a >= 3 else None
        for a, b in zip(edges[::2], edges[1::2])
    ]


# A run of marks at a read's start, before its first letter, digit or
# bracket; "Ø" is a letter to ``\w`` but a mark here.
_LEADING_MARKS = re.compile(r"(?:[Ø⌀]|[^\w(（\[])+")


def _leading_symbol(line_read: str, first_piece: str) -> str:
    """``first_piece`` with the marks the whole line's read starts with, when
    the piece's own read lost them: read alone, "※270" comes back "270",
    where the line around it read "※270-01(#4422全長)"."""

    marks = _LEADING_MARKS.match(line_read)
    if marks is None or first_piece.startswith(marks.group()):
        return first_piece
    if not line_read[marks.end():].startswith(first_piece[:2]):
        return first_piece
    return marks.group() + first_piece


def _is_pair(upper: str, lower: str) -> bool:
    """Both parts read as deviations ("+0.1" over "0") or limits (".501" over
    ".498"): each carries a sign or a point, or is a bare zero, and the upper
    is the larger. Two strokes of a leader read "1" over "1" are neither, and
    "+0" over "0" (a "+0.05" that lost its digits) bounds nothing."""
    if not all(
        _DEVIATION.fullmatch(part) and (part == "0" or any(c in part for c in "+-−–±.,"))
        for part in (upper, lower)
    ):
        return False
    high, low = (float(p.translate(_SIGNS).replace(",", ".")) for p in (upper, lower))
    return high > low


def _signed_pair(upper: str, lower: str) -> tuple[str, str]:
    """The pair with the sign a recogniser dropped from its small print, where
    the other part says it: over "0" the upper deviation is positive ("0.015"
    over "0" is "+0.015"), under "0" the lower one negative. Only a pointed
    part is signed: a leader's stroke reads "1", never "1.0"."""

    def unsigned(part: str) -> bool:
        return (part[:1].isdigit() or part[:1] == ".") and any(c in part for c in ".,")

    if lower == "0" and unsigned(upper):
        return "+" + upper, lower
    if upper == "0" and unsigned(lower):
        return upper, "-" + lower
    return upper, lower


def text_boxes(
    pipeline: Any, crop: Image.Image
) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """``crop`` padded white, and the text detector's boxes in it."""

    padded = Image.new("RGB", (crop.width + 2 * DETECT_PAD, crop.height + 2 * DETECT_PAD), "white")
    padded.paste(crop.convert("RGB"), (DETECT_PAD, DETECT_PAD))
    boxes = [
        (int(x), int(y), int(x + w), int(y + h))
        for x, y, w, h, _conf in pipeline._run_text_detector(padded)
        if w >= 4 and h >= 4
    ]
    return padded, boxes


def read_callout_lines(
    pipeline: Any,
    crop: Image.Image,
    *,
    upright: bool = False,
    max_lines: int | None = MAX_CALLOUT_LINES,
    context: Image.Image | None = None,
    lines_only: bool = False,
) -> dict[str, Any] | None:
    """The callout in ``crop`` read line by line, or ``None`` when it is one
    plain line (the single-line read already covers that).

    ``crop`` runs along the text, either way up unless ``upright`` says it
    is known to be the right way up (then its lines are not voted on).
    The page scan and Draw Value both pass the crop at the drawing's own
    resolution, so one callout reads the same either way. A crop with more
    than ``max_lines`` lines is a note block, not read (``None``: a box the
    user drew is read whatever it holds). ``context`` is the crop with
    the page beyond it, centred on it, to tell a neighbour's line cut by the
    crop's edge from the callout's own. ``lines_only`` reads nothing unless
    the text detector finds more than one line (an in-line stacked pair is
    one line). Returns ``text``,
    ``confidence`` (the weakest piece's), ``lines`` and ``stacked`` (pairs
    assembled).
    """
    from dimension_digits import correct_numeric_confusables
    from image_preprocess import clahe_rgb
    from symbol_normalize import fix_engineering_symbols_light

    padded, boxes = text_boxes(pipeline, crop)
    if not boxes:
        return None
    if lines_only:
        tallest = max(boxes, key=lambda b: b[3] - b[1])
        if all(tallest[1] <= (b[1] + b[3]) / 2.0 <= tallest[3] for b in boxes):
            return None
    # Which way up, asked of the recogniser: the widest line read upside down
    # reads far less surely. The text-line orientation model is no judge here
    # (it called both lines of an upright "※10 +0.1/0 (#4422キー溝)" over
    # "(KEY WAY)" upside down, and an upside-down "6-※R8 +0.05/0" upright),
    # and the lines of one callout all run one way.
    probe = ""
    if not upright:
        widest = padded.crop(max(boxes, key=lambda b: b[2] - b[0]))
        (as_cut, as_cut_conf), (turned, turned_conf) = pipeline._predict_text_recognition(
            [clahe_rgb(widest), clahe_rgb(widest.rotate(180))], batch_size=1
        )
        flip = float(turned_conf or 0.0) > float(as_cut_conf or 0.0)
        probe = str((turned if flip else as_cut) or "").strip()
    if not upright and flip:
        padded = padded.rotate(180)
        context = None if context is None else context.rotate(180)
        width, height = padded.size
        boxes = [(width - x1, height - y1, width - x0, height - y0) for x0, y0, x1, y1 in boxes]

    # A stacked deviation is boxed on its own ("+0.05" and "0" beside
    # "3-R137.6"): a box whose centre lies within a taller box's height, close
    # beside it, is part of that box's line. Beside, or a part of the line by
    # its size (a stack's "0" boxed inside "6-※R8"'s box): a line set tight
    # above another has its centre inside the lower one's box too.
    groups: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda b: b[1] - b[3]):
        centre = (box[1] + box[3]) / 2.0
        home = next(
            (
                group
                for group in groups
                if group[0][1] <= centre <= group[0][3]
                and max(g[0] for g in group) - box[2] <= LINE_JOIN_GAP_FRAC * (group[0][3] - group[0][1])
                and box[0] - max(g[2] for g in group) <= LINE_JOIN_GAP_FRAC * (group[0][3] - group[0][1])
                and (
                    min(box[2], max(g[2] for g in group)) - max(box[0], min(g[0] for g in group))
                    <= 0.5 * (box[2] - box[0])
                    or box[3] - box[1] < LINE_PART_FRAC * (group[0][3] - group[0][1])
                )
            ),
            None,
        )
        if home is None:
            groups.append([box])
        else:
            home.append(box)
    boxes = [
        (min(b[0] for b in g), min(b[1] for b in g), max(b[2] for b in g), max(b[3] for b in g))
        for g in groups
    ]

    boxes = _without_cut_neighbours(padded, boxes, context)
    if not boxes:
        return None

    # Reading order: rows top to bottom, a row being lines whose centres sit
    # within half a line of each other, then left to right.
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2.0)
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in boxes:
        centre = (box[1] + box[3]) / 2.0
        if rows and abs(centre - (rows[-1][0][1] + rows[-1][0][3]) / 2.0) <= 0.5 * min(
            box[3] - box[1], rows[-1][0][3] - rows[-1][0][1]
        ):
            rows[-1].append(box)
        else:
            rows.append([box])
    # The detector's box can clip a line's first or last glyph ("※"); a
    # little paper either side is safe, where above or below is the next line.
    ordered = _apart([box for row in rows for box in sorted(row, key=lambda b: b[0])], padded)
    lines = [
        padded.crop((max(x0 - reach, 0), y0, min(x1 + reach, padded.width), y1))
        for x0, y0, x1, y1 in ordered
        for reach in (int(LINE_REACH_FRAC * (y1 - y0)),)
    ]

    # More lines than a callout carries is a note block: reading it line by
    # line costs a second and only puts prose in review.
    if max_lines is not None and len(lines) > max_lines:
        return None
    runs = [stacked_runs(line) for line in lines]
    if len(lines) < 2 and not runs[0]:
        return None

    def read(images: list[Image.Image]) -> list[tuple[str, float]]:
        # The same contrast step the batch recogniser's own crops get.
        prepared = [clahe_rgb(image) for image in images]
        return [
            (str(text or "").strip(), float(conf or 0.0))
            # One crop per call: on CPU a batch pads every crop to the widest
            # and costs more than the crops read one by one (4 crops: 469 ms
            # batched, 220 ms singly).
            for text, conf in pipeline._predict_text_recognition(prepared, batch_size=1)
        ]

    # First every whole line, and every candidate pair's two parts.
    pair_images = [crop for line, found in zip(lines, runs) for run in found for crop in _pair_crops(line, run)]
    first = iter(read(lines + pair_images))
    line_reads = [next(first) for _line in lines]
    pairs: list[list[tuple[tuple[int, int, int, int, int], str, float]]] = []
    for found in runs:
        kept = []
        for run in found:
            (upper, up_conf), (lower, low_conf) = next(first), next(first)
            # A pair part is a number: a lone "o" there is a zero, and a point
            # after the last digit is a speck ("0." for "0").
            upper, lower = (p.replace(" ", "").translate(_ZEROS).rstrip(".,") for p in (upper, lower))
            upper, lower = _signed_pair(upper, lower)
            if _is_pair(upper, lower):
                kept.append((run, f"{upper}/{lower}", min(up_conf, low_conf)))
        pairs.append(kept)

    # Then the text around the pairs that read.
    gaps = [_text_crops(line, [run for run, _t, _c in kept]) if kept else [] for line, kept in zip(lines, pairs)]
    gap_images = [crop for crops in gaps for crop in crops if crop is not None]
    second = iter(read(gap_images) if gap_images else [])

    texts, confidences, assembled = [], [], 0
    for line_read, kept, crops in zip(line_reads, pairs, gaps):
        if kept:
            # The house form "value upper/lower": "※10 +0.1/0 (#4422…)".
            parts, text_conf = [], 1.0
            for index, crop in enumerate(crops):
                if crop is not None:
                    text, gap_conf = next(second)
                    # After the last pair, an unsure read is a leader's end
                    # ("L" at 0.14 after "※R7.57 0/-0.05"), not the callout.
                    trailing = index == len(kept) and gap_conf < LINE_MIN_CONFIDENCE
                    if text and not trailing:
                        parts.append(text)
                        text_conf = min(text_conf, gap_conf)
                if index < len(kept):
                    parts.append(kept[index][1])
            if parts and crops and crops[0] is not None:
                # The probe is the widest line read tight; margins sway
                # whether the recogniser keeps a "※".
                for whole in (line_read[0], probe):
                    parts[0] = _leading_symbol(whole, parts[0])
            text = " ".join(parts)
            conf = min([text_conf] + [c for _r, _t, c in kept])
        else:
            text, text_conf = line_read
            conf = text_conf
        text = fix_engineering_symbols_light(correct_numeric_confusables(text)[0]).strip()
        # A line with a pair that read is the callout's: read whole or in
        # pieces, it stands if either reads surely. Its weakest piece dropped
        # "[Φ8 +0.024/+0.015 (p6)(KNOCK PIN)]" ("Φ8" alone at 0.71, the line
        # at 0.87), and at another scale its whole read did (0.72, the
        # pieces at 0.92), so either line of the callout could go missing.
        if text and max(text_conf, line_read[1] if kept else 0.0) >= LINE_MIN_CONFIDENCE:
            texts.append(text)
            confidences.append(conf)
            assembled += len(kept)
    if not texts or (len(texts) < 2 and not assembled):
        return None
    return {
        "text": " ".join(texts),
        "confidence": min(confidences),
        "lines": len(texts),
        "texts": texts,
        "stacked": assembled,
    }
