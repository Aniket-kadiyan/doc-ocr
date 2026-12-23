"""Page and section scans driven by the trained callout detector.

The detector replaces the classic route's tiled text detection, quarter-turn
and slanted passes: one model pass boxes every callout on the page, oriented
along its own text. Each box is turned upright, read by the same batch
recogniser, gated by the same page value policy and labelled by the same
rules, so the result is the scan-job contract the client already consumes.
Notes are read from the detector's note boxes, and feature control frames
are looked for only around its other boxes, never over the whole sheet.

Draw Value (``/ocr/recognize``) never comes here: a single drawn value is
already located by the user and goes straight to OCR.
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import threading
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

import callout_detector
import scan_debug
import vlm_reader  # VLM experiment
from callout_lines import read_callout_lines, text_boxes
from phi_detector import TOPO_ACCEPT as PHI_TOPOLOGY_ACCEPT, detect_phi_topology
from feature_classifier import classify_feature
from ocr_pipeline import NOTES_MAX_PAGE_FRACTION, _centre_inside, _final_scan_counts, _inside_border
from page_scan import (
    PAGE_SCAN_RECOGNITION_BATCH_SIZE,
    bbox_center_in_scope,
    bbox_intersects_scope,
    overlaps_existing_value,
)
from page_value_filters import (
    PageValueCandidate,
    PageValueFilterDecision,
    evaluate_page_value,
    normalize_page_value_text,
    split_annotated_value,
)


logger = logging.getLogger(__name__)

# The first batch is small so the first balloons reach the client in about
# two seconds; later batches use the recogniser's normal batch size.
FIRST_BATCH_SIZE = 6
# A box this many times longer than it is tall is a line of prose, not a
# value. Every crop in a recogniser batch is padded to the widest, so prose
# read early slows the values around it; it is read last instead.
PROSE_MIN_ASPECT = 6.0
# A read with no number this sure of itself is plain text, not a squashed
# two-row callout: on 81810200044 every such read at 0.9 or more was right,
# and every one the line-by-line read repaired was below 0.65.
CONFIDENT_TEXT_READ = 0.9
# An annotated value read less surely than this goes to review. On 81810200044
# every correct one read at 0.61 or more: a stacked pair's lone "0" is the
# recogniser's weakest read, and it sets the line reader's confidence.
ANNOTATED_MIN_CONFIDENCE = 0.6
# An accepted read this unsure may be a fragment of a callout the line read
# could not make out: "Ø8" at 0.36 for "※Ø8 +0.015/0 (H7)(#4421)" over
# "[Ø8 +0.024/+0.015 (p6)(KNOCK PIN)]". It is read line by line as well. On
# 81810200044 and GEP5A34, 7 of 161 accepted reads fall below it.
UNSURE_READ = 0.5

# A lone 0, 1 or 8 read less surely than this, in a box the text detector
# finds no text in, or where only lines cross it, is a drawn line, not a value.
LINE_AS_GLYPH = 0.7
# Ink this many box heights tall runs past the box: a drawn line, not a glyph.
LINE_REACH = 1.5
# A line's ink spreads off its axis by its stroke width only; a glyph on it
# spreads further.
LINE_SPREAD = 0.1

# A box found only once every other box is whited out is published only when
# read as a value this surely. That page is bare extension and dimension
# lines, so the detector boxes the gaps between them: on turned 81810200044
# its 24 boxes read nothing, junk or a lone digit, all at 0.63 or less, while
# the values it exists for (crankcase 0.29, 0.25) read at 0.92 or more.
REVEALED_MIN_READ = 0.8

# The classic route's hard exclusions: a value here is never worth a review.
HARD_EXCLUSION_RULES = frozenset(
    {
        "table_region",
        "sheet_frame_label",
        "detail_view_section",
        "scale_information",
        "date",
        "revision_history",
        "note_information",
        "document_metadata",
        "text_line_fragment",
        "nothing_printed",
        "unsure_revealed",
        "revealed_residue",
    }
)


# A comma between two digits: the decimal mark on European drawings.
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
# GOST sheets star a dimension that a note explains ("R1*"); the reader gives
# the star back as "*" or as "°". A radius has no degrees, so either is the
# note mark, not part of the value.
_STARRED_RADIUS = re.compile(r"^(R\d+(?:\.\d+)?)\s*[*°]$")


# A value that starts with a digit; a leading 0 before another digit is the
# Ø glyph read as a zero ("05.27"), never part of the number.
_BARE_NUMBER = re.compile(r"^(?:0(?=[1-9]))?(?=\.?\d)")


def _with_diameter(text: str, crop: Image.Image) -> str:
    """Put back the Ø the recogniser dropped, when the crop shows one.

    The batch recogniser often returns "3.86" for a printed "Ø3,86". A slashed
    ring at the reading start is decisive evidence (it scores 0 on every
    plain value), so only that adds the prefix.
    """

    match = _BARE_NUMBER.match(text)
    if match is None or detect_phi_topology(crop)[0] < PHI_TOPOLOGY_ACCEPT:
        return text
    return "Ø" + text[match.end():]


# A limit dimension: its maximum over its minimum (".501/.498").
_LIMIT_PAIR = re.compile(r"\d*[.,]\d+/\d*[.,]\d+$")
# A read with nothing but a number in it ("66.161", "Ø.5018")...
# The letters of a note: a note read alone has two or more ("TYP", "全周").
_NOTE_WORD = re.compile(r"[#A-Za-z\u3040-\u30ff\u3400-\u9fff]")
_BARE_READ = re.compile(r"[Ø⌀R]?[\d.,]+")
# ...in a crop too narrow to hold it on one line was printed in two rows:
# the flat read of "66.16" over "65.41". Single-line callouts fill more than
# this width per character in crop heights.
_ONE_LINE_FILL = 0.35
# A read that lost most of its characters ("332" for "33.30" over "33.27")
# fails that test, but a box this square around two or more digits, with
# two bands of ink, is two rows all the same (".114" over ".104" as "44").
_TWO_ROW_ASPECT = 2.0


def _ink_rows(crop: Image.Image) -> int:
    """Bands of ink across the crop's right part, where stacked limits sit
    clear of the Ø that spans both rows. A band under a fifth of the crop's
    height is a leader line or a speck, not text."""

    gray = crop.convert("L").crop((int(crop.width * 0.35), 0, crop.width, crop.height))
    darkest, lightest = gray.getextrema()
    # Near the paper: faint scans print their text pale grey, and one dark
    # speck would put a halfway mark below every stroke.
    threshold = lightest - 0.3 * (lightest - darkest)
    pixels = gray.load()
    counts = [
        sum(pixels[x, y] < threshold for x in range(gray.width)) for y in range(gray.height)
    ]
    # Tightly set rows leave no blank line between them, only a valley of
    # anti-aliased edges and the odd descender.
    floor = max(counts, default=0) * 0.08
    inked = [count > floor for count in counts]
    bands, run = 0, 0
    for row in [*inked, False]:
        if row:
            run += 1
            continue
        if run >= crop.height * 0.2:
            bands += 1
        run = 0
    return bands


def _two_rows(text: str, crop: Image.Image) -> bool:
    if _BARE_READ.fullmatch(text) is None:
        return False
    if crop.width < _ONE_LINE_FILL * len(text) * crop.height:
        return True
    return (
        crop.width < _TWO_ROW_ASPECT * crop.height
        and sum(c.isdigit() for c in text) >= 2
        and _ink_rows(crop) >= 2
    )


def _only_drawn_lines(context: Image.Image) -> bool:
    """Whether the ink crossing the middle of ``context`` (a box's crop with
    as much page again past each long side) is drawn line, and only that.

    A line runs on past the box into the page beyond it; a printed glyph
    stays inside, and one touching a leader line bulges off it in the box. Specks
    under a quarter of the box's height are ignored.
    """

    box_height = context.height / (1.0 + 2.0 * CONTEXT_FRAC)
    gray = np.asarray(context.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    top, bottom = (context.height - box_height) / 2.0, (context.height + box_height) / 2.0
    lines = 0
    for index in range(1, count):
        _x, y, w, h, _area = stats[index]
        if max(w, h) < 0.25 * box_height or y + h <= top or y >= bottom:
            continue
        if h < LINE_REACH * box_height:
            return False
        # Judged inside the box only: past it, a line may run into other ink.
        ys, xs = np.nonzero(labels[int(top) : int(bottom)] == index)
        if len(xs) < 2:
            continue
        spread = np.sqrt(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float))))
        if spread[0] > LINE_SPREAD * spread[1]:
            return False
        lines += 1
    return lines > 0


# A stacked pair read as one line glues its deviations into one number:
# "Ø100" with "-0,012" over "-0,034" comes back as "Ø100-0.01208".
_FUSED_DEVIATION = re.compile(r"\d\s*[+-]\s*\d*\.\d{4,}$")
# A deviation after the value: the line read may have kept one of a stacked
# pair and dropped the other ("39 +0.5" over "-0.2" reads "39+0.5").
_SIGNED_DEVIATION = re.compile(r"\d\s*[+±-]\s*[.,]?\d")


# The value at the start of a read, after its symbol: "Ø" "2.2" "±0.3".
_NOMINAL = re.compile(r"([^\d.]*)(\d*\.?\d+)")


def _keep_nominal_point(line_read: str, restacked: str) -> str:
    """The re-read's deviations on the line read's value, where the finer
    detection lost the value's decimal point: "2.2±0.3" re-read as
    "2+0.3/0" is "2.2+0.3/0", and ".5-0.4" as "5+0/-0.4" is ".5+0/-0.4"."""

    line, stack = _NOMINAL.match(line_read), _NOMINAL.match(restacked)
    if line is None or stack is None:
        return restacked
    kept, lost = line.group(2), stack.group(2)
    if "." in kept and "." not in lost and kept.replace(".", "").endswith(lost):
        return restacked[: stack.start(2)] + kept + restacked[stack.end(2):]
    return restacked


def _right_way_up(crop: Image.Image, detection: callout_detector.Detection) -> tuple[Image.Image, bool]:
    """A vertical box's crop turned the right way up, and whether that is known.

    A vertical crop with decimal points is turned by where its points sit
    (``point_vote``); one without stays as cut and unsettled, so the stacked
    re-read still tries it both ways. Slanted boxes are cut reading rightward,
    which is how slanted text runs, and stay unsettled too.
    """

    if detection.upright:
        return crop, True
    if abs(detection.angle) <= 45.0:
        return crop, False
    vote = callout_detector.point_vote(crop)
    if vote < 0:
        return crop.rotate(180), True
    return crop, vote > 0


# The page read around a box, past its long sides, in box heights: enough to
# follow a line the box cuts through to its far edge.
CONTEXT_FRAC = 0.5


def _context_crop(image: Image.Image, detection: callout_detector.Detection, *, turned: bool) -> Image.Image:
    """The box's crop with the page beyond its long sides, centred on it and
    turned as the crop was, so the line reader can tell a neighbour the box
    cuts through from the callout's own lines."""

    grown = replace(detection, height=detection.height * (1.0 + 2.0 * CONTEXT_FRAC))
    context = callout_detector.upright_crop(image, grown)
    return context.rotate(180) if turned else context


def _restacked(
    pipeline: Any,
    crop: Image.Image,
    read: Mapping[str, Any],
    european_decimals: bool,
    turned: bool = False,
) -> str:
    """Re-read a callout whose deviations sit stacked beside it, or "".

    One line read flattens "Ø5,27" with "+0,01" over "0" into "05,27*0.01";
    a finer detection inside the crop separates the parts by position.

    A ``turned`` box (vertical or slanted) is cut along an angle that cannot
    say which end the text starts from, so about half come out upside down,
    and the text-line orientation model is no help on two-row crops. The
    pattern's own geometry is: upside down, the deviations sit left of the
    value and the smaller limit on top, so the wrong way never matches.
    """

    for view in (crop, crop.rotate(180)) if turned else (crop,):
        text = pipeline._stacked_deviation_read(view, dict(read)) or ""
        # A deviation pair always carries a sign ("+0.01/0", "0/-0.02");
        # "0.500/0" is a cut-off crop whose parts were glued together.
        if re.search(r"[+-]", text) or _LIMIT_PAIR.search(text):
            if european_decimals:
                text = _DECIMAL_COMMA.sub(".", text)
            return _with_diameter(text.strip(), view)
    return ""


def _state(text: str, decision: Any) -> tuple[str, str]:
    """Eligible, review or excluded for one read, with the reason."""

    if decision.rule_name in HARD_EXCLUSION_RULES:
        return "excluded", decision.reason
    if not text:
        return "review", "The detector found a callout but recognition returned no text"
    if not decision.accepted:
        if decision.rule_name == "no_numeric_component":
            return "excluded", decision.reason
        return "review", "The detected callout could not be read as an engineering value"
    return "eligible", decision.reason


# A section is also detected on its own render, its long side at the
# model's input size: tight stacked dimension chains the model misses at page scale
# (crankcase top view: 1 of 7) it finds zoomed (6 of 7 at 3.1x). A section
# smaller than the page over this factor is grown about its centre instead
# of zoomed further. The margin, a fraction of the page's long side, keeps
# callouts on the scope's edge whole.
SECTION_MAX_ZOOM = 3.0
SECTION_MARGIN = 0.01


def _section_region(
    scope: Mapping[str, float], page_size: tuple[int, int]
) -> tuple[float, float, float, float]:
    """The part of the page, in page pixels, a section is detected on."""

    page_w, page_h = page_size
    long_side = max(page_w, page_h)
    margin = SECTION_MARGIN * long_side
    x0 = max(scope["x"] - margin, 0.0)
    y0 = max(scope["y"] - margin, 0.0)
    x1 = min(scope["x"] + scope["width"] + margin, float(page_w))
    y1 = min(scope["y"] + scope["height"] + margin, float(page_h))
    grow = long_side / SECTION_MAX_ZOOM - max(x1 - x0, y1 - y0)
    if grow > 0:
        x0, x1 = max(x0 - grow / 2, 0.0), min(x1 + grow / 2, float(page_w))
        y0, y1 = max(y0 - grow / 2, 0.0), min(y1 + grow / 2, float(page_h))
    return x0, y0, x1 - x0, y1 - y0


def _detect_section(
    render_region: Callable[[tuple[float, float, float, float], float], Image.Image],
    scope: Mapping[str, float],
    page_size: tuple[int, int],
    trace: list[dict[str, Any]] | None = None,
) -> list[callout_detector.Detection]:
    """Detections in a section's own render, in page pixels. ``trace``, when
    given, collects the render and its boxes (the debug dump)."""

    x, y, w, h = _section_region(scope, page_size)
    zoom = callout_detector.INPUT_SIZE / max(w, h)
    render = render_region((x, y, w, h), zoom)
    found = callout_detector.detect(render)
    if trace is not None:
        trace.append({"scope": dict(scope), "region": (x, y, w, h), "zoom": zoom, "render": render, "found": found})
    return [replace(d.scaled(1 / zoom), cx=d.cx / zoom + x, cy=d.cy / zoom + y) for d in found]


def _zoomed_detections(
    render_region: Callable[[tuple[float, float, float, float], float], Image.Image],
    image: Image.Image,
    page_layout: Any,
    scope_bbox: Mapping[str, float] | None,
    stop: threading.Event,
    trace: list[dict[str, Any]] | None = None,
) -> list[callout_detector.Detection]:
    """Every box the section, or each of the page's views, shows zoomed, in
    page pixels. Views left when ``stop`` is set (the scan ended) are skipped."""

    scopes = [scope_bbox] if scope_bbox is not None else _view_scopes(image, page_layout)
    found: list[callout_detector.Detection] = []
    for scope in scopes:
        if stop.is_set():
            break
        found += _detect_section(render_region, scope, image.size, trace)
    return found


def _hidden_detections(
    image: Image.Image,
    found: Sequence[callout_detector.Detection],
    trace: list[Image.Image] | None = None,
) -> list[callout_detector.Detection]:
    """The page detected again with every box in ``found`` painted white, as
    the viewer's hide mode does: a callout crowded by its boxed neighbours
    can surface once they are gone."""

    from PIL import ImageDraw

    hidden = image.copy()
    draw = ImageDraw.Draw(hidden)
    for detection in found:
        draw.polygon(detection.corners(), fill="white")
    if trace is not None:
        trace.append(hidden)
    return callout_detector.detect(hidden)


def _whited_out(
    image: Image.Image,
    boxes: Sequence[Mapping[str, float]],
    origin: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
) -> Image.Image:
    """``image`` with each box painted white. Boxes are in page pixels;
    ``origin`` is where the image starts on the page and ``scale`` its
    pixels per page pixel."""

    if not boxes:
        return image
    from PIL import ImageDraw

    out = image.copy()
    draw = ImageDraw.Draw(out)
    ox, oy = origin
    for b in boxes:
        draw.rectangle(
            [
                (b["x"] - ox) * scale,
                (b["y"] - oy) * scale,
                (b["x"] + b["width"] - ox) * scale,
                (b["y"] + b["height"] - oy) * scale,
            ],
            fill="white",
        )
    return out


def _shared_fraction(box: Mapping[str, float], other: Mapping[str, float]) -> float:
    """How much of the smaller of two boxes they share."""

    w = min(box["x"] + box["width"], other["x"] + other["width"]) - max(box["x"], other["x"])
    h = min(box["y"] + box["height"], other["y"] + other["height"]) - max(box["y"], other["y"])
    smaller = min(box["width"] * box["height"], other["width"] * other["height"])
    return max(w, 0.0) * max(h, 0.0) / max(smaller, 1e-9)


def _revealed_residue(text: str, box: Mapping[str, float], outcomes: Sequence[Mapping[str, Any]]) -> bool:
    """Whether a box found with every other box whited out read only part of
    an overlapping box's read: ink that box's edge left behind.

    81810200044: the box of "3-※R137.6 +0.05/0" starts inside its "3"; whited
    out, half the "3" and the leader stayed, were boxed wide around them and
    read "3" at 1.0, sharing only 0.21 of that box (the guard there is 0.25).
    """
    bare = re.sub(r"\s+", "", text)
    return bool(bare) and any(
        _shared_fraction(box, outcome["bbox"]) > 0
        and bare in re.sub(r"\s+", "", str(outcome.get("text") or ""))
        for outcome in outcomes
    )


def _view_scopes(image: Image.Image, page_layout: Any) -> list[dict[str, float]]:
    """The page's drawing views, as sections to look at zoomed. Text
    sections (notes, labels, the title block) are left to the page pass."""

    from drawing_sections import detect_drawing_sections

    try:
        sections = detect_drawing_sections(image, table_masks=page_layout.table_masks)
    except Exception:  # noqa: BLE001 - the page pass already has its boxes
        return []
    return [section.bbox.to_dict() for section in sections if section.kind == "view"]


# White border the line detector needs around a note's text.
NOTE_DETECT_PAD = 12
# The detector's note box can stop a letter short of the text; the crop
# reaches this fraction of the box past each end of its lines. Not across
# them: that picks up the labels printed beside a note.
NOTE_REACH = 0.06


def _read_note(
    pipeline: Any,
    image: Image.Image,
    detection: callout_detector.Detection,
    to_page: float,
    other_boxes: Sequence[Mapping[str, float]] = (),
) -> dict[str, Any] | None:
    """One detected note, read line by line, as a General Note region.

    A line centred in ``other_boxes`` (another detected callout overlapping
    the note, such as a view label) belongs to that callout, not the note.

    The note is turned upright along the detector's own angle, split into
    lines by the text detector, and the lines are read in one recogniser
    batch: a few small crops instead of a pass over the whole sheet. The
    lines are joined by the notes code's own grouping, so numbered points
    split exactly as they do for any other note.
    """
    from note_blocks import Fragment, TextBlock, build_lines, normalized_note_text

    reach = detection.width * NOTE_REACH
    detection = replace(detection, width=detection.width + 2 * reach)
    upright = callout_detector.upright_crop(image, detection)
    padded = Image.new("RGB", (upright.width + 2 * NOTE_DETECT_PAD, upright.height + 2 * NOTE_DETECT_PAD), "white")
    padded.paste(upright, (NOTE_DETECT_PAD, NOTE_DETECT_PAD))
    lines = [
        (x - NOTE_DETECT_PAD, y - NOTE_DETECT_PAD, w, h)
        for x, y, w, h, _conf in pipeline._run_text_detector(padded)
        if w >= 2 and h >= 2
    ]
    if not lines:
        return None
    reads = pipeline._recognize_page_batch(
        [upright.crop((int(x), int(y), int(x + w), int(y + h))) for x, y, w, h in lines],
        batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
    )
    # A note printed the other way up reads line by line correctly once each
    # line is turned, but its lines then run bottom to top.
    flipped = sum(int(r.get("orientation_correction") or 0) == 180 for r in reads) * 2 > len(reads)
    width, height = upright.size

    def to_page_box(box: Mapping[str, float]) -> dict[str, float]:
        """An upright-crop box as an axis-aligned box in page pixels."""
        theta = math.radians(detection.angle + (180.0 if flipped else 0.0))
        ux, uy = math.cos(theta), math.sin(theta)
        xs, ys = [], []
        for u, v in (
            (box["x"], box["y"]),
            (box["x"] + box["width"], box["y"]),
            (box["x"], box["y"] + box["height"]),
            (box["x"] + box["width"], box["y"] + box["height"]),
        ):
            du, dv = u - width / 2.0, v - height / 2.0
            xs.append((detection.cx + du * ux - dv * uy) * to_page)
            ys.append((detection.cy + du * uy + dv * ux) * to_page)
        return {
            "x": round(min(xs), 1),
            "y": round(min(ys), 1),
            "width": round(max(xs) - min(xs), 1),
            "height": round(max(ys) - min(ys), 1),
        }

    fragments = []
    for (x, y, w, h), read in zip(lines, reads):
        text = str(read.get("text") or "").strip()
        # Only the box's own lines: the reach exists to finish a clipped
        # line, not to collect the value printed beyond its end.
        if not text or not reach <= x + w / 2.0 <= upright.width - reach:
            continue
        if flipped:
            x, y = width - x - w, height - y - h
        if any(_centre_inside(to_page_box({"x": x, "y": y, "width": w, "height": h}), box) for box in other_boxes):
            continue
        fragments.append(Fragment(text=text, x=x, y=y, w=w, h=h, confidence=float(read.get("confidence") or 0.0)))
    built = sorted(build_lines(fragments), key=lambda line: (line.ly, line.lx))
    if not built:
        return None
    block = TextBlock(lines=built)

    page = detection.scaled(to_page)
    text = normalized_note_text(block)
    region = {
        "candidate_id": f"YN{int(page.cx):05d}{int(page.cy):05d}",
        "bbox": page.bbox(),
        "text": text,
        "confidence": round(block.confidence, 4),
        "type": "General Note",
        "category": "General Note",
        "subtype": None,
        "label": "General Notes",
        "orientation": "vertical" if abs(page.angle) > 45.0 else "horizontal",
        "rotation": 0 if page.upright else page.angle,
        "needs_review": False,
        "recognized": bool(text),
        "agreement": 0.0,
        "engine": "callout-detector+paddleocr",
        "symbols_detected": None,
        "note_reason": "detected note",
        "heading": None,
        "raw_text": "\n".join(line.text for line in built),
        "lines": [
            {"text": line.text, "bbox": to_page_box(line.page_box()), "heading": False}
            for line in block.all_lines
        ],
        "detector_class": page.class_name,
        "detector_score": round(page.score, 3),
    }
    if not page.upright:
        region["oriented_box"] = page.oriented_box()
    return region


def scan_with_detector(
    pipeline: Any,
    image: Image.Image,
    *,
    layout: Callable[[], Any],
    scope_bbox: Mapping[str, float] | None = None,
    existing_value_boxes: Sequence[Mapping[str, float]] = (),
    hidden_value_boxes: Sequence[Mapping[str, float]] = (),
    read_frames: bool = True,
    european_decimals: bool = False,
    progress_callback: Callable[..., None] | None = None,
    detail_image: Image.Image | None = None,
    render_region: Callable[[tuple[float, float, float, float], float], Image.Image] | None = None,
) -> dict[str, Any]:
    """Scan a page, or the centres inside ``scope_bbox``, with the detector.

    ``layout`` builds the page layout; it runs alongside detection.
    ``detail_image`` is the same page at a higher resolution, when one can be
    rendered from the source PDF. Detection and reading use it; everything
    published is mapped back to ``image`` pixels.
    ``render_region(box, zoom)`` renders ``box`` (``image`` pixels) at
    ``zoom`` times ``image``'s resolution; given one, a section, or each
    drawing view of a page, is also detected on its own zoomed render, for
    callouts the page detection missed.
    ``hidden_value_boxes`` (``image`` pixels) are the balloons hidden in the
    viewer: they are painted white in every image the detector sees, so a
    callout they crowd can surface.
    ``european_decimals`` reads a comma between digits as the decimal point
    ("Ø23,50" is Ø23.50), so the value gate and label rules see "Ø23.50".
    """

    def report(**progress: Any) -> None:
        if progress_callback is not None:
            progress_callback(**progress)

    # DEBUG_DUMP=1: every stage below, written to its own files.
    dump = scan_debug.ScanDump()
    zoom_trace: list[dict[str, Any]] = []
    hidden_trace: list[Image.Image] = []

    def dump_reads(name: str, since: int) -> None:
        dump.boxes(name, image, scan_debug.outcomes(candidate_outcomes[since:]))

    scope_kind = "page" if scope_bbox is None else "section"
    report(
        stage="detecting",
        message="Finding callouts with the trained detector",
        percent=10,
        completed=0,
        total=1,
        operation_label="Callout detection",
    )
    # Reading always uses the page's detail render; only where the boxes come
    # from differs. The published centres are limited to the scope either way.
    detail = detail_image or image
    to_page = image.width / detail.width
    detail = _whited_out(detail, hidden_value_boxes, scale=1 / to_page)
    if render_region is not None and hidden_value_boxes:
        render_clean = render_region

        def render_region(
            box: tuple[float, float, float, float], zoom: float
        ) -> Image.Image:
            return _whited_out(render_clean(box, zoom), hidden_value_boxes, box[:2], zoom)

    if hidden_value_boxes:
        report(
            stage="detecting",
            message=f"Finding callouts with {len(hidden_value_boxes)} hidden balloons whited out",
            percent=10,
            completed=0,
            total=1,
            operation_label="Callout detection",
            overlay={
                "enabled": True,
                "page_width": image.width,
                "page_height": image.height,
                "scope_kind": scope_kind,
                "hidden_masks": [dict(b) for b in hidden_value_boxes],
            },
        )
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending_layout = pool.submit(layout)
        found = [(d, d.scaled(to_page)) for d in callout_detector.detect(detail)]
        page_layout = pending_layout.result()
    dump.image("page_input", image)
    if detail is not image:
        dump.image("detail_input", detail)
    dump.boxes("page_yolo", image, scan_debug.detections([p for _, p in found]))
    # A section is looked at zoomed; a page, view by view. That runs while
    # the page's own boxes are read, so the first balloons do not wait on it.
    zoom_pool = ThreadPoolExecutor(max_workers=1) if render_region is not None else None
    zoom_stop = threading.Event()
    pending_zoom = (
        zoom_pool.submit(
            _zoomed_detections, render_region, image, page_layout, scope_bbox, zoom_stop,
            zoom_trace if dump.active else None,
        )
        if zoom_pool is not None
        else None
    )
    page_boxes = [p.bbox() for _, p in found]
    frame_boxes: list[tuple[tuple[float, float, float, float], bool]] = []
    skipped_existing: list[callout_detector.Detection] = []
    note_boxes: list[tuple[callout_detector.Detection, callout_detector.Detection]] = []

    def prepared(
        pairs: list[tuple[callout_detector.Detection, callout_detector.Detection]],
    ) -> list[tuple[callout_detector.Detection, callout_detector.Detection]]:
        """The values to read: in scope, not already ballooned, notes set
        aside, in reading order."""
        if scope_bbox is not None:
            pairs = [(d, p) for d, p in pairs if bbox_center_in_scope(p.bbox(), scope_bbox)]
        # Any callout may carry a feature control frame, including one already
        # ballooned: a frame upgrades the tolerance balloon it encloses.
        frame_boxes.extend(
            ((b["x"], b["y"], b["width"], b["height"]), abs(p.angle) > 45.0)
            for d, p in pairs
            if d.class_name != "note"
            for b in (p.bbox(),)
        )
        skipped = [p for _, p in pairs if overlaps_existing_value(p.bbox(), existing_value_boxes)]
        skipped_existing.extend(skipped)
        pairs = [(d, p) for d, p in pairs if p not in skipped]
        # Notes are paragraphs: they are read line by line after the values,
        # not through the single-line value recogniser.
        note_boxes.extend((d, p) for d, p in pairs if d.class_name == "note")
        values = [(d, p) for d, p in pairs if d.class_name != "note"]
        # Reading order, so the balloons published batch by batch are numbered
        # down the page rather than by detector confidence. A row is one
        # typical callout tall, whatever the render resolution.
        row = statistics.median([p.height for _, p in values]) if values else 1.0
        values.sort(
            key=lambda pair: (
                pair[1].width >= PROSE_MIN_ASPECT * pair[1].height,
                round(pair[1].cy / max(row, 1.0)),
                pair[1].cx,
            )
        )
        return values

    found = prepared(found)

    table_masks = [mask.to_dict() for mask in page_layout.table_masks]
    candidates: list[PageValueCandidate] = []
    regions: list[dict[str, Any]] = []
    review_candidates: list[dict[str, Any]] = []
    candidate_outcomes: list[dict[str, Any]] = []
    rule_counts: dict[str, int] = {}

    # Published values become balloons at once, and a notes block read later
    # withdraws the values inside it; a balloon left there would also block
    # the note. Values in a detected note wait for the final result.
    notes_pending = True

    def unsettled(region: Mapping[str, Any]) -> bool:
        return notes_pending and any(_centre_inside(region["bbox"], p.bbox()) for _, p in note_boxes)

    def snapshot() -> dict[str, Any]:
        published = [r for r in regions if not unsettled(r)]
        reviews = [r for r in review_candidates if not unsettled(r)]
        counts = _final_scan_counts(published, reviews, candidate_outcomes)
        return {
            "count": counts["eligible_count"],
            "coordinate_space": "page",
            **counts,
            "duplicates_removed": 0,
            "skipped_existing_count": len(skipped_existing),
            "filter_rule_counts": dict(sorted(rule_counts.items())),
            "regions": published,
            "review_candidates": reviews,
            "candidate_outcomes": list(candidate_outcomes),
        }

    total = 0

    def read_values(
        values: list[tuple[callout_detector.Detection, callout_detector.Detection]],
        *,
        revealed: bool = False,
    ) -> None:
        """Read and judge ``values``; ``revealed`` ones (from the page with
        every found box whited out) are published only when read surely."""

        nonlocal total
        total += len(values)
        batches = [values[:FIRST_BATCH_SIZE]] + [
            values[start : start + PAGE_SCAN_RECOGNITION_BATCH_SIZE]
            for start in range(FIRST_BATCH_SIZE, len(values), PAGE_SCAN_RECOGNITION_BATCH_SIZE)
        ]
        report(
            stage="recognizing",
            message=f"Reading {total} detected callouts",
            percent=20 + int(50 * len(candidates) / max(total, 1)),
            completed=len(candidates),
            total=total,
            candidate_count=total,
            operation_label="Callout recognition",
        )
        for batch in batches:
            if not batch:
                continue
            cut = [callout_detector.upright_crop(detail, d) for d, _ in batch]
            views = [_right_way_up(raw, d) for raw, (d, _) in zip(cut, batch)]
            crops = [crop for crop, _settled in views]
            if vlm_reader.enabled():  # VLM experiment
                reads = vlm_reader.read_values(pipeline, crops, [known for _crop, known in views])
            else:
                reads = pipeline._recognize_page_batch(
                    crops,
                    batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
                )
            for (detail_box, detection), read, (crop, settled), raw in zip(batch, reads, views, cut):
                # VLM experiment: the model reads stacked deviations and
                # several lines in its one read, so none of the re-reads
                # below run on its reads.
                by_vlm = vlm_reader.is_vlm_read(read)
                read_text = str(read.get("text") or "")
                if european_decimals:
                    read_text = _DECIMAL_COMMA.sub(".", read_text)
                read_text = _with_diameter(read_text.strip(), crop)
                read_text = _STARRED_RADIUS.sub(r"\1", read_text)
                candidate = PageValueCandidate(text=read_text, bbox=detection.bbox())
                candidates.append(candidate)
                # Judged against the values read so far and never revisited, so
                # a balloon published early is never contradicted by the final
                # result.
                decision = evaluate_page_value(
                    candidate,
                    page_candidates=candidates,
                    table_masks=table_masks,
                    page_size=image.size,
                )
                # The detector boxes blank strips between extension lines
                # (turned 81810200044: 20 of 46 reviews). A read of nothing
                # where the text detector finds no text either has nothing
                # for a person to check; one it finds text in (a note block
                # read sideways) is still reviewed. An unsure lone 0, 1 or 8
                # is an extension line read as a glyph (turned 81810200044:
                # "1" at 0.19-0.61 in blank strips). The text detector boxes
                # a line cut by the crop's edge as text, so the page past
                # the box decides that one.
                line_read = (
                    decision.rule_name == "ambiguous_single_character"
                    and float(read.get("confidence") or 0.0) < LINE_AS_GLYPH
                )
                if (not read_text or line_read) and (
                    not text_boxes(pipeline, crop)[1]
                    or (line_read and _only_drawn_lines(_context_crop(detail, detail_box, turned=False)))
                ):
                    decision = PageValueFilterDecision(
                        accepted=False,
                        rule_name="nothing_printed",
                        reason="The detector boxed an area with no text printed in it",
                    )
                fused = not by_vlm and decision.accepted and (
                    _FUSED_DEVIATION.search(read_text) is not None
                    or _SIGNED_DEVIATION.search(read_text) is not None
                    or _two_rows(read_text, crop)
                )
                # A deviation coarser than its nominal ("197.89 +56") is a
                # stacked pair read flat, as surely as an invalid read.
                if not by_vlm and (
                    decision.rule_name in ("invalid_engineering_value", "implausible_deviation") or fused
                ):
                    restacked = _restacked(
                        pipeline, crop, read, european_decimals, turned=not settled
                    )
                    if fused and restacked:
                        restacked = _keep_nominal_point(read_text, restacked)
                    # An accepted read is replaced only by a real pair.
                    if restacked and (not fused or "/" in restacked):
                        retry = PageValueCandidate(text=restacked, bbox=detection.bbox())
                        retry_decision = evaluate_page_value(
                            retry,
                            page_candidates=[*candidates[:-1], retry],
                            table_masks=table_masks,
                            page_size=image.size,
                        )
                        if retry_decision.accepted:
                            candidate, decision = retry, retry_decision
                            candidates[-1] = retry
                # The line read squashes a callout printed in two rows, or a
                # pair stacked inside a line, into noise ("※10 +0.1/0
                # (#4422キー溝)" over "(KEY WAY)" read "+"). Read line by line,
                # only where the line read failed, or where an accepted read
                # still looks like a flattened pair ("※R7.57-0.05" for "0"
                # over "-0.05") and the restack found none. A confident read
                # with no number in it is text read right ("(OVERALL LENGTH)"
                # at 0.999); line by line it only gains a neighbour's fragment.
                confidence = float(read.get("confidence") or 0.0)
                confident_text = (
                    decision.rule_name == "no_numeric_component" and confidence >= CONFIDENT_TEXT_READ
                )
                rejected = (
                    not decision.accepted
                    and decision.rule_name not in HARD_EXCLUSION_RULES
                    and not confident_text
                )
                pair_lost = fused and "/" not in candidate.text
                # A value with words read as one line may have lost a line of
                # them ("25(#4421キー溝)" over "(KEY WAY)").
                worded = decision.rule_name == "annotated_engineering_value"
                unsure = decision.accepted and confidence < UNSURE_READ
                # A read with no pair may be one line of several: "2" for
                # "(ALL AROUND)" over "R2(全周)". The reader then reads only a
                # box its text detector finds more than one line in.
                partial = (
                    decision.accepted
                    and not (rejected or pair_lost or worded or unsure)
                    and "/" not in candidate.text
                )
                lines, texts = None, []
                if not by_vlm and (rejected or pair_lost or worded or unsure or partial):
                    # Only the detector's upright boxes are known: the point
                    # vote that settles a turned crop misjudges two rows. An
                    # upright box that failed may be upside down (a page
                    # turned 180°), so it is read both ways.
                    lines = read_callout_lines(
                        pipeline,
                        crop,
                        upright=detection.upright and not rejected,
                        context=_context_crop(detail, detail_box, turned=crop is not raw),
                        lines_only=partial,
                    )
                if lines is not None:
                    texts = [_DECIMAL_COMMA.sub(".", t) if european_decimals else t for t in lines["texts"]]
                    # The Ø the line read lost too ("085.21 +0.05/0").
                    retry = PageValueCandidate(text=_with_diameter(" ".join(texts), crop), bbox=detection.bbox())

                    def judge(text: str) -> PageValueFilterDecision:
                        return evaluate_page_value(
                            PageValueCandidate(text=text, bbox=detection.bbox()),
                            page_candidates=[*candidates[:-1], retry],
                            table_masks=table_masks,
                            page_size=image.size,
                        )

                    retry_decision = judge(retry.text)
                    # A callout over several lines that fails as a whole may be
                    # one value with lines of words under or over it.
                    lined = None if retry_decision.accepted else split_annotated_value(retry.text, texts)
                    if lined is not None and judge(lined.value).accepted:
                        retry_decision = PageValueFilterDecision(
                            accepted=True,
                            rule_name="annotated_engineering_value",
                            reason="One value with lines of words printed with it",
                        )
                    # An accepted read is replaced only by an accepted read,
                    # and a flattened one only by a pair.
                    better = rejected or (
                        retry_decision.accepted and ("/" in retry.text or not pair_lost)
                    )
                    if partial:
                        # Only by lines that hold what was read or words: a
                        # neighbour's glyph clipped by the box ("a" over
                        # "0.76") is no line of the callout.
                        digits = re.sub(r"\D", "", candidate.text)
                        better = retry_decision.accepted and all(
                            digits in re.sub(r"\D", "", line) or len(_NOTE_WORD.findall(line)) >= 2
                            for line in texts
                        ) and digits in re.sub(r"\D", "", retry.text)
                    # An unsure read where the box holds more lines or a
                    # stacked pair is a fragment of them ("Ø8" at 0.36):
                    # checked by a person, with what the lines read.
                    fragment = unsure and (lines["lines"] >= 2 or lines["stacked"])
                    # The box holds several lines and none of them holds what
                    # the single read found: that read was the lines squashed
                    # into noise (81810200044: "73", given a Ø, for "Ø110"
                    # over two lines of words). A clipped neighbour ("a" over
                    # "0.76") still leaves the value in one of the lines.
                    read_digits = re.sub(r"\D", "", candidate.text)
                    unsupported = (
                        partial
                        and not better
                        and lines["lines"] >= 2
                        and bool(read_digits)
                        and not any(read_digits in re.sub(r"\D", "", line) for line in texts)
                    )
                    fragment = fragment or unsupported
                    if better or fragment:
                        decision = retry_decision if better else PageValueFilterDecision(
                            accepted=False,
                            rule_name="unsure_fragment",
                            reason="An unsure read of part of a callout printed over lines",
                        )
                        candidate = candidates[-1] = retry
                        confidence = lines["confidence"]
                        read = {**read, "text": retry.text, "confidence": confidence}
                    else:
                        texts = []
                # A value printed with words ("※10 +0.1/0 (#4422キー溝)") is
                # published whole as read; its value, without the words, the
                # inspection mark or the JIS count, is what gets labelled.
                annotated = (
                    split_annotated_value(candidate.text, texts)
                    if decision.rule_name == "annotated_engineering_value"
                    else None
                )
                # Still one deviation where a stacked pair was read flat
                # ("※R7.57-0.05" for "0" over "-0.05"): the words passed, the
                # value may not have.
                still_flat = fused and "/" not in candidate.text
                if annotated is not None and (
                    still_flat or confidence < ANNOTATED_MIN_CONFIDENCE
                ):
                    decision = PageValueFilterDecision(
                        accepted=False,
                        rule_name="unsure_annotated_value",
                        reason="An annotated value read too unsurely, or as a flattened pair, to publish unchecked",
                    )
                if revealed and not (decision.accepted and confidence >= REVEALED_MIN_READ):
                    decision = PageValueFilterDecision(
                        accepted=False,
                        rule_name="unsure_revealed",
                        reason="A box found only with every other box whited out, not read surely as a value",
                    )
                if revealed and decision.accepted and _revealed_residue(
                    candidate.text, detection.bbox(), candidate_outcomes
                ):
                    decision = PageValueFilterDecision(
                        accepted=False,
                        rule_name="revealed_residue",
                        reason="Part of an overlapping callout's read, left at the edge of its whited-out box",
                    )
                text = candidate.text.strip()
                state, reason = _state(text, decision)
                # Published as the gate judged it: the ends of a dimension line
                # the box cut through read as dashes ("1.79-", "R0.1—") and the
                # gate weighed the value without them. The raw read is kept.
                if state == "eligible":
                    text = normalize_page_value_text(text)
                rule_counts[decision.rule_name] = rule_counts.get(decision.rule_name, 0) + 1
                if state == "review" and decision.rule_name == "no_numeric_component":
                    text = ""
                symbols = read.get("symbols_detected")
                feature = classify_feature(
                    annotated.bare if annotated is not None else text,
                    symbols=symbols if isinstance(symbols, dict) else None,
                )
                region = {
                    "candidate_id": f"Y{len(candidates):04d}",
                    "bbox": detection.bbox(),
                    "text": text,
                    "confidence": confidence,
                    "type": read.get("type"),
                    "category": feature.category,
                    "subtype": feature.subtype,
                    "label": feature.label,
                    "orientation": "vertical" if abs(detection.angle) > 45.0 else "horizontal",
                    "rotation": 0 if detection.upright else detection.angle,
                    "needs_review": state == "review",
                    "recognized": bool(text),
                    "agreement": read.get("agreement", 0.0),
                    "engine": f"callout-detector+{read.get('engine', 'paddleocr')}",
                    "symbols_detected": symbols,
                    "detector_class": detection.class_name,
                    "detector_score": round(detection.score, 3),
                    "page_filter_rule": decision.rule_name,
                    "page_filter_reason": decision.reason,
                    "review_reason": reason if state == "review" else "",
                }
                if annotated is not None:
                    region.update(annotated.fields())
                if not detection.upright:
                    region["oriented_box"] = detection.oriented_box()
                if state == "eligible":
                    regions.append(region)
                elif state == "review":
                    review_candidates.append(region)
                candidate_outcomes.append(
                    {
                        "candidate_id": region["candidate_id"],
                        "bbox": dict(region["bbox"]),
                        "polygon": [list(point) for point in detection.corners()],
                        "state": state,
                        "text": text,
                        "raw_text": str(read.get("raw_ocr") or read.get("text") or ""),
                        "confidence": region["confidence"],
                        "recognized": region["recognized"],
                        "reason": reason,
                        "rule": decision.rule_name,
                        "type": region["type"],
                        "category": region["category"],
                        "subtype": region["subtype"],
                        "label": region["label"],
                        "orientation": region["orientation"],
                        "rotation": float(region["rotation"]),
                        "oriented_box": region.get("oriented_box"),
                    }
                )
            report(
                stage="recognizing",
                message=f"Read {len(candidates)} of {total} detected callouts",
                percent=20 + int(50 * len(candidates) / max(total, 1)),
                completed=len(candidates),
                total=total,
                candidate_count=len(regions),
                operation_label="Callout recognition",
                partial_result=snapshot(),
            )

    try:
        read_values(found)
        dump_reads("page_reads", 0)
    except BaseException:
        # A cancelled or failed scan stops the zoomed views still to come.
        zoom_stop.set()
        if zoom_pool is not None:
            zoom_pool.shutdown(wait=False, cancel_futures=True)
        raise
    if pending_zoom is not None:
        report(
            stage="detecting",
            message="Looking closer at the drawing views",
            percent=70,
            completed=len(candidates),
            total=total,
            operation_label="Zoomed callout detection",
        )
        try:
            zoomed = pending_zoom.result()
        except Exception:  # noqa: BLE001 - the page pass already has its boxes
            zoomed = []
        finally:
            zoom_pool.shutdown()
        # Only what the page missed: swapped for the page's boxes, the
        # zoomed ones lost as many Docs values as they found. The zoomed pass
        # returns near-twins of its own boxes (crankcase 0.5355 four times),
        # and views overlap, so each one kept also blocks the rest.
        added = []
        for p in sorted(zoomed, key=lambda d: -d.score):
            box = p.bbox()
            if not any(_centre_inside(box, other) or _centre_inside(other, box) for other in page_boxes):
                page_boxes.append(box)
                added.append((p.scaled(1 / to_page), p))
        if dump.active:
            for index, view in enumerate(zoom_trace):
                dump.boxes(
                    f"zoom_view_{index + 1:02d}",
                    view["render"],
                    scan_debug.detections(view["found"]),
                    data={"scope": view["scope"], "region": view["region"], "zoom": view["zoom"],
                          "boxes": scan_debug.detections(view["found"])},
                )
            kept = {id(p) for _, p in added}
            dump.boxes(
                "zoom_merged",
                image,
                [{"bbox": v["region"], "label": f"view {i + 1}"} for i, v in enumerate(zoom_trace)]
                + scan_debug.detections([p for p in zoomed if id(p) in kept], "eligible")
                + scan_debug.detections([p for p in zoomed if id(p) not in kept], "dropped"),
            )
        reads_from = len(candidate_outcomes)
        added = prepared(added)
        found += added
        read_values(added)
        dump_reads("zoom_reads", reads_from)

    # The page again with every box found so far, zoomed ones included,
    # hidden: a callout crowded by its boxed neighbours can surface once they
    # are gone (crankcase 0.29 beside a zoomed 0.36).
    try:
        hidden = _hidden_detections(detail, [d for d, _ in found], hidden_trace if dump.active else None)
    except Exception:  # noqa: BLE001 - the earlier passes already have their boxes
        hidden = []
    revealed = []
    for d in hidden:
        p = d.scaled(to_page)
        box = p.bbox()
        # Ink left at a whited-out box's edge is that value again: crankcase
        # 2.064 beside its page read "2064" shares half the narrower box,
        # while 0.29 only touches 0.36.
        if not any(_shared_fraction(box, other) > 0.25 for other in page_boxes):
            page_boxes.append(box)
            revealed.append((d, p))
    if dump.active and hidden_trace:
        kept = {id(d) for d, _ in revealed}
        dump.boxes(
            "hidden_page",
            hidden_trace[0],
            scan_debug.detections([d for d in hidden if id(d) in kept], "eligible")
            + scan_debug.detections([d for d in hidden if id(d) not in kept], "dropped"),
        )
    reads_from = len(candidate_outcomes)
    revealed = prepared(revealed)
    found += revealed
    read_values(revealed, revealed=True)
    dump_reads("hidden_reads", reads_from)

    report(
        stage="notes",
        message=f"Reading {len(note_boxes)} detected notes",
        percent=80,
        completed=0,
        total=1,
        operation_label="Drawing note OCR",
    )
    page_area = float(image.width) * float(image.height)
    for detail_box, _ in note_boxes:
        notes_region = _read_note(
            pipeline, detail, detail_box, to_page, [page.bbox() for _, page in found]
        )
        if notes_region is None or not _inside_border(notes_region["bbox"], page_layout.border):
            continue
        box = notes_region["bbox"]
        if box["width"] * box["height"] <= NOTES_MAX_PAGE_FRACTION * page_area:
            regions = [r for r in regions if not _centre_inside(r["bbox"], box)]
            review_candidates = [r for r in review_candidates if not _centre_inside(r["bbox"], box)]
        regions.append(notes_region)
    notes_pending = False
    dump.boxes(
        "notes",
        image,
        [{"bbox": p.bbox(), "label": "note box"} for _, p in note_boxes]
        + [{**r, "state": "eligible"} for r in regions if r.get("category") == "General Note"],
    )

    if read_frames:
        from gdt_pipeline import (
            absorb_frames,
            attach_adjacent_text,
            drop_frames_inside_text,
            drop_unread_empty_frames,
        )

        report(
            stage="gdt",
            message="Reading feature control frames",
            percent=90,
            completed=0,
            total=1,
            operation_label="Feature control frames",
        )
        frames = [
            frame
            for frame in pipeline._frame_regions(image, boxes=frame_boxes)
            if _inside_border(frame["bbox"], page_layout.border)
            and (scope_bbox is None or bbox_intersects_scope(frame["bbox"], scope_bbox))
        ]
        found_frames = frames
        frames = drop_frames_inside_text(frames, [o["bbox"] for o in candidate_outcomes])
        frames = drop_unread_empty_frames(frames, [o["bbox"] for o in candidate_outcomes])
        if dump.active:
            kept = {id(f) for f in frames}
            dump.boxes(
                "gdt_frames",
                image,
                [{"bbox": b, "label": "search"} for b, _ in frame_boxes]
                + [{**f, "state": "frame" if id(f) in kept else "dropped"} for f in found_frames],
            )
        if frames and vlm_reader.enabled():  # VLM experiment
            vlm_reader.read_frames(detail, frames, 1 / to_page)
        if frames:
            attach_adjacent_text(
                frames,
                [(o["text"], o["bbox"]) for o in candidate_outcomes if o["text"]],
            )
            regions, review_candidates, _delta = absorb_frames(regions, review_candidates, frames)

    result = snapshot()
    if dump.active:
        dump.boxes(
            "final",
            image,
            scan_debug.outcomes(
                [{**r, "state": "eligible"} for r in result["regions"]]
                + [{**r, "state": "review"} for r in result["review_candidates"]]
            ),
            data=result,
        )
        logger.info("scan debug dump written to %s", dump.finalize())
    report(
        stage="finalizing",
        message=(
            f"Prepared {result['eligible_count']} balloons from {result['detected_count']} "
            f"detected: {result['excluded_count']} excluded, {result['review_count']} review"
        ),
        percent=99,
        completed=result["detected_count"],
        total=result["detected_count"],
        candidate_count=result["eligible_count"],
        operation_label=f"{scope_kind.title()} scan complete",
    )
    return result
