"""
Read a drawing's callouts from the PDF's own text layer.

A vector PDF already carries every value as text, with exact digits and exact
glyph boxes, so reading it is both perfectly accurate and about three orders
of magnitude faster than OCR (5 ms against 30 s on the one sample drawing that
has a text layer). It is an accelerator, not a replacement: five of the six
sample drawings are raster scans with no fonts and no text at all, and those
still need the OCR route.

Two things make a CAD text layer different from ordinary document text:

* **Symbol fonts.** A diameter is not "Ø" in the file. AutoCAD writes it with
  its ``AIGDT`` symbol font, where the glyph code is the letter ``P`` (and
  ``B`` is ±). The same letters appear in the ordinary fonts on the same page,
  so the substitution has to be keyed on the font or the part name ``PUNCH``
  becomes ``ØUNCH``.
* **Rotation, and callouts split across text objects.** A sheet carries text
  at several angles at once, and one callout arrives as several runs: ``70
  ±0.2`` comes through as ``7``, ``0`` and ``±0.2``. Runs are therefore
  grouped per angle, in a frame where that angle's text reads horizontally.
"""

from __future__ import annotations

import ctypes
import math
import re
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Iterable

import pypdfium2.raw as pdfium_raw

from pdfium_runtime import open_pdf_page, render_pdf_page
from run_report import step

# CAD symbol fonts: their glyph codes are letters, so they are only remapped
# for text actually drawn in one of them.
SYMBOL_FONTS = frozenset({"AIGDT", "GDT", "AMGDT", "ISOGDT"})
SYMBOL_GLYPHS = {"P": "Ø", "B": "±", "n": "Ø"}

# A text font whose 0x80-0x9f codes carry the CAD encoding rather than
# Windows-1252. Those code points are C1 control characters in Unicode, so
# text containing them is already meaningless; mapping the ones we have seen
# is safe and leaves anything else untouched.
# ``0x91`` is the diameter: AutoCAD's "%%c" written in a text font rather
# than in AIGDT, which left "Ø37.5 +0.2" published as a value opening with a
# control character. ``0x93`` is the plus-minus ("%%p"): pdfium can return
# no text for it, so ``_page_chars`` recovers it from the Unicode code point.
CONTROL_GLYPHS = {"\x83": "°", "\x91": "Ø", "\x93": "±"}

# Some CAD exports shift into a symbol set for one character:
# ``\x01#\x02`` is ± and ``\x01$\x02`` is °.
SHIFTED_GLYPHS = {"#": "±", "$": "°"}

# Special-characteristic marks can precede a measurable value. They remain
# visible to the user, but are ignored while classifying the value itself.
CHARACTERISTIC_MARKS = "*●•"
_MISMAPPED_BULLET_RE = re.compile(r"ł(?=\s*[Ø⌀(\d]|\s*$)")
_LEADING_MARK_RE = re.compile(rf"[{re.escape(CHARACTERISTIC_MARKS)}]\s*(?=[Ø⌀(\dR])")

# Fonts used by "searchable scan" tools to hide OCR text behind the image.
# That text IS OCR output, and worse than our own, so a page carrying it is
# treated as having no usable text layer.
OCR_LAYER_FONTS = frozenset({"GlyphLessFont"})


@dataclass(frozen=True)
class TextRun:
    """
    One run of text from the PDF, in page-render pixels.

    ``lx``/``ly``/``lw``/``lh`` are the same box in the frame where this run's
    own angle reads horizontally. Grouping happens there, because a sheet
    carries several angles at once and the axis-aligned boxes of vertical text
    run straight through the horizontal callouts.
    """

    text: str
    x: float
    y: float
    width: float
    height: float
    angle: float
    font: str
    lx: float
    ly: float
    lw: float
    lh: float
    #: The font's own size in page-render pixels. The levelled height above
    #: is derived from an axis-aligned box, which is inflated for text at a
    #: diagonal; the font size is exact at any angle, so it is what decides
    #: which runs share a line and which run is the value a stack qualifies.
    size: float


def _decode_symbols(char: str, font: str) -> str:
    # An embedded subset is named "ADSINV+AIGDT": the six-letter tag before
    # the "+" is per file, the face after it is what the glyph codes follow.
    if font.rpartition("+")[2] in SYMBOL_FONTS:
        # Symbol fonts may also map their codes into the private-use block
        # at U+F000: "\uf06e" is the "n" (Ø).
        if len(char) == 1 and 0xF020 <= ord(char) <= 0xF0FF:
            char = chr(ord(char) - 0xF000)
        return SYMBOL_GLYPHS.get(char, char)
    return CONTROL_GLYPHS.get(char, char)


def _decode_bullets(text: str) -> str:
    return _MISMAPPED_BULLET_RE.sub("●", text)


def without_marks(text: str) -> str:
    """Return callout text without a leading characteristic mark."""
    return _LEADING_MARK_RE.sub("", text or "")


def _page_chars(text_page: Any, count: int) -> list[str | None]:
    """Read page characters, recovering CAD control and shifted glyphs."""
    chars: list[str | None] = []
    for index in range(count):
        char = text_page.get_text_range(index, 1)
        if not char:
            code = pdfium_raw.FPDFText_GetUnicode(text_page.raw, index)
            if 0x80 <= code <= 0x9F:
                char = chr(code)
        chars.append(char)
    for index in range(count - 2):
        if (
            chars[index] == "\x01"
            and chars[index + 1] in SHIFTED_GLYPHS
            and pdfium_raw.FPDFText_GetUnicode(text_page.raw, index + 2) == 0x02
        ):
            chars[index] = None
            chars[index + 1] = SHIFTED_GLYPHS[chars[index + 1]]
            chars[index + 2] = None
    return chars


# Sub-pixel precision for FPDF_PageToDevice, which only returns integers:
# the transform is evaluated on a device this many times larger.
_DEVICE_OVERSAMPLE = 16


def page_to_render(page: Any, scale: float):
    """
    Map PDF user-space points to the pixels of ``page.render(scale=scale)``.

    Not ``y = page_height - top``: that is only right for a page whose
    CropBox starts at the origin and which has no /Rotate. A CropBox offset
    or a MediaBox below zero shifted every box off its ink, the lower ones
    right off the page, where the client drops them; a rotated page put
    every box in the unrotated frame. pdfium's own page-to-device transform
    is the one ``render`` uses, so the two cannot disagree.
    """
    width = int(round(page.get_width() * scale * _DEVICE_OVERSAMPLE))
    height = int(round(page.get_height() * scale * _DEVICE_OVERSAMPLE))
    device_x, device_y = ctypes.c_int(), ctypes.c_int()

    def to_render(x: float, y: float) -> tuple[float, float]:
        pdfium_raw.FPDF_PageToDevice(
            page.raw, 0, 0, width, height, 0, x, y,
            ctypes.byref(device_x), ctypes.byref(device_y),
        )
        return device_x.value / _DEVICE_OVERSAMPLE, device_y.value / _DEVICE_OVERSAMPLE

    return to_render


def page_text_runs(
    pdf: Any,
    page_index: int = 0,
    *,
    dpi: float = 250.0,
) -> tuple[list[TextRun], tuple[int, int], set[str]]:
    """
    Every text run on one page, in the pixels of a ``dpi`` render.

    ``pdf`` is a path, bytes, or an open :class:`pypdfium2.PdfDocument`. A run
    ends at a line break in the text layer or wherever the text changes angle.
    Returns ``(runs, (width, height), fonts)``. Boxes and angles are in the
    rendered page, so CropBox offsets and /Rotate are already applied.
    """
    with open_pdf_page(pdf, page_index) as page:
        with closing(page.get_textpage()) as text_page:
            return _extract_text_runs(page, text_page, dpi)


def _extract_text_runs(
    page: Any, text_page: Any, dpi: float
) -> tuple[list[TextRun], tuple[int, int], set[str]]:
    count = text_page.count_chars()
    scale = dpi / 72.0
    size = (int(page.get_width() * scale), int(page.get_height() * scale))
    if count == 0:
        return [], size, set()

    to_render = page_to_render(page, scale)
    name_buffer = ctypes.create_string_buffer(256)
    fonts: set[str] = set()
    runs: list[TextRun] = []
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        if current["text"].strip():
            theta = math.radians(current["angle"])
            x, y = current["x0"], current["y0"]
            width = current["x1"] - x
            height = current["y1"] - y
            if _off_axis(current["angle"]):
                # Use the union of the glyph-level boxes. Levelling a rotated
                # run's axis-aligned hull inflates its height a second time.
                lx, ly = current["lx"], current["ly"]
                lw, lh = current["lx1"] - lx, current["ly1"] - ly
            else:
                lx, ly, lw, lh = _level_box(x, y, width, height, theta)
            runs.append(
                TextRun(
                    text=_decode_bullets(current["text"].strip()),
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    angle=current["angle"],
                    font=current["font"],
                    lx=lx,
                    ly=ly,
                    lw=lw,
                    lh=lh,
                    size=current["size"],
                )
            )
        current = None

    chars = _page_chars(text_page, count)
    for index in range(count):
        char = chars[index]
        if char is None:
            continue
        if not char or char in "\r\n":
            flush()
            continue
        is_space = char.isspace()
        if is_space:
            # A space is kept exactly as it behaved before the device
            # transform. A producer that writes it with a box of exactly zero
            # height ended the run there (the overlap test below failed on
            # it), and the callout grouping is tuned to that: "Form.:" stays
            # apart from the larger "A4". A sliver of a box, as other
            # producers write, kept the run going and still widened it. The
            # transform rounds a sliver to nothing, so its overlap test gives
            # it back a hair of height. note_blocks restores the spaces
            # from the gaps wherever runs were split.
            _, space_bottom, _, space_top = text_page.get_charbox(index)
            if space_top - space_bottom <= 0.0:
                flush()
                continue
        flags = ctypes.c_int()
        written = pdfium_raw.FPDFText_GetFontInfo(
            text_page.raw, index, name_buffer, 256, ctypes.byref(flags)
        )
        font = (
            name_buffer.raw[: max(written - 1, 0)].decode("utf-8", "replace")
            if written
            else ""
        )
        fonts.add(font)
        char = _decode_symbols(char, font)
        left, bottom, right, top = text_page.get_charbox(index)
        page_angle = pdfium_raw.FPDFText_GetCharAngle(text_page.raw, index)
        corners = [to_render(px, py) for px, py in ((left, bottom), (right, bottom), (right, top), (left, top))]
        x0, y0 = min(c[0] for c in corners), min(c[1] for c in corners)
        x1, y1 = max(c[0] for c in corners), max(c[1] for c in corners)
        # pdfium measures the angle CLOCKWISE on the unrotated page (text
        # drawn running up the sheet reports 270). It is carried onto the
        # rendered page the same way, so a /Rotate 90 sheet reports its
        # upright text at 90, as pdfium would for text drawn running down an
        # unrotated one.
        ax, ay = to_render(left, bottom)
        bx, by = to_render(
            left + 1000.0 * math.cos(page_angle), bottom - 1000.0 * math.sin(page_angle)
        )
        angle = round(math.degrees(math.atan2(by - ay, bx - ax)) % 360.0, 1)
        if angle >= 359.95:
            angle = 0.0
        font_size = pdfium_raw.FPDFText_GetFontSize(text_page.raw, index) * scale
        lx, ly, lw, lh = _level_glyph(
            x0, y0, x1 - x0, y1 - y0, angle, font_size
        )

        if current is not None:
            broken = abs(angle - current["angle"]) > 1.0
            if not broken:
                # One text object can hold two separate labels with a wide
                # space between them ("SHARP" ... "po"), and joining those
                # gives a run that reaches across a callout it has nothing to
                # do with. A gap wider than a character ends the run.
                line = max(current["lh"], lh, 1.0)
                if lx - current["lx1"] > 1.2 * line:
                    broken = True
                else:
                    # Same line of text, tested by overlap rather than by the
                    # distance between top edges: a decimal point is a tiny
                    # box sitting at the baseline, and comparing edges tears
                    # it off its own number.
                    # A sliver space sits exactly on the baseline; rounded to
                    # device pixels it can land a hair below the run's bottom
                    # edge, so it is tested as a half-pixel band around itself.
                    test_y = ly - 0.25 if is_space else ly
                    test_h = max(lh, 0.5) if is_space else lh
                    overlap = min(current["ly1"], test_y + test_h) - max(current["ly"], test_y)
                    if overlap <= 0:
                        broken = True
            if broken:
                flush()

        if current is None:
            current = {
                "text": char,
                "angle": angle,
                "font": font,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "lx": lx,
                "ly": ly,
                "lx1": lx + lw,
                "ly1": ly + lh,
                "lh": lh,
                "size": font_size,
            }
        else:
            current["text"] += char
            current["x0"] = min(current["x0"], x0)
            current["y0"] = min(current["y0"], y0)
            current["x1"] = max(current["x1"], x1)
            current["y1"] = max(current["y1"], y1)
            current["lx1"] = max(current["lx1"], lx + lw)
            current["ly"] = min(current["ly"], ly)
            current["ly1"] = max(current["ly1"], ly + lh)
            current["lh"] = max(current["lh"], lh)
            current["size"] = max(current["size"], font_size)
    flush()

    return runs, size, fonts


# A drawing whose picture is one big raster cannot have its dimensions in the
# text layer, whatever text sits on top of it. Measured over the sample
# drawings: a scan's image covers 0.91 to 1.00 of the page, while a vector
# drawing's largest image is a logo at 0.01 to 0.02.
RASTER_PAGE_COVERAGE = 0.6

# A slashed ring with both its holes, scored by phi_detector. Its own
# documentation puts a confirmed diameter at 0.8 or above.
PHI_TOPOLOGY_MIN = 0.8

# Breathing room around a callout's box, as a fraction of its line height. The
# glyph boxes are exact, so without this a balloon sits hard against the ink.
BOX_PADDING = 0.3

# How far two side-by-side runs' font sizes may differ and still be one callout.
#
# Runs are banded into lines by vertical overlap, measured against the SMALLER
# of the two heights on purpose: a decimal point is a tiny box at the baseline
# and has to stay with its number. The side effect is that a small run falling
# anywhere inside a tall run's vertical span lands in its band, so the 21pt
# view label "View I" took in the 12pt "+0.2" of the callout beside it and the
# whole group was then thrown away as prose. Size tells them apart: CAD sets a
# deviation at about three quarters of its value, so ratios up to about 1.25
# are still one callout and anything past this is two kinds of text.
#
# The test is between neighbours rather than over the band, because a band is
# a page-wide strip: its own size range is set by whatever else happens to sit
# at that height, which is usually nothing to do with the callout.
SAME_LINE_SIZE_RATIO = 1.4

# A deviation is a signed number and nothing else. An angular deviation can
# carry its degree or minute mark, for example ``+1°`` or ``30'``.
_DEVIATION_RE = re.compile(r"^[+\-\u2212\u00b1]?\s*\d*\.?\d+[\u00b0'\u2032]?$")

# Marks that make a number a measurement on their own.
_VALUE_MARKS = "\u00d8\u2300\u00f8\u03c6\u03a6\u00b0\u00b1\u2032\u2033'\""
_RADIUS_RE = re.compile(r"[Rr]\s*\d")
_BRACKET_RE = re.compile(r"[\[\](){}]")
_QUALIFIER_RE = re.compile(r"(MIN|MAX|REF|TYP|THK|DEEP)", re.I)
# A word, as opposed to the single letters of a datum or a feature control
# frame ("Ø0.5 A B C"), which belong to the callout they sit in.
_WORD_RE = re.compile(r"[A-Za-z]{3,}")
# A title block's general tolerance table states defaults for the sheet; its
# numeric fragments are not inspection values of their own.
_GENERAL_TOLERANCE_RE = re.compile(
    r"(?<![A-Za-z0-9])X*\.X+\b|±\s*NA\b"
    r"|(?<![A-Za-z])(?:ANG|ANGLES?|FRAC|FRACTIONS?|DECIMALS?)\b"
)
# A signed value standing entirely on its own: "+0.5", "-0.8".
_SIGNED_ALONE_RE = re.compile(r"^[+\-\u2212\u00b1]\s*\d+(?:[.,]\d+)?$")


def _is_prose(members: Iterable[TextRun]) -> bool:
    """Whether a group reads as a label rather than as part of a measurement."""
    return any(
        _WORD_RE.search(member.text) and not _QUALIFIER_RE.search(member.text)
        for member in members
    )


def _is_value_shaped(members: Iterable[TextRun]) -> bool:
    """
    Whether a group carries enough to be the value that a stack qualifies.

    A deviation stacks under something it measures. Two lone digits stacking
    is the numbering of a note list, where "2." sits above "3." in a column
    of its own, and the callout gate reads the pair as the dimension "2 3".
    """
    text = "".join(member.text for member in members)
    if any(mark in text for mark in _VALUE_MARKS) or _RADIUS_RE.search(text):
        return True
    return sum(character.isdigit() for character in text) >= 2


def _carries_its_own_value(members: Iterable[TextRun]) -> bool:
    """Whether a group is a whole value rather than only a deviation."""
    members = list(members)
    if all(_DEVIATION_RE.match(member.text.strip()) for member in members):
        return False
    text = without_marks("".join(member.text for member in members))
    return any(mark in text for mark in "Ø⌀°") or bool(_RADIUS_RE.search(text))


def is_callout(text: str) -> bool:
    """
    Whether one piece of exact text is a callout worth a balloon.

    The OCR routes use ``is_segment_worthy``, which throws away anything
    under three characters because a short OCR read is usually a fragment of
    a misread. Nothing here is misread, so that rule silently dropped real
    values: ``7.3``, ``3 MIN``, ``(25)``, ``0.2``, the ``21`` of an angle
    whose degree sign is drawn as geometry. What is left to exclude is prose
    and the lone digits a numbered note leaves behind.

    ``has_dimension_value`` carries one more rule of the same kind, and it is
    skipped here for the same reason: it drops a signed value standing alone
    as "a tolerance with nothing to apply it to". For an OCR read that is a
    sign left behind when the segmenter tore a value in half. In exact text
    it is the whole callout, and this drawing really does carry "+0.5" and
    "-0.5" by themselves against a step. They are published for review,
    because a deviation with nothing beside it is worth a second look.
    """
    from page_value_filters import SURFACE_FINISH_VALUE
    from segment_quality import has_dimension_value

    stripped = without_marks(text).strip()
    if _GENERAL_TOLERANCE_RE.search(stripped):
        return False
    # "N7" is one digit, but the grade letter says what it is: a roughness
    # requirement, not a note number.
    if SURFACE_FINISH_VALUE.fullmatch(stripped):
        return True
    if not has_dimension_value(stripped) and not _SIGNED_ALONE_RE.match(stripped):
        return False
    digits = sum(character.isdigit() for character in stripped)
    if digits == 0:
        return False
    if any(mark in stripped for mark in _VALUE_MARKS):
        return True
    if _RADIUS_RE.search(stripped) or _BRACKET_RE.search(stripped):
        return True
    if _QUALIFIER_RE.search(stripped) or "." in stripped:
        return True
    # A lone digit is a note's number or a datum, never a dimension.
    return digits >= 2


def _still_a_measurement(members: Iterable[TextRun], text: str) -> bool:
    """Keep an unfamiliar but clearly measurable value for user review."""
    if not any(character.isdigit() for character in text):
        return False
    if _GENERAL_TOLERANCE_RE.search(text):
        return False
    if _is_prose(members):
        return False
    return any(mark in text for mark in "Ø⌀±°") or bool(_RADIUS_RE.search(text))


def is_bare_number(text: str) -> bool:
    """
    Whether a callout carries no mark saying what it measures.

    On a drawing that writes Ø, ° and x as geometry rather than text, such a
    value has probably lost one, so it is published for the inspector to
    confirm rather than dropped or presented as certain.
    """
    stripped = without_marks(text).strip()
    # A lone deviation says how much, never of what. Whatever it qualifies is
    # drawn rather than written, so it always goes to the inspector.
    if _SIGNED_ALONE_RE.match(stripped):
        return True
    if any(mark in stripped for mark in _VALUE_MARKS):
        return False
    if _RADIUS_RE.search(stripped) or _QUALIFIER_RE.search(stripped):
        return False
    if _BRACKET_RE.search(stripped):
        return False
    return "." not in stripped


def page_raster_coverage(pdf: Any, page_index: int = 0) -> float:
    """The page fraction covered by its largest embedded image."""
    with open_pdf_page(pdf, page_index) as page:
        return _page_raster_coverage(page)


def _page_raster_coverage(page: Any) -> float:
    area = page.get_width() * page.get_height()
    if area <= 0:
        return 0.0
    largest = 0.0
    for obj in page.get_objects(max_depth=15):
        if obj.type != pdfium_raw.FPDF_PAGEOBJ_IMAGE:
            continue
        try:
            left, bottom, right, top = obj.get_bounds()
        except Exception:
            continue
        largest = max(largest, max(0.0, right - left) * max(0.0, top - bottom))
    return largest / area


def has_usable_text_layer(
    runs: Iterable[TextRun],
    fonts: Iterable[str],
    raster_coverage: float = 0.0,
) -> bool:
    """
    Whether this page's text can be trusted instead of reading the pixels.

    A page with no text at all is a scan. So are the two cases that would
    otherwise be worse than a scan, because they look like a text layer and
    are not: text hidden behind the image by a "make searchable" tool, which
    is somebody else's OCR, and a raster drawing carrying a few vector
    labels, whose dimensions are all in the picture. Both fall back to our
    own pipeline rather than publish a handful of values and call the sheet
    done.
    """
    if any(font in OCR_LAYER_FONTS for font in fonts):
        return False
    if raster_coverage >= RASTER_PAGE_COVERAGE:
        return False
    return any(run.text.strip() for run in runs)


def _level_box(
    x: float, y: float, width: float, height: float, theta: float
) -> tuple[float, float, float, float]:
    """One axis-aligned box mapped into the frame that levels ``theta``."""
    centre_x, centre_y = x + width / 2.0, y + height / 2.0
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    levelled_width = abs(cos_t) * width + abs(sin_t) * height
    levelled_height = abs(sin_t) * width + abs(cos_t) * height
    return (
        (centre_x * cos_t + centre_y * sin_t) - levelled_width / 2.0,
        (-centre_x * sin_t + centre_y * cos_t) - levelled_height / 2.0,
        levelled_width,
        levelled_height,
    )


OFF_AXIS_DEGREES = 3.0


def _off_axis(angle: float) -> bool:
    off = angle % 90.0
    return min(off, 90.0 - off) >= OFF_AXIS_DEGREES


def _level_glyph(
    x: float, y: float, width: float, height: float, angle: float, size: float
) -> tuple[float, float, float, float]:
    """Map one rotated glyph's own box into its levelled text frame."""
    if not _off_axis(angle):
        return _level_box(x, y, width, height, math.radians(angle))
    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    a, b = abs(cos_t), abs(sin_t)
    det = a * a - b * b
    if abs(det) > 0.25:
        glyph_w = (a * width - b * height) / det
        glyph_h = (a * height - b * width) / det
    else:
        glyph_h = min(0.73 * size, max(width, height) / max(a, b))
        glyph_w = (max(width, height) - min(a, b) * glyph_h) / max(a, b)
    glyph_w, glyph_h = max(glyph_w, 1.0), max(glyph_h, 1.0)
    centre_x, centre_y = x + width / 2.0, y + height / 2.0
    level_x = centre_x * cos_t + centre_y * sin_t
    level_y = -centre_x * sin_t + centre_y * cos_t
    return (
        level_x - glyph_w / 2.0,
        level_y - glyph_h / 2.0,
        glyph_w,
        glyph_h,
    )


def _unlevel(x: float, y: float, theta: float) -> tuple[float, float]:
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return x * cos_t - y * sin_t, x * sin_t + y * cos_t


def _comparable_sizes(left: TextRun, right: TextRun) -> bool:
    """Whether two neighbouring runs are set close enough in size to be one callout."""
    smaller = max(min(left.size, right.size), 0.1)
    return max(left.size, right.size) <= SAME_LINE_SIZE_RATIO * smaller


def _reading_order(members: list[TextRun]) -> list[TextRun]:
    """
    A callout's runs in the order a person reads them.

    Rows are decided by whether the boxes actually overlap, not by dividing
    the distance from the top by a line height: a bracket is half the height
    of the number it encloses, so quantising ``( 67.1 )`` by line put the
    brackets on a row of their own and read it as ``67.1()``.
    """
    if len(members) < 2:
        return list(members)
    # Compared against the SMALLEST text in the group, not the median: a
    # value with two deviations beside it is a group of three where the
    # median is already the value's own size, and it would never stand out.
    body = min(run.size for run in members)
    # A run printed larger than the rest is the value, and the smaller runs
    # are the deviations stacked beside it. It is read first however its box
    # happens to overlap theirs. CAD sets a deviation at about three quarters
    # of its value's size, so the real ratios are around 1.25; anything under
    # this is one line of text in one size.
    lead = [run for run in members if run.size > 1.15 * body]
    rest = [run for run in members if run not in lead]

    rows: list[list[TextRun]] = []
    for run in sorted(rest, key=lambda r: r.ly):
        for row in rows:
            top = min(r.ly for r in row)
            bottom = max(r.ly + r.lh for r in row)
            overlap = min(bottom, run.ly + run.lh) - max(top, run.ly)
            if overlap >= 0.4 * min(bottom - top, run.lh):
                row.append(run)
                break
        else:
            rows.append([run])
    rows.sort(key=lambda row: min(r.ly for r in row))
    small = [run for row in rows for run in sorted(row, key=lambda r: r.lx)]
    lead.sort(key=lambda r: r.lx)
    if len(lead) < 2 or not all(
        _DEVIATION_RE.match(run.text.strip()) or run.text.strip() in "+-−±"
        for run in small
    ):
        return lead + small
    # Keep each deviation immediately after the value it qualifies. Without
    # this, ``R0.3 +0.05 (34x)`` was reordered as ``R0.3 (34x) +0.05``.
    ordered: list[TextRun] = []
    for index, value in enumerate(lead):
        ordered.append(value)
        following = lead[index + 1].lx if index + 1 < len(lead) else math.inf
        ordered.extend(
            run
            for run in small
            if (index == 0 or run.lx >= value.lx) and run.lx < following
        )
    return ordered


_LIMIT_RE = re.compile(r"^\d*\.\d+")


def _stacked_limits(upper: TextRun, lower: TextRun, value_size: float) -> bool:
    """Whether two runs are a limit dimension's maximum over its minimum.

    Both are unsigned decimals set at the callout's full size, left-aligned
    one under the other, and the upper is the larger. The lower run may carry
    the callout's note after it (".498 (AS HEADED,").
    """

    top = _LIMIT_RE.match(upper.text.strip())
    bottom = _LIMIT_RE.match(lower.text.strip())
    if top is None or bottom is None or top.group() != upper.text.strip():
        return False
    return (
        upper.size >= 0.8 * value_size
        and lower.size >= 0.8 * value_size
        and lower.ly > upper.ly
        and abs(lower.lx - upper.lx) < upper.size
        and float(top.group()) > float(bottom.group())
    )


def _join_runs(ordered: list[TextRun], line: float) -> str:
    """
    Join a callout's runs, inserting a space only where the drawing has one.

    CAD can write one number as several runs — "70" arrives as "7" then "0" —
    so joining unconditionally with a space would rewrite the value.
    """
    value_size = max(run.size for run in ordered)
    text = ordered[0].text
    for previous, run in zip(ordered, ordered[1:]):
        same_line = abs(run.ly - previous.ly) < 0.5 * line
        gap = run.lx - (previous.lx + previous.lw)
        if same_line and gap < 0.25 * line:
            separator = ""
        elif not same_line and _stacked_limits(previous, run, value_size):
            # A maximum written over its minimum (".501" over ".498"), the
            # same "upper/lower" form a stacked deviation takes.
            separator = "/"
        elif (
            not same_line
            # Both are deviations rather than the value they qualify, which
            # is set larger: without this the value itself took the slash
            # and "21 +1 0" came out as "21/+1/0".
            and previous.size < value_size
            and run.size < value_size
            and _DEVIATION_RE.match(previous.text.strip())
            and _DEVIATION_RE.match(run.text.strip())
        ):
            # The upper and lower limits of one deviation, stacked. Written
            # as "+0.2/0", the same form the OCR route publishes.
            separator = "/"
        else:
            separator = " "
        text += separator + run.text
    return text


def group_runs(
    runs: list[TextRun],
    page_size: tuple[int, int],
) -> list[dict[str, Any]]:
    """
    Group runs into callouts, one angle at a time.

    Text at one angle never joins text at another: on a real sheet the
    vertical dimensions run right through the horizontal ones, and grouping
    their axis-aligned boxes together fuses callouts that never touch.

    Within an angle the boxes are exact, so the rule is plain geometry rather
    than the adaptive thresholds the OCR path needs: runs sharing a line join
    when the gap between them is under a character, and a line joins the line
    above when it sits directly under it, which is how a value and its
    stacked deviations arrive.
    """
    del page_size  # the levelled frame is self-describing
    out: list[dict[str, Any]] = []
    for angle in sorted({run.angle for run in runs}):
        here = [run for run in runs if run.angle == angle]
        heights = sorted(run.lh for run in here)
        line = max(heights[len(heights) // 2], 1.0)

        lines: list[list[TextRun]] = []
        for run in sorted(here, key=lambda r: (r.ly, r.lx)):
            placed = False
            for existing in lines:
                top = min(r.ly for r in existing)
                bottom = max(r.ly + r.lh for r in existing)
                overlap = min(bottom, run.ly + run.lh) - max(top, run.ly)
                if overlap >= 0.4 * min(bottom - top, run.lh):
                    existing.append(run)
                    placed = True
                    break
            if not placed:
                lines.append([run])

        groups: list[list[TextRun]] = []
        for members in lines:
            members.sort(key=lambda r: r.lx)
            run_group = [members[0]]
            for run in members[1:]:
                gap = run.lx - max(r.lx + r.lw for r in run_group)
                # A bracket is punctuation around a value, so it joins it
                # from further away than ordinary text would.
                bracket = _BRACKET_RE.fullmatch(run.text.strip()) or _BRACKET_RE.fullmatch(
                    run_group[-1].text.strip()
                )
                # Inside an open bracket a size change is the bracket's own
                # content: a fit's deviation is set half size, "10 H7 (+0.02)"
                # and "Ø50 h7 (-0.03)", and splitting it there left "10H7(",
                # "+0.02" and ")" as three callouts. Two limits stacked in
                # one bracket overlap each other and are not joined this way.
                opened = "".join(r.text for r in run_group)
                in_bracket = opened.count("(") > opened.count(")") and gap >= -0.2 * line
                if gap <= (3.0 if bracket else 1.2) * line and (
                    in_bracket or _comparable_sizes(run_group[-1], run)
                ):
                    run_group.append(run)
                else:
                    groups.append(run_group)
                    run_group = [run]
            groups.append(run_group)

        # A value and the deviations stacked BESIDE it are one callout too:
        # "Ø8 +0.2/0" and "21° +1°/0°" put a two-row column of smaller text
        # immediately to the right of the value, and neither row shares
        # enough of the value's own row to be banded with it.
        merged = True
        while merged:
            merged = False
            for i, value in enumerate(groups):
                v_size = max(r.size for r in value)
                v_x1 = max(r.lx + r.lw for r in value)
                v_top = min(r.ly for r in value)
                v_bottom = max(r.ly + r.lh for r in value)
                v_mid = (v_top + v_bottom) / 2.0
                for j, stack in enumerate(groups):
                    if i == j:
                        continue
                    if max(r.size for r in stack) >= 0.9 * v_size:
                        continue
                    if not all(_DEVIATION_RE.match(r.text.strip()) for r in stack):
                        continue
                    gap = min(r.lx for r in stack) - v_x1
                    if not -0.2 * line <= gap <= 2.0 * line:
                        continue
                    s_top = min(r.ly for r in stack)
                    s_bottom = max(r.ly + r.lh for r in stack)
                    if abs((s_top + s_bottom) / 2.0 - v_mid) > 1.2 * line:
                        continue
                    groups[i] = value + stack
                    groups.pop(j)
                    merged = True
                    break
                if merged:
                    break

        # A value and the deviations stacked under it are one callout: the
        # lower group sits within the upper one's width, a fraction of a line
        # below it.
        merged = True
        while merged:
            merged = False
            for i, upper in enumerate(groups):
                for j, lower in enumerate(groups):
                    if i == j:
                        continue
                    ux0 = min(r.lx for r in upper)
                    ux1 = max(r.lx + r.lw for r in upper)
                    uy1 = max(r.ly + r.lh for r in upper)
                    lx0 = min(r.lx for r in lower)
                    lx1 = max(r.lx + r.lw for r in lower)
                    ly0 = min(r.ly for r in lower)
                    # Unlike the merge above, this one has only geometry to go
                    # on, and a label printed under a callout stacks exactly
                    # like a deviation does. Absorbing one turned an exact
                    # value into prose that the callout gate then threw away
                    # whole: "2.8" over "Spline Run-off" and "(15.9)" over
                    # "Effective Spline Length" were both lost that way.
                    if _is_prose(lower) or _is_prose(upper):
                        continue
                    if not _is_value_shaped(upper):
                        continue
                    # Adjacent characteristic values often form a column
                    # (before/after pressing). Each already carries its own
                    # Ø/radius/angle and must remain a separate callout.
                    if (
                        _carries_its_own_value(upper)
                        and _carries_its_own_value(lower)
                        and max(r.size for r in lower)
                        >= 0.9 * max(r.size for r in upper)
                    ):
                        continue
                    # Rows of a deviation column can overlap slightly, and the
                    # line height here is a median over text of two sizes.
                    if not -0.3 * line <= ly0 - uy1 <= 0.7 * line:
                        continue
                    shared = min(ux1, lx1) - max(ux0, lx0)
                    if shared < 0.6 * min(ux1 - ux0, lx1 - lx0):
                        continue
                    groups[i] = upper + lower
                    groups.pop(j)
                    merged = True
                    break
                if merged:
                    break

        theta = math.radians(angle)
        for members in groups:
            ordered = _reading_order(members)
            pad = BOX_PADDING * max(r.size for r in ordered)
            x0 = min(r.lx for r in ordered) - pad
            y0 = min(r.ly for r in ordered) - pad
            x1 = max(r.lx + r.lw for r in ordered) + pad
            y1 = max(r.ly + r.lh for r in ordered) + pad
            corners = [
                _unlevel(x, y, theta)
                for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            ]
            out.append(
                {
                    "text": _join_runs(ordered, line),
                    "angle": angle,
                    "runs": ordered,
                    "corners": corners,
                    # Kept so a caller that finds a symbol drawn beside the
                    # text can grow the box over it.
                    "bounds": (x0, y0, x1, y1),
                }
            )
    return out


def _boxes_from_corners(
    corners: list[tuple[float, float]]
) -> tuple[dict[str, float], dict[str, float]]:
    """The axis-aligned hull and the tight rotated rectangle for one callout."""
    xs = [x for x, _ in corners]
    ys = [y for _, y in corners]
    bbox = {
        "x": round(min(xs), 1),
        "y": round(min(ys), 1),
        "width": round(max(xs) - min(xs), 1),
        "height": round(max(ys) - min(ys), 1),
    }
    (tlx, tly), (trx, try_), _, (blx, bly) = corners
    oriented = {
        "x": round(tlx, 1),
        "y": round(tly, 1),
        "width": round(math.hypot(trx - tlx, try_ - tly), 1),
        "height": round(math.hypot(blx - tlx, bly - tly), 1),
        "rotation": round(math.degrees(math.atan2(try_ - tly, trx - tlx)), 1),
    }
    return bbox, oriented


def _prefix_zone(
    page_image: Any, runs: list[TextRun], angle: float
) -> Any | None:
    """
    The strip of drawing immediately before a callout, read upright.

    Some CAD exports draw Ø and ° as geometry rather than text, so the text
    layer holds every digit exactly and no symbol at all. The digits are
    still worth far more than a scan; the symbol is recovered from the
    picture, in the one place it can be.
    """
    from PIL import Image

    if not runs:
        return None
    lead = min(runs, key=lambda r: r.lx)
    size = max(lead.size, 1.0)
    # A zone one and a half characters wide, ending where the value starts.
    x0, x1 = lead.lx - 1.6 * size, lead.lx - 0.05 * size
    y0, y1 = lead.ly - 0.25 * size, lead.ly + lead.lh + 0.25 * size
    theta = math.radians(angle)
    corners = [
        _unlevel(x, y, theta) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    left = int(min(x for x, _ in corners))
    top = int(min(y for _, y in corners))
    right = int(max(x for x, _ in corners))
    bottom = int(max(y for _, y in corners))
    if right - left < 8 or bottom - top < 8:
        return None
    crop = page_image.crop(
        (
            max(0, left),
            max(0, top),
            min(page_image.width, right),
            min(page_image.height, bottom),
        )
    )
    if crop.width < 8 or crop.height < 8:
        return None
    if abs(angle) < 1.0:
        return crop
    return crop.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")


def _render_page(pdf: Any, page_index: int, dpi: float) -> Any:
    with open_pdf_page(pdf, page_index) as page:
        return render_pdf_page(page, scale=dpi / 72.0)


# One digit and nothing else: a note number, a zone label, a flag's tag, or
# a dimension, which only the drawing around it can tell apart.
_LONE_DIGIT_RE = re.compile(r"\d")

#: A grid holding fewer text runs than this, or no word at all, is part of a
#: view, not a table: the raster detector also rules a hatched section or a
#: pair of boxed chamfers ("0.3±0.1×45°") as a grid, but every title block,
#: revision list and spec table in Docs holds dozens of runs and labels them.
TABLE_MIN_TEXT_RUNS = 3


def native_table_masks(page_image: Any, runs: list[TextRun]) -> list[dict[str, float]]:
    """
    Tables on a vector page, wherever they sit on the sheet.

    The ruled-grid detector the scan route uses finds them on the render; the
    text layer then vetoes a grid that holds almost no text, which is what
    the detector cannot see.
    """
    from page_layout import detect_table_masks

    masks: list[dict[str, float]] = []
    for box in detect_table_masks(page_image):
        inside = [
            run.text
            for run in runs
            if run.text.strip()
            and box.x <= run.x + run.width / 2 <= box.x1
            and box.y <= run.y + run.height / 2 <= box.y1
        ]
        if len(inside) >= TABLE_MIN_TEXT_RUNS and any(_WORD_RE.search(text) for text in inside):
            masks.append(box.to_dict())
    return masks


#: A table without vertical rules (an exported inspection report, a parts list
#: ruled only between rows) is invisible to the grid detector. Its text still
#: says it is a table: rows whose runs start at the same columns.
#: Four rows sharing three column starts never occurred in a drawing view.
TEXT_TABLE_MIN_ROWS = 4
TEXT_TABLE_MIN_COLUMNS = 3
#: Column starts agree within this share of the font size; a table's cells
#: measured within 0.15 of it, while text in a view starts wherever it fits.
TEXT_TABLE_COLUMN_TOLERANCE = 0.3
#: A column must start a cell in this share of a table's rows. Two
#: neighbouring rows of prose stored word by word (EM-213011's numbered notes)
#: share three starts by chance; a table's columns run its whole length.
TEXT_TABLE_COLUMN_PERSISTENCE = 0.75
#: Text further below the line above it than this many font sizes starts a
#: new block. Within a block, a wrapped or garbled cell may sit between two
#: rows of a table without splitting it.
TEXT_TABLE_MAX_ROW_GAP = 3.0


def _shared_columns(row: list[TextRun], other: list[TextRun]) -> int:
    tolerance = TEXT_TABLE_COLUMN_TOLERANCE * min(
        min(run.size for run in row), min(run.size for run in other)
    )
    return sum(
        1 for run in row if any(abs(run.x - cell.x) <= tolerance for cell in other)
    )


def _persistent_columns(rows: list[list[TextRun]]) -> list[float]:
    """The column starts that recur through a table's rows."""
    tolerance = TEXT_TABLE_COLUMN_TOLERANCE * min(run.size for row in rows for run in row)
    columns: list[float] = []
    for start in sorted(run.x for row in rows for run in row):
        if columns and start - columns[-1] <= tolerance:
            continue
        rows_with = sum(
            1 for row in rows if any(abs(run.x - start) <= tolerance for run in row)
        )
        if rows_with >= TEXT_TABLE_COLUMN_PERSISTENCE * len(rows):
            columns.append(start)
    return columns


def aligned_text_tables(runs: list[TextRun]) -> list[dict[str, float]]:
    """
    Tables found from the alignment of their text, ruled or not.

    Upright runs are grouped into rows by their centre line and rows into
    blocks of continuous text. Inside a block each row of at least
    ``TEXT_TABLE_MIN_COLUMNS`` runs joins the candidate table whose last row
    it shares that many column starts with, so a tall wrapped cell between
    two rows neither splits a table nor merges it with its neighbour. A
    candidate with ``TEXT_TABLE_MIN_ROWS`` rows, that many columns running
    through them, and a word among them, is a table.
    """
    level = sorted(
        (
            run
            for run in runs
            if run.text.strip()
            and (abs(run.angle) < 1.0 or abs(abs(run.angle) - 180.0) < 1.0)
        ),
        key=lambda run: run.y + run.height / 2,
    )
    rows: list[list[TextRun]] = []
    for run in level:
        centre = run.y + run.height / 2
        if rows:
            last = rows[-1]
            last_centre = sum(cell.y + cell.height / 2 for cell in last) / len(last)
            if abs(centre - last_centre) <= 0.5 * run.size:
                last.append(run)
                continue
        rows.append([run])

    blocks: list[list[list[TextRun]]] = []
    for row in rows:
        if blocks:
            previous = blocks[-1][-1]
            gap = min(run.y for run in row) - max(run.y + run.height for run in previous)
            if gap <= TEXT_TABLE_MAX_ROW_GAP * max(run.size for run in row):
                blocks[-1].append(row)
                continue
        blocks.append([row])

    tables: list[dict[str, float]] = []
    for block in blocks:
        candidates: list[list[list[TextRun]]] = []
        for row in block:
            if len(row) < TEXT_TABLE_MIN_COLUMNS:
                continue
            for candidate in reversed(candidates):
                if _shared_columns(row, candidate[-1]) >= TEXT_TABLE_MIN_COLUMNS:
                    candidate.append(row)
                    break
            else:
                candidates.append([row])
        for candidate in candidates:
            if len(candidate) < TEXT_TABLE_MIN_ROWS:
                continue
            cells = [run for row in candidate for run in row]
            if not any(_WORD_RE.search(run.text) for run in cells):
                continue
            columns = _persistent_columns(candidate)
            if len(columns) < TEXT_TABLE_MIN_COLUMNS:
                continue
            # The table starts at its first column. A view beside it shares
            # its lines (BS1801025's spline data sits level with a section),
            # and a callout of that view on a table row is not a cell.
            left = columns[0] - TEXT_TABLE_COLUMN_TOLERANCE * min(run.size for run in cells)
            cells = [run for run in cells if run.x >= left]
            x0 = min(run.x for run in cells)
            y0 = min(run.y for run in cells)
            x1 = max(run.x + run.width for run in cells)
            y1 = max(run.y + run.height for run in cells)
            tables.append({"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    return tables


def _title_line_boxes(runs: list[TextRun]) -> list[dict[str, Any]]:
    """
    Horizontal runs merged into the line boxes the title-field matcher expects.

    The text layer splits a label into words ("Drawing" "nr.:") where the OCR
    detector returned one box per line, and the matcher pairs whole labels
    with their values. Words merge while they share a line and sit within
    about a character height of each other; a wider gap is the next cell.
    """
    level = sorted(
        (run for run in runs if abs(run.angle) < 1.0 and run.text.strip()),
        # Left to right: a merge only ever extends a line rightward, so a word
        # seen before its left neighbour ("nr.:" ahead of "Drawing") would
        # never join it.
        key=lambda run: (run.x, run.y),
    )
    lines: list[dict[str, Any]] = []
    for run in level:
        for line in lines:
            top = max(line["y"], run.y)
            bottom = min(line["y"] + line["h"], run.y + run.height)
            shorter = max(min(line["h"], run.height), 1.0)
            taller = max(line["h"], run.height)
            gap = run.x - (line["x"] + line["w"])
            if (bottom - top) / shorter >= 0.5 and -0.2 * taller <= gap <= 0.8 * taller:
                right = max(line["x"] + line["w"], run.x + run.width)
                bottom = max(line["y"] + line["h"], run.y + run.height)
                line["text"] += " " + run.text.strip()
                line["y"] = min(line["y"], run.y)
                line["w"] = right - line["x"]
                line["h"] = bottom - line["y"]
                break
        else:
            lines.append(
                {
                    "text": run.text.strip(),
                    "x": run.x,
                    "y": run.y,
                    "w": run.width,
                    "h": run.height,
                    "conf": 1.0,
                }
            )
    return lines


def native_title_fields(
    pdf: Any,
    page_index: int,
    keywords: list[str],
    *,
    dpi: float = 250.0,
) -> list[dict[str, Any]] | None:
    """
    Read the configured title-block fields from the page's text layer, or
    None when the page has no usable text layer and must be OCR'd.

    The OCR route read the sheet corner twice over for 23-54 s and on vector
    sheets still misread it ("REVISIONS" split into REV "ISIONS"); the text
    is already here, exact, in milliseconds.
    """
    from title_fields import extract_title_fields

    runs, _size, fonts = page_text_runs(pdf, page_index, dpi=dpi)
    if not has_usable_text_layer(runs, fonts, page_raster_coverage(pdf, page_index)):
        return None
    return extract_title_fields(_title_line_boxes(runs), keywords)


def text_layer_regions(
    pdf: Any,
    page_index: int = 0,
    *,
    dpi: float = 250.0,
    recover_symbols: bool = True,
    read_frames: bool = True,
    read_marks: bool = True,
) -> dict[str, Any]:
    """
    Read one page's callouts from its text layer.

    Returns the same region shape the OCR routes publish, so the client maps
    and balloons them without knowing which route produced them. ``usable``
    is False when the page carries no text worth trusting, which is the
    signal to fall back to a scan.

    ``read_frames`` and ``read_marks`` (OCR of a bare number's drawn ×, ° or
    Ø) are the Paddle passes, seconds each; without them the read takes
    about a second and only leaves those numbers in review.
    """
    from dimension_compose import compose_engineering_dimension
    from feature_classifier import classify_feature
    from page_layout import detect_drawing_border
    from page_value_filters import candidate_is_in_table, is_sheet_frame_label
    from symbol_vision import DetectedSymbols

    with step("Read PDF text runs", "Extract every glyph run and font from the PDF text layer") as done:
        runs, size, fonts = page_text_runs(pdf, page_index, dpi=dpi)
        done.count(runs=len(runs), fonts=len(fonts))
    with step("Check text layer is usable", "Measure raster coverage and decide text layer vs OCR") as done:
        coverage = page_raster_coverage(pdf, page_index)
        usable = has_usable_text_layer(runs, fonts, coverage)
        done.count(usable=int(usable))
    if not usable:
        return {
            "usable": False,
            "page_size": size,
            "regions": [],
            "excluded": [],
            "fonts": sorted(fonts),
            "raster_coverage": round(coverage, 3),
        }

    regions: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    page_image: Any | None = None

    # Notes first, from every run on the page wherever it sits. They were
    # never published before: the callout grouping below keeps prose out of
    # balloons, so a note line was either excluded outright or, when it
    # carried a value ("BREAK ALL EDGES 0.2 MAX"), ballooned as a fragment.
    # The runs a note owns are taken out of the callout pool, so nothing
    # inside a paragraph is published twice.
    with step("Notes", "Rebuild note paragraphs from runs and take their runs out of the callout pool") as done:
        note_regions, text_blocks, consumed, page_image = _native_note_regions(
            pdf, page_index, runs, size, dpi, page_image, recover_with_ocr=recover_symbols
        )
        done.count(
            notes=len(note_regions),
            other_text_blocks=len(text_blocks),
            runs_consumed=len(consumed),
        )
    callout_runs = [run for index, run in enumerate(runs) if index not in consumed]

    if page_image is None:
        with step("Render page", "Rasterise the page for geometry checks"):
            page_image = _render_page(pdf, page_index, dpi)
    with step("Table masks", "Find tables and title blocks whose numbers are bookkeeping") as done:
        text_tables = aligned_text_tables(runs)
        table_masks = native_table_masks(page_image, runs) + text_tables
        done.count(ruled_tables=len(table_masks) - len(text_tables), text_tables=len(text_tables))
    # Boilerplate printed outside the drawing border is not a note on the
    # part, however much it reads like one.
    with step("Drawing border", "Find the drawing border so notes outside it are dropped") as done:
        border = detect_drawing_border(page_image)
        done.count(found=int(border is not None))
    for note in note_regions:
        # Only tables found from aligned text veto a note: a ruled grid is
        # also what a boxed notes block looks like.
        if candidate_is_in_table(note["bbox"], text_tables):
            excluded.append(
                {
                    "text": note.get("text", ""),
                    "bbox": note["bbox"],
                    "rule": "pdf_text_in_table",
                    "reason": "Native PDF text sits inside a table or title block",
                }
            )
        elif border is None or candidate_is_in_table(note["bbox"], [border.to_dict()]):
            regions.append(note)
        else:
            excluded.append(
                {
                    "text": note.get("text", ""),
                    "bbox": note["bbox"],
                    "rule": "pdf_text_outside_border",
                    "reason": "Native PDF text sits outside the drawing border",
                }
            )
    writes_marks = any(mark in run.text for run in runs for mark in "Ø⌀")

    with step("Classify callouts", "Gate each callout group: table, non-numeric, non-callout, review or value") as callouts:
        regions_before = len(regions)
        excluded_before = len(excluded)
        with step("Group runs into callouts", "Join neighbouring runs into whole engineering callouts") as done:
            groups = group_runs(callout_runs, size)
            done.count(callout_groups=len(groups))
        for group in groups:
            raw = group["text"]
            composed = compose_engineering_dimension(raw, None, DetectedSymbols())
            text = (composed.text or "").strip() or raw.strip()
            bbox, oriented = _boxes_from_corners(group["corners"])
            # Title blocks, revision lists and spec tables sit along any edge of
            # the sheet. Their numbers are bookkeeping, not inspection values.
            if candidate_is_in_table(bbox, table_masks):
                excluded.append(
                    {
                        "text": text,
                        "bbox": bbox,
                        "rule": "pdf_text_in_table",
                        "reason": "Native PDF text sits inside a table or title block",
                    }
                )
                continue
            if not any(character.isdigit() for character in text):
                excluded.append(
                    {
                        "text": text,
                        "bbox": bbox,
                        "rule": "pdf_text_no_numeric_value",
                        "reason": "Native PDF text contains no numeric inspection value",
                    }
                )
                continue
            # Recovery runs BEFORE the gate: a position tolerance reads "2 A B C"
            # until its Ø is found, and a lone digit does not earn a balloon.
            if recover_symbols and not any(mark in text for mark in "Ø⌀φ"):
                if page_image is None:
                    page_image = _render_page(pdf, page_index, dpi)
                zone = _prefix_zone(page_image, group["runs"], group["angle"])
                if zone is not None:
                    # The topology detector, which wants a slashed ring with its
                    # two holes, not merely round ink. The lighter prefix scorer
                    # was tried here and fires on arrowheads and on any "O" in
                    # the title block: it put a Ø on "Form.: A4" and on "2x R29.9".
                    from phi_detector import detect_phi_topology

                    with step("Ø recovery", "Look for a drawn Ø before a value whose text lacks one") as phi:
                        score, _details = detect_phi_topology(zone)
                        phi.count(found=int(score >= PHI_TOPOLOGY_MIN))
                    if score >= PHI_TOPOLOGY_MIN:
                        text = "Ø" + text
                        composed = compose_engineering_dimension(
                            text, None, DetectedSymbols(diameter=True)
                        )
                        text = (composed.text or "").strip() or text
                        # The balloon covers the symbol it just read, not only
                        # the digits that were in the text layer.
                        bx0, by0, bx1, by1 = group["bounds"]
                        lead_size = max(run.size for run in group["runs"])
                        theta = math.radians(group["angle"])
                        bbox, oriented = _boxes_from_corners(
                            [
                                _unlevel(x, y, theta)
                                for x, y in (
                                    (bx0 - 1.6 * lead_size, by0),
                                    (bx1, by0),
                                    (bx1, by1),
                                    (bx0 - 1.6 * lead_size, by1),
                                )
                            ]
                        )
            held_back = False
            if not is_callout(text) and not (
                _LONE_DIGIT_RE.fullmatch(text)
                and not is_sheet_frame_label(bbox, size, text)
                and _sits_on_dimension_line(page_image, group["bounds"], group["angle"])
            ):
                if not _still_a_measurement(group["runs"], text):
                    excluded.append(
                        {
                            "text": text,
                            "bbox": bbox,
                            "rule": "pdf_text_non_callout",
                            "reason": "Native PDF text does not match an engineering callout",
                        }
                    )
                    continue
                # Exact native text with an unfamiliar shape is safer in review
                # than silently discarded. It cannot be an OCR hallucination.
                held_back = True
            review = held_back or is_bare_number(text)
            if (
                review
                and not held_back
                and writes_marks
                and _sits_on_dimension_line(page_image, group["bounds"], group["angle"])
            ):
                # A bare number is suspect because the sheet may have drawn its
                # Ø as geometry. A sheet that writes Ø as text has not, so a
                # number on an arrowed dimension line is a plain linear value.
                review = False
            if review and not held_back and recover_symbols and read_marks:
                # A number with no mark has probably lost one the drawing drew
                # instead of writing: "1 × 45°" reaches the text layer as "1" and
                # "45" with nothing between them. Reading that ink recovers the
                # mark, and the exact digits still decide whether to believe it.
                if page_image is None:
                    page_image = _render_page(pdf, page_index, dpi)
                lead_size = max(run.size for run in group["runs"])
                crop = _levelled_crop(
                    page_image,
                    group["bounds"],
                    group["angle"],
                    pad_left=4.0 * lead_size,
                    pad_right=2.0 * lead_size,
                    pad_cross=0.4 * lead_size,
                )
                if crop is not None:
                    from ocr_pipeline import get_pipeline

                    with step("Drawn-mark OCR", "OCR a bare number's surroundings for drawn ×, ° or Ø") as mark:
                        result = get_pipeline().recognize(
                            crop,
                            compute_text_bbox=False,
                            max_paddle_predictions=1,
                            allow_prefix_ocr=False,
                        )
                        rescued = rescue_geometry_marks(
                            text, str(result.get("text") or "").strip()
                        )
                        mark.count(
                            rescued=int(
                                bool(rescued)
                                and float(result.get("confidence") or 0.0) >= 0.9
                            )
                        )
                    if rescued and float(result.get("confidence") or 0.0) >= 0.9:
                        # Room on the left only for a mark read before the
                        # value: "1×45°", not "21°+1°/0°".
                        lead_pad = 4.0 * lead_size if rescued[:1] != text[:1] else 0.0
                        text = rescued
                        review = False
                        bbox, oriented = _boxes_from_corners(
                            [
                                _unlevel(x, y, math.radians(group["angle"]))
                                # The recovered marks sit on both sides: the "×"
                                # before the value, the "°" after it.
                                for x, y in (
                                    (group["bounds"][0] - lead_pad, group["bounds"][1]),
                                    (group["bounds"][2] + 0.9 * lead_size, group["bounds"][1]),
                                    (group["bounds"][2] + 0.9 * lead_size, group["bounds"][3]),
                                    (group["bounds"][0] - lead_pad, group["bounds"][3]),
                                )
                            ]
                        )
            feature = classify_feature(text)
            kind = composed.kind
            if without_marks(text) != text:
                kind = compose_engineering_dimension(
                    without_marks(text), None, DetectedSymbols()
                ).kind
            upright = abs(group["angle"]) < 1.0 or abs(abs(group["angle"]) - 180.0) < 1.0
            region = {
                "bbox": bbox,
                "text": text,
                "confidence": 1.0,
                "type": kind,
                "category": feature.category,
                "subtype": feature.subtype,
                "label": feature.label,
                "orientation": "horizontal" if upright else "vertical",
                "rotation": 0 if upright else oriented["rotation"],
                "needs_review": review,
                "agreement": 1.0,
                "engine": "pdf-text-layer",
                "symbols_detected": None,
                "recognized": True,
            }
            if not upright:
                region["oriented_box"] = oriented
            regions.append(region)
        callouts.count(
            values=len(regions) - regions_before,
            excluded=len(excluded) - excluded_before,
            review=sum(1 for region in regions[regions_before:] if region["needs_review"]),
        )

    # Text, but not one dimension in it: the drawing's values are pixels the
    # text layer cannot see, a scan pasted under a vector sheet frame
    # (FEM-2212, 44% of the page, below RASTER_PAGE_COVERAGE) or dimensions
    # exported as outlined strokes (141109234247: 32 title-block glyphs).
    # Publishing the notes alone would call the sheet done with no values.
    if not any(region.get("category") != "General Note" for region in regions):
        return {
            "usable": False,
            "page_size": size,
            "regions": [],
            "excluded": [],
            "fonts": sorted(fonts),
            "raster_coverage": round(coverage, 3),
            "reason": "no_native_dimensions",
        }

    # Feature control frames. A frame's symbols and modifiers are drawn, not
    # written: the text layer of a profile frame "⌓ | 0.2 Ⓤ" holds only
    # "0.2", which was published as a plain linear dimension. Frames are found
    # on the rendered page and read the way a scan reads them, and absorb the
    # bare values inside them.
    if recover_symbols and read_frames:
        with step("GD&T frames", "Find feature control frames on a fine render and absorb values inside them") as done:
            before = len(regions)
            regions = _native_frames(pdf, page_index, runs, dpi, regions, text_blocks)
            done.count(regions_before=before, regions_after=len(regions))

    # A mixed page: vector text over an embedded picture that carries text of
    # its own (a pasted scan of a notes block, a raster title block). The
    # text layer cannot see inside the picture, so only those areas are read.
    if recover_symbols:
        with step("Embedded-picture notes", "OCR notes inside pictures that carry no native text") as done:
            image_notes = _image_area_notes(pdf, page_index, runs, dpi)
            done.count(notes=len(image_notes))
        regions.extend(image_notes)

    return {
        "usable": True,
        "page_size": size,
        "regions": regions,
        "excluded": excluded,
        "text_blocks": text_blocks,
        "fonts": sorted(fonts),
        "raster_coverage": round(coverage, 3),
    }


# Frames are read from a render at least this fine. A vector frame's rules and
# symbol outlines are hairlines; at the client's 108 dpi a frame is ~17px tall,
# below what the frame finder and the symbol templates resolve.
FRAME_DPI = 250.0


def _scale_boxes(value: Any, factor: float) -> Any:
    """Every {x, y, width, height} box inside a structure, scaled."""
    if isinstance(value, dict):
        if {"x", "y", "width", "height"} <= value.keys():
            return {
                **value,
                **{k: round(float(value[k]) * factor, 1) for k in ("x", "y", "width", "height")},
            }
        return {k: _scale_boxes(v, factor) for k, v in value.items()}
    if isinstance(value, list):
        return [_scale_boxes(v, factor) for v in value]
    return value


def _native_frames(
    pdf: Any,
    page_index: int,
    runs: list[TextRun],
    dpi: float,
    regions: list[dict[str, Any]],
    text_blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Feature control frames on a vector page, read from its render."""
    import gdt_pipeline
    from gdt_config import get_config

    if not get_config().enabled:
        return regions
    frame_dpi = max(dpi, FRAME_DPI)
    with step("Render for frames", "Rasterise the page at frame resolution"):
        image = _render_page(pdf, page_index, frame_dpi)
    from ocr_pipeline import get_pipeline

    pipeline = get_pipeline()

    def ocr_fn(crop: Any) -> tuple[str, float]:
        try:
            result = pipeline.recognize(
                crop,
                max_paddle_predictions=1,
                allow_prefix_ocr=False,
            )
            return str(result.get("text") or ""), float(result.get("confidence") or 0.0)
        except Exception:  # noqa: BLE001 - one unreadable cell
            return "", 0.0

    try:
        # The tiled pass already performs frame finding. A separate full-page
        # gate repeated the same morphology, and vector geometry needs no
        # deskew estimate.
        frames = gdt_pipeline.scan_regions(image, ocr_fn=ocr_fn, deskew=False)
    except Exception:  # noqa: BLE001 - the page's text is still worth having
        return regions
    if not frames:
        return regions
    factor = dpi / frame_dpi
    frames = [_scale_boxes(frame, factor) for frame in frames]
    for frame in frames:
        _reconcile_native_tolerance(frame, runs)
    gdt_pipeline.attach_adjacent_text(
        frames, [(block["text"], block["bbox"]) for block in text_blocks]
    )
    with step("Absorb frame values", "Replace bare values that sit inside a frame with the frame") as done:
        regions, _, _ = gdt_pipeline.absorb_frames(regions, [], frames)
        done.count(frames=len(frames))
    return regions


def _reconcile_native_tolerance(frame: dict[str, Any], runs: list[TextRun]) -> None:
    """
    Prefer the PDF's own digits for a frame's tolerance.

    The frame was read with OCR, but on a vector page its tolerance is also
    in the text layer, exactly. When the two disagree the text layer wins and
    the OCR reading is kept as a warning; symbols and modifiers, which have
    no text form, stay as the picture read them.
    """
    import fcf_parse

    parsed_frames = (frame.get("gdt") or {}).get("frames") or []
    if len(parsed_frames) != 1:
        return
    parsed = parsed_frames[0]
    compartments = parsed.get("compartments") or []
    if len(compartments) < 2:
        return
    cell = compartments[1].get("bounding_box") or {}
    if not cell:
        return
    inside = [
        run
        for run in runs
        if cell["x"] <= run.x + run.width / 2 <= cell["x"] + cell["width"]
        and cell["y"] <= run.y + run.height / 2 <= cell["y"] + cell["height"]
    ]
    if not inside:
        return
    # CAD writes one number as several runs ("Ø" "0.0" "2"): joined with
    # spaces it parsed as 0 and overwrote a correct OCR read of 0.02.
    heights = sorted(run.lh for run in inside)
    native = _join_runs(_reading_order(inside), max(heights[len(heights) // 2], 1.0)).strip()
    value = fcf_parse.parse_tolerance_compartment(native, 1.0)["value"] if native else None
    digits = re.search(r"\d*\.?\d+", native)
    tolerance = parsed.get("tolerance") or {}
    if value is None or digits is None:
        return
    ocr_value = tolerance.get("value")
    ocr_raw = str(tolerance.get("raw") or "")
    tolerance.update({"value": value, "state": "present", "confidence": 1.0, "raw": native})
    parsed["tolerance"] = tolerance
    frame["tolerance_source"] = "pdf-text-layer"
    if ocr_value is not None and float(ocr_value) != float(value):
        parsed.setdefault("warnings", []).append(
            f"tolerance read by OCR as {ocr_value:g}; the PDF text says {native!r}"
        )
    # The frame's text takes the PDF's digits too, also where OCR got the
    # value right but not its spelling ("Ø00.02"): the client lets a frame
    # take over a tolerance balloon only when its text contains that value.
    if ocr_raw and ocr_raw in frame["text"]:
        fixed = re.sub(r"\d*\.?\d+", digits.group(0), ocr_raw, count=1)
        frame["text"] = frame["text"].replace(ocr_raw, fixed, 1)
    elif ocr_value is not None and float(ocr_value) != float(value):
        frame["text"] = re.sub(
            rf"(?<![\d.]){re.escape(f'{float(ocr_value):g}')}(?![\d.])",
            digits.group(0),
            frame["text"],
            count=1,
        )


# An embedded picture smaller than this share of the page is a logo or a
# stamp, not a picture of text worth reading.
IMAGE_AREA_MIN_FRACTION = 0.02


def _clamped_box(box: dict[str, float], page_size: tuple[int, int]) -> dict[str, float]:
    """A box cut back to the page, so padding at an edge never leaves it."""
    x0 = max(0.0, box["x"])
    y0 = max(0.0, box["y"])
    x1 = min(float(page_size[0]), box["x"] + box["width"])
    y1 = min(float(page_size[1]), box["y"] + box["height"])
    return {
        "x": round(x0, 1),
        "y": round(y0, 1),
        "width": round(max(0.0, x1 - x0), 1),
        "height": round(max(0.0, y1 - y0), 1),
    }


def _ocr_line_text(page_image: Any, box: dict[str, float], angle: float, size: float) -> tuple[str, float]:
    """OCR one native line from the render, for text the PDF could not decode."""
    from note_blocks import level_box

    x0, y0, w, h = level_box(box["x"], box["y"], box["width"], box["height"], math.radians(angle))
    crop = _levelled_crop(
        page_image, (x0, y0, x0 + w, y0 + h), angle,
        pad_left=0.6 * size, pad_right=0.6 * size, pad_cross=0.4 * size,
    )
    if crop is None:
        return "", 0.0
    from ocr_pipeline import get_pipeline

    boxes = get_pipeline()._detect_regions_ocr(crop)
    boxes.sort(key=lambda b: b["x"])
    text = " ".join(str(b.get("text") or "").strip() for b in boxes).strip()
    confs = [float(b.get("conf") or 0.0) for b in boxes]
    return text, (sum(confs) / len(confs) if confs else 0.0)


def _native_note_regions(
    pdf: Any,
    page_index: int,
    runs: list[TextRun],
    size: tuple[int, int],
    dpi: float,
    page_image: Any | None,
    *,
    recover_with_ocr: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], Any | None]:
    """
    The page's notes, rebuilt from its runs, as General Note regions.

    Returns ``(regions, text_blocks, consumed_run_indices, page_image)``.
    ``text_blocks`` is every other paragraph (labels, table text, title-block
    fields, proprietary notices) with the reason it is not a note, so text
    that is not ballooned is still accounted for.
    """
    from note_blocks import (
        Fragment,
        TextBlock,
        block_lines_payload,
        normalized_note_text,
        note_blocks,
    )

    fragments = [
        Fragment(
            text=run.text, x=run.x, y=run.y, w=run.width, h=run.height,
            angle=run.angle, size=run.size, source="pdf-text", ref=index,
        )
        for index, run in enumerate(runs)
    ]
    regions: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    consumed: set[int] = set()
    for block in note_blocks(fragments):
        box = block.page_box(include_heading=False)
        if block.category != "note":
            # Text with no word in it is a callout, and the callout pass
            # below accounts for it; only prose is listed here.
            if not any(len(w) >= 3 for w in re.findall(r"[^\W\d_]+", block.text)):
                continue
            others.append(
                {
                    "text": "\n".join(line.text for line in block.all_lines),
                    "category": block.category,
                    "reason": block.reason,
                    "bbox": _clamped_box(box, size),
                }
            )
            continue
        lead = max(line.size for line in block.lines)
        pad = BOX_PADDING * lead
        padded = {
            "x": box["x"] - pad, "y": box["y"] - pad,
            "width": box["width"] + 2 * pad, "height": box["height"] + 2 * pad,
        }
        native_text = block.text
        text = normalized_note_text(block)
        provenance = [{"engine": "pdf-text-layer", "text": native_text, "confidence": 1.0}]
        review = False
        # Glyphs the font could not map to Unicode: the PDF says something is
        # there but not what. The picture says what, so each such line is
        # read back from the render; both readings are kept.
        if recover_with_ocr and any(f.suspect for f in block.fragments):
            if page_image is None:
                page_image = _render_page(pdf, page_index, dpi)
            fixed_lines = []
            for line in block.lines:
                if not any(f.suspect for f in line.fragments):
                    fixed_lines.append(line.text)
                    continue
                read, conf = _ocr_line_text(page_image, line.page_box(), line.angle, line.size)
                fixed_lines.append(read if read and conf >= 0.8 else line.text)
                review = review or not read or conf < 0.8
            for line, fixed in zip(block.lines, fixed_lines):
                line.text = fixed
            text = normalized_note_text(TextBlock(lines=block.lines))
            provenance.append({"engine": "paddleocr", "text": "\n".join(fixed_lines), "confidence": None})
        upright = abs(block.angle) < 1.0 or abs(block.angle - 180.0) < 1.0
        region = {
            "bbox": _clamped_box(padded, size),
            "text": text,
            "raw_text": native_text,
            "confidence": 1.0 if not review else 0.5,
            "type": "General Note",
            "category": "General Note",
            "subtype": None,
            "label": "General Notes",
            "orientation": "horizontal" if upright else "vertical",
            "rotation": 0 if upright else ((block.angle + 180.0) % 360.0) - 180.0,
            "needs_review": review,
            "agreement": 1.0,
            "engine": "pdf-text-layer",
            "symbols_detected": None,
            "recognized": True,
            "note_reason": block.reason,
            "heading": block.heading.text if block.heading else None,
            "lines": block_lines_payload(block),
            "provenance": provenance,
        }
        regions.append(region)
        consumed.update(f.ref for f in block.fragments)
    return regions, others, consumed, page_image


def page_image_boxes(pdf: Any, page_index: int, dpi: float) -> list[dict[str, float]]:
    """Every embedded picture's box, in the pixels of a ``dpi`` render."""
    with open_pdf_page(pdf, page_index) as page:
        return _page_image_boxes(page, dpi)


def _page_image_boxes(page: Any, dpi: float) -> list[dict[str, float]]:
    to_render = page_to_render(page, dpi / 72.0)
    boxes = []
    for obj in page.get_objects(max_depth=15):
        if obj.type != pdfium_raw.FPDF_PAGEOBJ_IMAGE:
            continue
        try:
            left, bottom, right, top = obj.get_bounds()
        except Exception:
            continue
        corners = [to_render(x, y) for x, y in ((left, bottom), (right, top))]
        x0, x1 = sorted(c[0] for c in corners)
        y0, y1 = sorted(c[1] for c in corners)
        boxes.append({"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    return boxes


def _image_area_notes(
    pdf: Any, page_index: int, runs: list[TextRun], dpi: float
) -> list[dict[str, Any]]:
    """OCR notes inside embedded pictures that hold no native text of their own."""
    scale = dpi / 72.0
    with open_pdf_page(pdf, page_index) as page:
        page_area = page.get_width() * scale * page.get_height() * scale
    candidates = []
    for box in page_image_boxes(pdf, page_index, dpi):
        if box["width"] * box["height"] < IMAGE_AREA_MIN_FRACTION * page_area:
            continue
        inside = any(
            box["x"] <= run.x + run.width / 2 <= box["x"] + box["width"]
            and box["y"] <= run.y + run.height / 2 <= box["y"] + box["height"]
            for run in runs
        )
        # Native text on top of the picture already says what it says.
        if not inside:
            candidates.append(box)
    if not candidates:
        return []

    from ocr_pipeline import get_pipeline

    page_image = _render_page(pdf, page_index, dpi)
    found: list[dict[str, Any]] = []
    for box in candidates:
        left, top = max(0, int(box["x"])), max(0, int(box["y"]))
        right = min(page_image.width, int(box["x"] + box["width"]))
        bottom = min(page_image.height, int(box["y"] + box["height"]))
        if right - left < 16 or bottom - top < 16:
            continue
        try:
            notes = get_pipeline()._notes_regions(page_image.crop((left, top, right, bottom)))
        except Exception:  # an unreadable picture must not cost the page its text
            continue
        for note in notes:
            note["bbox"] = {
                **note["bbox"],
                "x": round(note["bbox"]["x"] + left, 1),
                "y": round(note["bbox"]["y"] + top, 1),
            }
            for line in note.get("lines", []):
                line["bbox"] = {
                    **line["bbox"],
                    "x": round(line["bbox"]["x"] + left, 1),
                    "y": round(line["bbox"]["y"] + top, 1),
                }
            note["recognized"] = True
            note["provenance"] = [{"engine": "paddleocr", "text": note["text"], "confidence": note.get("confidence")}]
            found.append(note)
    return found


# What a rescued read must gain over the text layer's own: a mark the drawing
# wrote as geometry rather than as text.
_GEOMETRY_MARKS = "×x°Ø⌀±R"
# A nominal and its deviations, nothing else: "21+1/0", "22.9±1".
_DEVIATION_ANGLE_RE = re.compile(
    r"\d+(?:\.\d+)?(?:±\d+(?:\.\d+)?|[+-]\d+(?:\.\d+)?/[+-]?\d+(?:\.\d+)?)"
)


def _levelled_crop(
    page_image: Any,
    bounds: tuple[float, float, float, float],
    angle: float,
    pad_left: float,
    pad_right: float,
    pad_cross: float,
) -> Any | None:
    """A callout's neighbourhood, rotated so its own text reads upright."""
    from PIL import Image

    x0, y0, x1, y1 = bounds
    corners = [
        _unlevel(x, y, math.radians(angle))
        for x, y in (
            (x0 - pad_left, y0 - pad_cross),
            (x1 + pad_right, y0 - pad_cross),
            (x1 + pad_right, y1 + pad_cross),
            (x0 - pad_left, y1 + pad_cross),
        )
    ]
    left = max(0, int(min(x for x, _ in corners)))
    top = max(0, int(min(y for _, y in corners)))
    right = min(page_image.width, int(max(x for x, _ in corners)))
    bottom = min(page_image.height, int(max(y for _, y in corners)))
    if right - left < 10 or bottom - top < 10:
        return None
    crop = page_image.crop((left, top, right, bottom))
    if abs(angle) < 1.0:
        return crop
    return crop.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor="white")


def _arrowhead_on_run(
    ink: Any, row: int, start: int, stop: int, height: float
) -> bool:
    """
    Whether the horizontal line through ``row`` swells into an arrowhead.

    An arrowhead is a short stretch of the line that is several line widths
    thick, about as thick above the line as below it, and widest at one end.
    A glyph touching the line swells it on one side only; a crossing
    extension line or table rule is far thicker than an arrowhead; a circle
    or a triangle's corner is widest in the middle.
    """
    import numpy as np

    columns = ink[:, start:stop]
    above = np.zeros(stop - start, dtype=int)
    below = np.zeros(stop - start, dtype=int)
    for offset in range(stop - start):
        column = columns[:, offset]
        up = row
        while up > 0 and column[up - 1]:
            up -= 1
        down = row
        while down + 1 < len(column) and column[down + 1]:
            down += 1
        above[offset] = row - up
        below[offset] = down - row
    inked = columns[row].astype(bool)
    thickness = np.where(inked, above + below + 1, 0)
    # A line, not a row of glyphs that the gap bridging strung together:
    # mostly inked, and mostly a hairline where it is.
    thin = inked & (thickness <= max(4.0, 0.2 * height))
    if inked.mean() < 0.6 or thin.sum() < 0.6 * inked.sum():
        return False
    # The lower quartile: long arrowheads drag a median up off the line.
    line_width = float(np.percentile(thickness[thin], 25))
    swollen = (
        (thickness >= max(3.0, 2.5 * line_width))
        & (thickness <= height)
        & (np.minimum(above, below) >= 1)
        & (np.minimum(above, below) * 2 >= np.maximum(above, below))
    )
    def walk(peak: int, step: int) -> int:
        """Columns from the peak until the swelling has thinned to the line."""
        floor = max(line_width + 1.0, 0.45 * thickness[peak])
        index, distance = peak, 0
        while 0 <= index + step < len(thickness) and distance <= 1.5 * height:
            index += step
            distance += 1
            # A crossing extension line ends the walk: arrows meet them.
            if thickness[index] > height or thickness[index] <= floor:
                break
        return distance

    # The base of an arrowhead drops straight back to the line; its sides
    # taper to the tip. Two arrows meeting base to base are still two.
    abrupt = max(3.0, 0.08 * height)
    for peak in np.flatnonzero(swollen):
        if peak > 0 and thickness[peak - 1] > thickness[peak]:
            continue
        if peak + 1 < len(thickness) and thickness[peak + 1] > thickness[peak]:
            continue
        base, tip = sorted((walk(peak, -1), walk(peak, 1)))
        if base <= abrupt and tip >= max(4.0, 2.0 * base, 0.1 * height) and tip <= 1.5 * height:
            return True
    return False


def _sits_on_dimension_line(
    page_image: Any, bounds: tuple[float, float, float, float], angle: float
) -> bool:
    """
    Whether a text group is the value of a dimension line beside it.

    A lone digit is usually a note number, a zone label, a table cell or the
    tag in a triangle or a circle. It is a dimension when a line parallel to
    it, just above, below or running into it from both sides, ends in an
    arrowhead. Zone borders, table rules and flag outlines never do.
    """
    with step("Dimension-line check", "Look for an arrowed dimension line beside a number") as done:
        found = _sits_on_dimension_line_uncounted(page_image, bounds, angle)
        done.count(on_line=int(found))
    return found


def _sits_on_dimension_line_uncounted(
    page_image: Any, bounds: tuple[float, float, float, float], angle: float
) -> bool:
    import cv2
    import numpy as np
    from PIL import Image

    x0, y0, x1, y1 = bounds
    height, width = y1 - y0, x1 - x0
    if height < 4:
        return False
    reach = 6.0 * height + width / 2
    radius = int(math.ceil(math.hypot(reach, 2.0 * height))) + 2
    cx, cy = _unlevel((x0 + x1) / 2, (y0 + y1) / 2, math.radians(angle))
    # Clipped to the page and pasted onto paper: a crop past the page edge
    # would fill with black, which reads as ink.
    left_edge, top_edge = int(cx) - radius, int(cy) - radius
    clip = (
        max(left_edge, 0),
        max(top_edge, 0),
        min(int(cx) + radius, page_image.width),
        min(int(cy) + radius, page_image.height),
    )
    if clip[2] <= clip[0] or clip[3] <= clip[1]:
        return False
    window = Image.new("L", (2 * radius, 2 * radius), 255)
    window.paste(
        page_image.crop(clip).convert("L"), (clip[0] - left_edge, clip[1] - top_edge)
    )
    if abs(angle) >= 1.0:
        window = window.rotate(angle, resample=Image.BILINEAR, fillcolor=255)
    ink = np.asarray(window) < 160
    left, right = int(radius - width / 2), int(radius + width / 2)
    top, bottom = int(radius - height / 2), int(radius + height / 2)
    span = ink.shape[1]
    bridge = max(3, int(0.35 * height))

    def run_through(row: int, column: int) -> tuple[int, int] | None:
        band = ink[max(row - 1, 0) : row + 2].any(axis=0)
        if not band[column]:
            return None
        # Bridge short gaps: antialiasing breaks a hairline, and a value
        # between close extension lines sits on a stub of the dimension line
        # that stops short of them on both sides ("|  7  |").
        start = column
        while start > 0 and band[max(start - bridge, 0) : start].any():
            start -= 1
        stop = column
        while stop + 1 < span and band[stop + 1 : stop + 1 + bridge].any():
            stop += 1
        return start, stop + 1

    # A digit drawn inside its own small outline is a tag: a circled
    # characteristic number or a note flag, even when that outline sits on a
    # dimension line. The paper right around the glyph is then a small closed
    # pocket rather than part of the open sheet.
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )
    # Judged around the digit's own ink: the font box is taller than the
    # glyph and pokes out of a triangle's apex.
    glyph = [
        stat
        for stat in stats[1:count]
        if stat[0] >= left - 2
        and stat[1] >= top - 2
        and stat[0] + stat[2] <= right + 2
        and stat[1] + stat[3] <= bottom + 2
    ]
    if glyph:
        gx0 = max(min(int(g[0]) for g in glyph) - 2, 0)
        gy0 = max(min(int(g[1]) for g in glyph) - 2, 0)
        gx1 = min(max(int(g[0] + g[2]) for g in glyph) + 2, span - 1)
        gy1 = min(max(int(g[1] + g[3]) for g in glyph) + 2, ink.shape[0] - 1)
        _, paper, paper_stats, _ = cv2.connectedComponentsWithStats(
            (~ink).astype(np.uint8), connectivity=4
        )
        ring = np.concatenate(
            [paper[gy0, gx0:gx1], paper[gy1, gx0:gx1], paper[gy0:gy1, gx0], paper[gy0:gy1, gx1]]
        )
        ring = ring[ring > 0]
        if ring.size:
            pockets = paper_stats[ring]
            # Circles and flag triangles leave a square pocket (measured
            # 0.97-1.03 wide-to-tall over every tag in Docs); a value between
            # two close extension lines sits in a tall slot instead (0.62).
            tag = (
                (pockets[:, 2] <= 3.0 * height)
                & (pockets[:, 3] <= 3.0 * height)
                & (pockets[:, 2] >= 0.8 * pockets[:, 3])
                & (pockets[:, 2] <= 1.25 * pockets[:, 3])
            )
            if tag.mean() > 0.8:
                return False

    inner = (left + int(0.15 * width), right - int(0.15 * width))
    first_row = max(top - int(0.9 * height), 1)
    last_row = min(bottom + int(0.9 * height), ink.shape[0] - 1)
    for row in range(first_row, last_row):
        runs: list[tuple[int, int]] = []
        under = run_through(row, (inner[0] + inner[1]) // 2)
        if under and under[0] <= inner[0] and under[1] >= inner[1]:
            runs.append(under)
        else:
            # The value can sit in a gap the dimension line leaves for it.
            reach_in = int(0.8 * height)
            lefts = [run_through(row, c) for c in range(left - reach_in, left) if ink[row, c]]
            rights = [run_through(row, c) for c in range(right, right + reach_in) if ink[row, c]]
            lefts = [run for run in lefts if run and run[1] <= left + 1]
            rights = [run for run in rights if run and run[0] >= right - 1]
            if lefts and rights:
                runs += [lefts[-1], rights[0]]
        if any(
            stop - start >= 0.8 * height
            and _arrowhead_on_run(ink, row, start, stop, height)
            for start, stop in runs
        ):
            return True
    return False


def rescue_geometry_marks(text: str, read: str) -> str | None:
    """
    Whether an OCR read of the same ink may replace the text layer's version.

    Only when it says the same number — the digits of the exact text appear
    in it, in order, unbroken — and adds a mark the text layer could not
    carry because the drawing drew it rather than wrote it. Anything else is
    the recogniser disagreeing with a value that is already certain, and the
    certain one wins.
    """
    exact_digits = "".join(c for c in text if c.isdigit())
    read_digits = "".join(c for c in read if c.isdigit())
    if not exact_digits or exact_digits not in read_digits:
        return None
    if not any(mark in read for mark in _GEOMETRY_MARKS):
        return None
    if any(mark in text for mark in _GEOMETRY_MARKS):
        return None
    # Only a plain number may be replaced wholesale. A value that already
    # carries a sign or a deviation pair has structure the text layer got
    # right and the recogniser would flatten: "21+1/0" came back "21°+1°0".
    # The read still says the angle was drawn, so the exact text keeps its
    # structure and each of its numbers takes the drawn degree.
    if not re.fullmatch(r"\d+(?:\.\d+)?", text.strip()):
        if (
            "°" in read
            and exact_digits == read_digits
            and _DEVIATION_ANGLE_RE.fullmatch(text.strip())
        ):
            return re.sub(r"\d+(?:\.\d+)?", lambda m: m.group() + "°", text.strip())
        return None
    return read
