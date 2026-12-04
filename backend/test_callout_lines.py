from PIL import Image, ImageDraw

from callout_lines import DETECT_PAD, _apart, _is_pair, _leading_symbol, _signed_pair, _without_cut_neighbours, stacked_runs
from symbol_normalize import fix_engineering_symbols_light, fix_katakana_confusions


def _line(glyphs: list[tuple[int, int, int, int]], width: int = 260, height: int = 48) -> Image.Image:
    """A white line with a black box (x, y, w, h) for each glyph."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for x, y, w, h in glyphs:
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill="black")
    return image


# "R8" at full height, 28 px tall, its foot at y 40.
VALUE = [(4, 12, 18, 28), (26, 12, 18, 28)]
# "+0.05" over "0", 14 px digits, lower row starting a little low.
UPPER = [(52, 6, 10, 9), (64, 4, 9, 14), (76, 16, 2, 2), (80, 4, 9, 14), (91, 4, 9, 14)]
LOWER = [(64, 25, 9, 14)]


def test_pair_beside_value_is_found_and_split_between_rows():
    runs = stacked_runs(_line(VALUE + UPPER + LOWER))
    assert len(runs) == 1
    x0, x1, top, split, bottom = runs[0]
    assert x0 == 52 and x1 == 100
    assert 18 <= split <= 25 and top == 4 and bottom == 39


def test_full_height_glyph_beside_pair_is_not_absorbed():
    # The "8" sits right against the pair; it must stay out of either row.
    glyphs = [(4, 12, 18, 28), (31, 12, 18, 28)] + UPPER + LOWER
    runs = stacked_runs(_line(glyphs))
    assert len(runs) == 1 and runs[0][0] == 52


def test_leader_under_pair_does_not_block_it():
    leader = [(0, 41, 240, 3)]
    assert len(stacked_runs(_line(VALUE + UPPER + LOWER + leader))) == 1


def test_one_glyph_split_by_a_gap_is_no_pair():
    # A glyph crossing between two small parts (an L whose foot runs between
    # them): they are strokes of one character, not two rows.
    glyphs = [(60, 4, 8, 12), (60, 26, 8, 12), (70, 2, 3, 38), (56, 19, 17, 3)]
    assert stacked_runs(_line(glyphs)) == []


def test_plain_line_has_no_pair():
    assert stacked_runs(_line(VALUE + [(52, 12, 18, 28)])) == []


def test_pair_grammar():
    assert _is_pair("+0.1", "0")
    assert _is_pair("0", "-0.1")
    assert _is_pair(".501", ".498")
    # Two strokes of a leader, and a digit pair with neither sign nor point.
    assert not _is_pair("1", "1")
    assert not _is_pair("12", "0")
    assert not _is_pair("+0.1", "A")
    # The upper bound is the larger: "+0.05" that lost its digits over "0"
    # bounds nothing, and an inverted read is no pair.
    assert not _is_pair("+0", "0")
    assert not _is_pair("0", "+0.1")
    assert _is_pair("-0.012", "-0.034")


def test_leading_symbol_is_taken_back_from_the_line_read():
    assert _leading_symbol("※270-01(#4422全長)", "270") == "※270"
    assert _leading_symbol("Ø100-0.01208", "100") == "Ø100"
    # Kept when the piece has it, and never put on a piece it does not lead.
    assert _leading_symbol("※285+01", "※285") == "※285"
    assert _leading_symbol("※270-01", "15") == "15"
    assert _leading_symbol("(#4422)", "#4422") == "#4422"


def test_keyway_katakana_is_fixed_only_where_japanese_stands():
    for read in ("(#4422≠一溝)", "25(#4421+一满)", "#4422≠-溝)", "50(#4421キ一满)"):
        assert "キー溝" in fix_katakana_confusions(read), read
    assert fix_katakana_confusions("(キ一溝の位相は本図のこと)") == "(キー溝の位相は本図のこと)"
    # Math is never touched: no kanji after the bar.
    for value in ("10+0.1/0", "1≠2", "+-0.1", "A+-B", "Ø10 +0.1/-0.2", "R5-一"):
        assert fix_katakana_confusions(value) == value
    # The shared cleanup every read goes through applies it.
    assert fix_engineering_symbols_light("※10+01(#4422≠-溝)").endswith("(#4422キー溝)")


def _padded(glyphs, size=(300, 100)):
    """A crop with black boxes, padded white as the reader pads it."""
    crop = _line(glyphs, *size)
    padded = Image.new("RGB", (size[0] + 2 * DETECT_PAD, size[1] + 2 * DETECT_PAD), "white")
    padded.paste(crop, (DETECT_PAD, DETECT_PAD))
    return padded


def _in_padded(box):
    x, y, w, h = box
    return (x + DETECT_PAD, y + DETECT_PAD, x + w + DETECT_PAD, y + h + DETECT_PAD)


# A whole callout line, and above it a neighbour's line the crop cuts (its
# lower third on the crop's top row), or the callout's own line grazing it.
# Lines are glyphs, 20 px wide with 6 px between them.
def _glyphs(x0, y, height, count=7):
    return [(x0 + 26 * i, y, 20, height) for i in range(count)]


CALLOUT = _glyphs(20, 40, 30)
CUT = _glyphs(20, 0, 10)
GRAZING = _glyphs(20, 0, 26, count=4)
MARGIN = 50


def _context(top_line):
    """The page around the crop: the callout and ``top_line`` (crop pixels)."""
    image = Image.new("RGB", (300, 100 + 2 * MARGIN), "white")
    draw = ImageDraw.Draw(image)
    for x, y, w, h in CALLOUT + top_line:
        draw.rectangle((x, y + MARGIN, x + w - 1, y + MARGIN + h - 1), fill="black")
    return image


def _line_box(glyphs):
    return (
        DETECT_PAD + min(x for x, _y, _w, _h in glyphs),
        DETECT_PAD + min(y for _x, y, _w, _h in glyphs),
        DETECT_PAD + max(x + w for x, _y, w, _h in glyphs),
        DETECT_PAD + max(y + h for _x, y, _w, h in glyphs),
    )


def test_a_neighbour_cut_by_the_crop_edge_is_dropped():
    padded = _padded(CALLOUT + CUT)
    boxes = [_line_box(CALLOUT), _line_box(CUT)]
    # 10 of its 30 rows inside the crop: the page shows the other 20 above.
    assert _without_cut_neighbours(padded, boxes, _context(_glyphs(20, -20, 30))) == [boxes[0]]
    # Without the page, its height against the callout's line (10 of 30).
    assert _without_cut_neighbours(padded, boxes, None) == [boxes[0]]


def test_the_callouts_own_line_grazing_the_edge_is_kept():
    padded = _padded(CALLOUT + GRAZING)
    boxes = [_line_box(CALLOUT), _line_box(GRAZING)]
    # Only 3 rows of its glyphs lie above the crop.
    assert _without_cut_neighbours(padded, boxes, _context(_glyphs(20, -3, 29, count=4))) == boxes


def test_a_leader_crossing_the_edge_does_not_make_a_line_cut():
    padded = _padded(CALLOUT + GRAZING)
    boxes = [_line_box(CALLOUT), _line_box(GRAZING)]
    context = _context(GRAZING)
    draw = ImageDraw.Draw(context)
    draw.rectangle((10, MARGIN - 30, 290, MARGIN - 28), fill="black")  # a leader above
    draw.rectangle((40, MARGIN - 30, 41, MARGIN + 5), fill="black")  # an extension line down into it
    assert _without_cut_neighbours(padded, boxes, context) == boxes


def test_overlapping_line_boxes_are_cut_apart_between_the_lines():
    padded = _padded([(20, 10, 200, 30), (20, 46, 200, 30)])
    upper, lower = (12 + 20, 12 + 8, 12 + 220, 12 + 52), (12 + 20, 12 + 30, 12 + 220, 12 + 78)
    (_, _, _, upper_bottom), (_, lower_top, _, _) = _apart([upper, lower], padded)
    assert upper_bottom == lower_top
    assert 12 + 40 <= upper_bottom <= 12 + 46



def test_a_dropped_sign_is_restored_from_the_other_part():
    # "※Ø8 +0.015/0" whose small "+" the recogniser dropped.
    assert _signed_pair("0.015", "0") == ("+0.015", "0")
    assert _signed_pair("0", ".05") == ("0", "-.05")
    # Limits, signed pairs and a leader's strokes stay as read.
    for pair in ((".501", ".498"), ("+0.024", "0.015"), ("1", "0"), ("+0.1", "0")):
        assert _signed_pair(*pair) == pair


class _TwoLineReader:
    """A detector boxing two "R8 +0.05/0" lines, and a recogniser reading the
    whole lines surely, the pair parts as digits, and the text beside each
    pair at ``piece_confidence``: a few glyphs read alone read less surely."""

    def __init__(self, crop: Image.Image, piece_confidence: float):
        self.lines = [(0, 0, crop.width, 48), (0, 52, crop.width, 48)]
        self.piece_confidence = piece_confidence
        self.calls = 0

    def _run_text_detector(self, padded):
        return [(x + DETECT_PAD, y + DETECT_PAD, w, h, 0.9) for x, y, w, h in self.lines]

    def _predict_text_recognition(self, images, batch_size=1):
        self.calls += 1
        if self.calls == 1:
            # Both lines, then each line's pair: upper, lower.
            return [("R8+0.05", 0.95)] * 2 + [("+0.05", 0.99), ("0", 0.99)] * 2
        # The text before each pair; past it the line is blank.
        return [("R8", self.piece_confidence) if image.width < 80 else ("", 0.0) for image in images]


def test_a_line_whose_pair_reads_is_kept_though_its_value_piece_reads_unsurely():
    """On 81810200044 the "Φ8" before "+0.024/+0.015" read at 0.71 alone and
    dropped the whole "[Φ8 +0.024/+0.015 (p6)(KNOCK PIN)]" line, though the
    line read at 0.87 and its pair passed the grammar: whichever line's "Φ8"
    crop read worse went missing, so the callout came back half."""
    from callout_lines import read_callout_lines

    line = _line(VALUE + UPPER + LOWER, height=48)
    crop = Image.new("RGB", (line.width, 100), "white")
    crop.paste(line, (0, 0))
    crop.paste(line, (0, 52))
    for confidence in (0.95, 0.71):
        read = read_callout_lines(_TwoLineReader(crop, confidence), crop, upright=True)
        assert read is not None and read["lines"] == 2, confidence
        assert read["texts"] == ["R8 +0.05/0", "R8 +0.05/0"]


def test_lines_only_reads_nothing_in_a_box_of_one_line():
    """A value and its in-line stacked pair are one line: nothing is read."""
    from callout_lines import read_callout_lines

    line = _line(VALUE + UPPER + LOWER, height=48)
    reader = _TwoLineReader(line, 0.95)
    # The value's box, and the pair's two parts boxed inside its height.
    reader.lines = [(0, 4, 50, 40), (50, 2, 52, 18), (62, 22, 14, 18)]
    assert read_callout_lines(reader, line, upright=True, lines_only=True) is None
    assert reader.calls == 0
