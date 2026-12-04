"""
Tests for the stacked deviation reader (backend/stacked_tolerance.py).

Box layouts are taken from real PaddleOCR detections on the GPD 18T fit
callouts, levelled along their leader lines.

Run: PYTHONPATH=. .venv/bin/python -m pytest test_stacked_tolerance.py
"""

from __future__ import annotations

from stacked_tolerance import (
    stacked_deviation_text,
    stacked_limit_text,
    value_contradicts_line,
    with_leading_points,
)


def _b(x, y, w, h, text, conf=1.0):
    return {"x": x, "y": y, "w": w, "h": h, "text": text, "conf": conf}


def test_reads_real_fit_callout():
    """Ø18H10 with +0.070 over 0 — parts as detected in the levelled frame."""
    boxes = [
        _b(10, 11, 160, 56, "18H10"),
        _b(162, 9, 107, 37, "+0.070"),
        _b(204, 40, 26, 16, "0", 0.86),
    ]
    assert stacked_deviation_text(boxes) == "18H10 +0.070/0"


def test_ignores_speck_and_neighbouring_callout():
    """A sliver of the next callout below, and a stray speck, are excluded."""
    boxes = [
        _b(20, 81, 174, 102, "20H10", 0.97),
        _b(162, 27, 114, 76, "+0.084"),
        _b(208, 71, 36, 32, "0", 0.94),
        _b(224, 187, 83, 22, "0.070", 0.94),  # the callout on the next leader
        _b(266, 79, 11, 9, "2", 0.45),  # speck, low confidence and tiny
    ]
    assert stacked_deviation_text(boxes) == "20H10 +0.084/0"


def test_plain_tolerance_is_not_stacked():
    boxes = [_b(0, 0, 100, 40, "215.37"), _b(110, 0, 60, 40, "±0.05")]
    assert stacked_deviation_text(boxes) is None


def test_side_by_side_parts_rejected():
    """Two deviations on the same row are not a stack."""
    boxes = [
        _b(0, 0, 100, 40, "20H10"),
        _b(110, 0, 50, 20, "+0.08"),
        _b(170, 0, 50, 20, "0"),
    ]
    assert stacked_deviation_text(boxes) is None


def test_low_confidence_part_rejected():
    boxes = [
        _b(10, 11, 160, 56, "18H10"),
        _b(162, 9, 107, 37, "+0.070", 0.4),
        _b(204, 40, 26, 16, "0"),
    ]
    assert stacked_deviation_text(boxes) is None


def test_non_numeric_deviation_rejected():
    boxes = [
        _b(10, 11, 160, 56, "18H10"),
        _b(162, 9, 107, 37, "+0.070"),
        _b(204, 40, 26, 16, "A"),
    ]
    assert stacked_deviation_text(boxes) is None


def test_part_left_of_value_rejected():
    """A value with something before it is a fragment, not a callout start."""
    boxes = [
        _b(200, 11, 160, 56, "18H10"),
        _b(360, 9, 107, 37, "+0.070"),
        _b(400, 40, 26, 16, "0"),
        _b(10, 20, 80, 40, "12.5"),
    ]
    assert stacked_deviation_text(boxes) is None


def test_too_few_parts():
    assert stacked_deviation_text([]) is None
    assert stacked_deviation_text([_b(0, 0, 50, 20, "20")]) is None


def test_an_unsigned_zero_upper_deviation_is_signed():
    """Ø18 with 0 over -0.05 (113-M02): composition drops the space, so an
    unsigned 0 would turn the nominal into Ø180."""
    boxes = [
        _b(4, 10, 120, 40, "Ø18"),
        _b(130, 4, 20, 22, "0"),
        _b(130, 30, 70, 22, "-0.05"),
    ]
    assert stacked_deviation_text(boxes) == "Ø18 +0/-0.05"


def test_full_size_deviations_do_not_take_the_value_s_place():
    """Ø85 with -0,01 over -0,03 (34341600549): the deviations are set as
    large as the value, and -0,03 is the largest box."""
    boxes = [
        _b(152, 13, 116, 53, "-0,01"),
        _b(41, 63, 108, 54, "85"),
        _b(139, 68, 132, 49, "-0,03"),
    ]
    assert stacked_deviation_text(boxes) == "85 -0,01/-0,03"
    # Upside down, the deviations sit left of the value: not this pattern.
    flipped = [
        _b(28, 4, 130, 61, "-0,03"),
        _b(153, 5, 110, 63, "85"),
        _b(33, 60, 118, 56, "-0,01"),
    ]
    assert stacked_deviation_text(flipped) is None


def test_a_lower_deviation_merged_into_the_value_s_box():
    """Ø25,32 with 0 over -0,05 (34341600549): the detector boxes the value
    and its lower deviation together, and a label sits underneath."""
    boxes = [
        _b(88, 19, 208, 58, "nucleo 2", 0.99),
        _b(41, 69, 301, 70, "25,32-0,05"),
        _b(105, 130, 36, 47, "0"),
    ]
    # This is the label above, "0" below: the crop is upside down.
    assert stacked_deviation_text(boxes) is None
    upright = [
        _b(243, 10, 37, 45, "0"),
        _b(45, 51, 296, 60, "25,32-0,05"),
        _b(90, 113, 206, 52, "nucleo 2"),
    ]
    assert stacked_deviation_text(upright) == "25,32 +0/-0,05"


def test_an_upper_deviation_just_above_a_merged_value():
    """Ø25,30 with 0 over -0,02 (34341600549): the "0" clears the box of
    "25,30-0,02" by a few pixels, and the view label sits below."""
    boxes = [
        _b(275, -1, 35, 41, "0"),
        _b(79, 45, 295, 51, "25,30-0,02"),
        _b(8, 102, 128, 51, "parte"),
        _b(134, 102, 274, 50, "inf. -hucleo", 0.96),
        _b(413, 108, 29, 36, "1"),
    ]
    assert stacked_deviation_text(boxes) == "25,30 +0/-0,02"


def test_deviations_stack_in_one_column():
    """2.5 +0.2 (49490401266) with the point lost: the "5" is beside +0.2."""
    boxes = [_b(10, 40, 40, 50, "2"), _b(60, 40, 40, 50, "5"), _b(120, 20, 80, 30, "+0.2")]
    assert stacked_deviation_text(boxes) is None


def test_two_unsigned_numbers_are_not_a_deviation_pair():
    """6.5 with 0 over -0.5 whose signs and point were lost (157644a08), and
    Ø80G6 with its limits in brackets (P0011): both would run into the value."""
    lost_signs = [_b(4, 10, 40, 40, "6"), _b(60, 4, 16, 20, "0"), _b(60, 28, 16, 20, "5")]
    assert stacked_deviation_text(lost_signs) is None
    bracketed = [_b(4, 10, 160, 40, "Ø80G6"), _b(170, 4, 60, 20, "80.03"), _b(170, 28, 60, 20, "80.01")]
    assert stacked_deviation_text(bracketed) is None
    # After a letter they are limits, and stay unsigned: 24xR .009 over .006.
    limits = [_b(4, 10, 100, 40, "24xR"), _b(110, 4, 50, 20, ".009"), _b(110, 28, 50, 20, ".006")]
    assert stacked_deviation_text(limits) == "24xR .009/.006"


def test_a_dual_dimension_is_not_a_limit():
    """52.23 [2.056] read without its brackets: mm over inches, not max/min."""
    assert stacked_limit_text([_b(6, 2, 82, 33, "52.23"), _b(6, 41, 80, 32, "2.056")]) is None
    assert stacked_limit_text([_b(6, 2, 82, 33, "40.1"), _b(6, 41, 80, 32, "40.0")]) == "40.1/40.0"


def test_reads_a_maximum_written_over_its_minimum():
    """66.16 over 65.41, and Ø.501 over .498 as detected in synthetic crops."""
    assert stacked_limit_text([_b(6, 2, 82, 33, "66.16"), _b(6, 41, 80, 32, "65.41")]) == "66.16/65.41"
    # The point of ".501" is lost and the Ø is a shaky separate box.
    boxes = [_b(38, 4, 55, 34, "501"), _b(9, 24, 25, 29, "∅", 0.43), _b(35, 41, 58, 31, ".498", 0.93)]
    assert stacked_limit_text(boxes) == "Ø.501/.498"
    assert stacked_limit_text([_b(0, 20, 40, 30, "2X"), *boxes[::2]]) == "2X .501/.498"


def test_limits_need_two_stacked_decimals_largest_on_top():
    assert stacked_limit_text([_b(6, 2, 30, 33, "3"), _b(6, 41, 30, 32, "8")]) is None
    assert stacked_limit_text([_b(6, 2, 82, 33, "0,500"), _b(6, 41, 20, 32, "0")]) is None
    assert stacked_limit_text([_b(6, 2, 82, 33, "65.41"), _b(6, 41, 80, 32, "66.16")]) is None
    assert stacked_limit_text([_b(6, 2, 82, 33, "66.16"), _b(100, 2, 80, 32, "65.41")]) is None
    # A note beside the limits is not a prefix.
    assert stacked_limit_text(
        [_b(6, 2, 82, 33, "66.16"), _b(6, 41, 80, 32, "65.41"), _b(100, 41, 200, 32, "(AS HEADED,")]
    ) is None


def test_tightly_set_limit_rows_may_touch():
    """Ø16.00 over 15.99: the detector's boxes share a few pixels, and the
    Ø is a shaky box to their left."""
    boxes = [
        _b(53, 12, 98, 52, "16.00"),
        _b(18, 31, 36, 49, "φ", 0.38),
        _b(57, 60, 91, 42, "15.99"),
    ]
    assert stacked_limit_text(boxes) == "Ø16.00/15.99"
    # Rows overlapping by much more are one line, not a stack.
    assert stacked_limit_text([_b(0, 0, 90, 40, "16.00"), _b(0, 20, 90, 40, "15.99")]) is None


def test_a_diameter_read_as_a_zero_is_still_the_prefix():
    """Ø33.30 over 33.27: the ring left of the limits reads "0"."""
    boxes = [
        _b(53, 44, 101, 44, "33.30"),
        _b(22, 64, 38, 50, "0", 0.72),
        _b(54, 89, 102, 45, "33.27"),
    ]
    assert stacked_limit_text(boxes) == "Ø33.30/33.27"


def test_a_value_split_along_its_line_is_joined():
    """9.87 +0.9/-0.20 with "9" and ".87" boxed apart, and Ø59,97 split at
    its comma with the comma read twice."""
    boxes = [
        _b(1, 8, 33, 34, "9"),
        _b(19, 7, 79, 39, ".87"),
        _b(100, 2, 63, 26, "+0.9"),
        _b(103, 22, 75, 28, "-0.20"),
    ]
    assert stacked_deviation_text(boxes) == "9.87 +0.9/-0.20"
    boxes = [
        _b(3, 6, 97, 44, "059,", 0.84),
        _b(79, 8, 59, 42, ",97"),
        _b(131, 8, 73, 52, "-0,03", 0.99),
        _b(139, 6, 18, 19, "0", 0.96),
    ]
    assert stacked_deviation_text(boxes) == "059,97 +0/-0,03"


def test_a_value_box_holding_its_lower_deviation_needs_no_third_part():
    """Ø54 -0.01/-0.03 detected as "54-0.03" with "-0.01" above it."""
    boxes = [_b(-2, -1, 167, 59, "54-0.03", 0.98), _b(83, 1, 73, 25, "-0.01")]
    assert stacked_deviation_text(boxes) == "54 -0.01/-0.03"


def test_a_deviation_that_lost_its_sign_is_no_pair():
    """"-0,01" over "03" and "0,01" over "-0,03": only a zero goes unsigned."""
    lost_lower = [_b(0, 1, 66, 51, "85"), _b(66, 0, 63, 34, "-0,01"), _b(92, 31, 37, 26, "03")]
    assert stacked_deviation_text(lost_lower) is None
    lost_upper = [_b(0, 1, 66, 51, "85"), _b(66, 0, 63, 26, "0,01"), _b(66, 28, 63, 26, "-0,03")]
    assert stacked_deviation_text(lost_upper) is None
    # The upper deviation is the larger.
    swapped = [_b(0, 1, 66, 51, "85"), _b(66, 0, 63, 26, "-0,03"), _b(66, 28, 63, 26, "-0,01")]
    assert stacked_deviation_text(swapped) is None


def test_limit_rows_split_at_their_point_are_joined():
    """40.1 over 40.0 with each point lost between two boxes, and 95.15
    split as "95." ".15"; a speck beside them is ignored."""
    boxes = [
        _b(33, -1, 60, 41, "40"),
        _b(107, 5, 24, 30, "1"),
        _b(4, 23, 27, 34, "∅", 0.53),
        _b(35, 42, 58, 36, "40"),
        _b(105, 45, 29, 33, "0"),
    ]
    assert stacked_limit_text(boxes) == "Ø40.1/40.0"
    boxes = [
        _b(37, -3, 114, 48, "95.25"),
        _b(7, 25, 29, 34, "ø", 0.44),
        _b(40, 42, 63, 40, "95."),
        _b(85, 44, 62, 37, ".15", 0.99),
        _b(122, 61, 2, 2, "4", 0.99),
    ]
    assert stacked_limit_text(boxes) == "Ø95.25/95.15"


def test_a_value_that_lost_digits_contradicts_the_line_read():
    assert value_contradicts_line("4", "054-0.013")
    assert value_contradicts_line("016,58°", "Ø16,5800,01")
    assert not value_contradicts_line("54", "054-0.013")
    # A lost point is restored later, and a scrambled read proves nothing.
    assert not value_contradicts_line("2", "2.2±0.3")
    assert not value_contradicts_line("18H10", "+0.07018H100")


def test_a_dropped_leading_point_is_found_in_the_image():
    """".114" over ".104" boxed as "114" and "104": the dot before each is a
    small blob on the row's baseline, apart from the first digit."""
    import numpy as np

    gray = np.full((100, 120), 255, dtype=np.uint8)
    for top in (5, 55):
        gray[top + 32 : top + 38, 8:14] = 0  # the point
        gray[top : top + 40, 24:110] = 0  # the digits, as one block
    boxes = [_b(20, 3, 92, 42, "114"), _b(20, 53, 92, 42, "104")]
    assert stacked_limit_text(with_leading_points(boxes, gray)) == ".114/.104"
    # Without the dots they stay integers, and integers are no limit.
    plain = np.full((100, 120), 255, dtype=np.uint8)
    plain[5:45, 24:110] = 0
    plain[55:95, 24:110] = 0
    assert stacked_limit_text(with_leading_points(boxes, plain)) is None


def test_a_deviation_without_its_point_is_no_pair():
    """"-0,03" read as "-003"."""
    boxes = [_b(0, 4, 87, 58, "85"), _b(90, 0, 70, 30, "-0,01"), _b(90, 32, 70, 30, "-003")]
    assert stacked_deviation_text(boxes) is None


def test_a_count_and_radius_beside_its_limits_is_kept():
    """24xR with .009 over .006 (01011100043): the lower limit sits level
    enough with "24xR" that it must not be joined to it."""
    boxes = [_b(96, 22, 49, 28, ".009", 0.9), _b(29, 29, 67, 48, "24xR", 0.98), _b(91, 47, 57, 33, ".006")]
    assert stacked_deviation_text(boxes) == "24xR .009/.006"
    rows = [_b(95, 19, 50, 30, ".009"), _b(34, 35, 59, 30, "24xR"), _b(95, 46, 52, 28, ".006")]
    assert stacked_limit_text(rows) == "24XR .009/.006"


def test_a_mirrored_limit_read_unsurely_is_rejected():
    """R.75 ± .06 upside down reads "90" over ".75" at 0.84 (CLB18B3)."""
    boxes = [_b(8, 11, 34, 25, ".90"), _b(14, 32, 59, 30, ".75", 0.84)]
    assert stacked_limit_text(boxes) is None


def test_a_dot_before_a_dropped_digit_is_not_the_point():
    """".155" over ".150" boxed as "55" and "50": the dot is followed by a
    "1" outside the box, so no point is put back."""
    import numpy as np

    gray = np.full((100, 120), 255, dtype=np.uint8)
    for top in (5, 55):
        gray[top + 32 : top + 38, 4:10] = 0  # the point
        gray[top : top + 40, 16:22] = 0  # the "1" the detector dropped
        gray[top : top + 40, 34:110] = 0  # the boxed digits
    boxes = [_b(32, 3, 80, 42, "55"), _b(32, 53, 80, 42, "50")]
    assert [b["text"] for b in with_leading_points(boxes, gray)] == ["55", "50"]


def test_a_sliver_left_of_the_value_is_no_prefix():
    """Ø8 +0.2 over 0 (Screenshot 8.38.07): a 5 px "2" under the Ø."""
    boxes = [
        _b(39, 5, 39, 18, "+0.2", 0.99),
        _b(9, 9, 32, 23, "08", 0.96),
        _b(48, 19, 18, 15, "0", 0.99),
        _b(13, 27, 9, 5, "2", 0.79),
    ]
    assert stacked_deviation_text(boxes) == "08 +0.2/0"
