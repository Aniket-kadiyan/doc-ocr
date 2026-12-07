"""Draw Value reads a feature control frame from the page around the box."""

from __future__ import annotations

from main import _frame_for_drawn_box


def _frame(x, y, text="◎ Ø0.05 B", review=False):
    return {"text": text, "bbox": {"x": x, "y": y, "width": 95, "height": 22}, "needs_review": review}


def test_the_frame_drawn_around_wins_over_its_stacked_neighbours():
    # 81810200044: three frames 14 px apart; 40 px of surroundings holds all three.
    frames = [_frame(39, 4, "above"), _frame(39, 40, "drawn"), _frame(39, 76, "below")]
    assert _frame_for_drawn_box(frames, (40, 40, 92, 26))["text"] == "drawn"


def test_a_box_drawn_tighter_than_the_frame_still_finds_it():
    assert _frame_for_drawn_box([_frame(6, 16)], (20, 20, 70, 15)) is not None


def test_no_frame_for_a_box_beside_it_or_a_frame_in_review():
    assert _frame_for_drawn_box([_frame(200, 200)], (20, 20, 90, 25)) is None
    assert _frame_for_drawn_box([_frame(19, 20, review=True)], (20, 20, 90, 25)) is None
