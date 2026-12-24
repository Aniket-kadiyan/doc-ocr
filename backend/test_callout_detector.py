"""The sealed callout detector: file format, head decoding and crops."""

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import callout_detector as cd


def test_sealed_model_round_trips_and_hides_the_onnx_bytes() -> None:
    model = b"\x08\x07onnx-graph" * 100
    blob = cd.seal(model)
    assert model not in blob
    assert cd.unseal(blob) == model


def test_a_tampered_or_foreign_file_is_refused() -> None:
    blob = bytearray(cd.seal(b"graph"))
    blob[-1] ^= 1
    with pytest.raises(Exception):
        cd.unseal(bytes(blob))
    with pytest.raises(ValueError):
        cd.unseal(b"PK\x03\x04 not a sealed model")


def _head(*boxes: tuple[float, float, float, float, int, float, float]) -> np.ndarray:
    """Raw (1, 8, N) output from (cx, cy, w, h, class, score, angle_rad) rows."""

    rows = np.zeros((len(boxes), 4 + len(cd.CLASS_NAMES) + 1), dtype=np.float32)
    for row, (cx, cy, w, h, cls, score, angle) in zip(rows, boxes):
        row[:4] = (cx, cy, w, h)
        row[4 + cls] = score
        row[-1] = angle
    return rows.T[None]


def test_decode_suppresses_overlaps_per_class_and_maps_back_to_the_page() -> None:
    output = _head(
        (200, 100, 80, 20, 0, 0.9, 0.0),
        (202, 101, 78, 20, 0, 0.6, 0.0),  # same callout, weaker
        (202, 101, 78, 20, 2, 0.5, 0.0),  # other class: kept
        (600, 600, 50, 20, 0, 0.1, 0.0),  # below confidence
    )
    found = cd.decode(output, gain=0.5, pad_x=10, pad_y=20)
    assert [(d.class_name, round(d.score, 1)) for d in found] == [("dimension", 0.9), ("note", 0.5)]
    best = found[0]
    assert (best.cx, best.cy, best.width, best.height) == (380, 160, 160, 40)


def test_decode_keeps_the_long_side_as_width() -> None:
    (found,) = cd.decode(_head((100, 100, 20, 80, 0, 0.9, 0.0)), gain=1, pad_x=0, pad_y=0)
    assert (found.width, found.height) == (80, 20)
    assert abs(found.angle) == pytest.approx(90.0)
    assert found.bbox() == {"x": 90.0, "y": 60.0, "width": 20.0, "height": 80.0}


def test_upright_crop_turns_vertical_text_horizontal() -> None:
    page = Image.new("RGB", (200, 200), "white")
    ImageDraw.Draw(page).rectangle((95, 60, 105, 140), fill="black")
    detection = cd.Detection("dimension", 0.9, cx=100, cy=100, width=80, height=10, angle=90.0)
    crop = cd.upright_crop(page, detection)
    assert crop.size == (80, 10)
    assert np.asarray(crop).mean() < 60  # the bar now fills the crop


def test_oriented_box_starts_at_the_text_origin() -> None:
    detection = cd.Detection("dimension", 0.9, cx=0, cy=0, width=4, height=2, angle=30.0)
    box = detection.oriented_box()
    tlx, tly = detection.corners()[0]
    assert (box["x"], box["y"], box["rotation"]) == (round(tlx, 1), round(tly, 1), 30.0)
    trx, try_ = detection.corners()[1]
    assert math.hypot(trx - tlx, try_ - tly) == pytest.approx(4)


def test_a_box_at_the_sheet_edge_is_cut_on_white() -> None:
    page = Image.new("RGB", (100, 100), "white")
    ImageDraw.Draw(page).rectangle((90, 0, 99, 99), fill="black")
    detection = cd.Detection("note", 0.9, cx=95, cy=50, width=40, height=10, angle=0.0)
    crop = np.asarray(cd.upright_crop(page, detection))
    assert crop[:, :13].min() == 255  # paper before the bar
    assert crop[:, 16:24].max() == 0  # the bar itself
    assert crop[:, 27:].min() == 255  # beyond the sheet: paper, not smear


def _text_crop(text: str) -> Image.Image:
    from PIL import ImageFont

    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 40)
    canvas = Image.new("RGB", (400, 100), "white")
    ImageDraw.Draw(canvas).text((10, 20), text, font=font, fill="black")
    gray = canvas.convert("L").point(lambda v: 255 if v < 250 else 0)
    left, top, right, bottom = gray.getbbox()
    return canvas.crop((left - 4, top - 4, right + 4, bottom + 4))


@pytest.mark.skipif(
    not Path("/System/Library/Fonts/Supplemental/Arial.ttf").exists(), reason="needs Arial"
)
def test_decimal_points_tell_which_way_up_a_turned_crop_is() -> None:
    for text in ("12.5", "Ø18.8 -0.2", ".315"):
        crop = _text_crop(text)
        assert cd.point_vote(crop) > 0
        assert cd.point_vote(crop.rotate(180)) < 0
    # No point, no opinion; a degree ring is not a point.
    assert cd.point_vote(_text_crop("125")) == 0
    assert cd.point_vote(_text_crop("30°")) == 0


def test_the_mac_gpu_is_used_only_when_asked_for(monkeypatch) -> None:
    """Core ML writes the unsealed weights to disk, so it is never a default."""

    mac = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.delenv("OCR_DETECTOR_GPU", raising=False)
    assert cd._providers(mac) == ["CPUExecutionProvider"]
    monkeypatch.setenv("OCR_DETECTOR_GPU", "1")
    assert [p if isinstance(p, str) else p[0] for p in cd._providers(mac)] == mac
    assert cd._providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]
