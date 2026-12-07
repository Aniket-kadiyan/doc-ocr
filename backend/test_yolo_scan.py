"""Detector-driven page and section scans keep the scan-job contract."""

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

import callout_detector
import yolo_scan
from callout_detector import Detection
from callout_lines import DETECT_PAD


class _Pipeline:
    """Stands in for OcrPipeline: reads come from a text per crop width."""

    def __init__(self, texts: dict[int, str], frames: list[dict] = ()) -> None:
        self.texts = texts
        self.confidences: dict[int, float] = {}
        self.stacked: dict[int, str] = {}
        self.frames = list(frames)
        self.crop_sizes: list[tuple[int, int]] = []

    def _recognize_page_batch(self, crops: list[Image.Image], *, batch_size: int) -> list[dict[str, Any]]:
        self.crop_sizes += [crop.size for crop in crops]
        return [
            {"text": self.texts.get(crop.width, ""), "confidence": self.confidences.get(crop.width, 0.9)}
            for crop in crops
        ]

    def _stacked_deviation_read(self, crop: Image.Image, res: dict[str, Any]) -> str | None:
        return self.stacked.get(crop.width)

    def _run_text_detector(self, image: Image.Image) -> list[tuple[float, float, float, float, float]]:
        """Two lines filling the padded note crop's width."""
        return [(12, 12, image.width - 24, 10, 0.9), (12, 30, image.width - 24, 10, 0.9)]

    def _predict_text_recognition(self, images: list[Image.Image], *, batch_size: int) -> list[tuple[str, float]]:
        """The line-by-line reader's reads: blank crops read nothing."""
        return [("", 0.0) for _image in images]

    def _frame_regions(self, image: Image.Image, *, boxes=None) -> list[dict]:
        self.frame_boxes = boxes
        return self.frames


_LAYOUT = lambda: SimpleNamespace(table_masks=(), border=None)  # noqa: E731


def _detections(monkeypatch, *found: Detection) -> None:
    monkeypatch.setattr(callout_detector, "detect", lambda image: list(found))


def _box(cx: float, width: int, angle: float = 0.0, cy: float = 50) -> Detection:
    return Detection("dimension", 0.9, cx=cx, cy=cy, width=width, height=12, angle=angle)


def test_reads_are_gated_into_values_review_and_other(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(120, 41, angle=90.0), _box(200, 42), _box(40, 43, cy=350))
    pipeline = _Pipeline({40: "Ø12.5", 41: "0.852", 42: "Front View", 43: ""})

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["Ø12.5", "0.852"]
    assert all(r["label"] for r in result["regions"])
    vertical = result["regions"][1]
    assert vertical["orientation"] == "vertical"
    assert vertical["oriented_box"]["rotation"] == 90.0
    assert [r["text"] for r in result["review_candidates"]] == [""]
    excluded = [o for o in result["candidate_outcomes"] if o["state"] == "excluded"]
    assert [o["text"] for o in excluded] == ["Front View"]
    assert (result["detected_count"], result["eligible_count"], result["review_count"], result["excluded_count"]) == (
        4,
        2,
        1,
        1,
    )


def test_a_box_with_nothing_printed_in_it_is_not_reviewed(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 43))
    pipeline = _Pipeline({43: ""})
    pipeline._run_text_detector = lambda image: []

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert result["review_candidates"] == []
    assert [o["rule"] for o in result["candidate_outcomes"]] == ["nothing_printed"]
    assert [o["state"] for o in result["candidate_outcomes"]] == ["excluded"]


def test_a_line_read_as_an_unsure_lone_glyph_is_not_reviewed(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 43), _box(200, 44), _box(40, 45, cy=350))
    pipeline = _Pipeline({43: "1", 44: "1", 45: "8"})
    pipeline.confidences = {43: 0.3, 44: 0.95, 45: 0.3}
    # Only the "8" box has text the detector can find.
    pipeline._run_text_detector = lambda image: (
        [(12, 12, 20, 20, 0.9)] if image.width - 2 * DETECT_PAD == 45 else []
    )

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    rules = {round(o["bbox"]["width"]): (o["state"], o["rule"]) for o in result["candidate_outcomes"]}
    assert rules[43] == ("excluded", "nothing_printed")
    # A sure read, or one where the detector sees text, is still reviewed.
    assert rules[44][0] == "review"
    assert rules[45][0] == "review"


def _context(draw) -> Image.Image:
    """A 60x40 box's crop with 20 px of page past each long side."""
    image = Image.new("RGB", (60, 80), "white")
    draw(ImageDraw.Draw(image))
    return image


def test_ink_that_runs_straight_past_the_box_is_a_drawn_line() -> None:
    lines = _context(lambda d: [d.line((20, 0, 24, 79), fill="black", width=2), d.line((40, 0, 40, 79), fill="black", width=2)])
    glyph = _context(lambda d: d.text((25, 30), "1", fill="black", font=ImageFont.load_default(size=20)))
    leader = _context(
        lambda d: [d.line((20, 0, 20, 79), fill="black", width=2), d.text((22, 30), "R6", fill="black", font=ImageFont.load_default(size=20))]
    )

    assert yolo_scan._only_drawn_lines(lines)
    assert not yolo_scan._only_drawn_lines(glyph)
    assert not yolo_scan._only_drawn_lines(leader)
    assert not yolo_scan._only_drawn_lines(_context(lambda d: None))


def test_lines_are_judged_on_the_detail_render_around_the_box(monkeypatch) -> None:
    # Boxes come from the detail render, twice the page's size. Two lines
    # cross the box there; the same coordinates on the page are blank.
    _detections(monkeypatch, Detection("dimension", 0.9, cx=200, cy=200, width=43, height=40, angle=0.0))
    pipeline = _Pipeline({43: "1"})
    pipeline.confidences = {43: 0.3}
    detail = Image.new("RGB", (800, 800), "white")
    ImageDraw.Draw(detail).line((190, 0, 190, 799), fill="black", width=2)
    ImageDraw.Draw(detail).line((210, 0, 210, 799), fill="black", width=2)

    result = yolo_scan.scan_with_detector(
        pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT, detail_image=detail
    )

    assert [(o["state"], o["rule"]) for o in result["candidate_outcomes"]] == [("excluded", "nothing_printed")]


def test_a_failed_scan_stops_the_zoomed_views_still_to_come(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 43))
    pipeline = _Pipeline({})

    def broken(crops, *, batch_size):
        raise RuntimeError("recogniser failed")

    pipeline._recognize_page_batch = broken
    released, looked_at = threading.Event(), []

    def look(render_region, scope, size):
        looked_at.append(scope)
        released.wait(2)
        return []

    monkeypatch.setattr(yolo_scan, "_view_scopes", lambda image, layout: [{"x": i} for i in range(3)])
    monkeypatch.setattr(yolo_scan, "_detect_section", look)

    with pytest.raises(RuntimeError):
        yolo_scan.scan_with_detector(
            pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT, render_region=lambda box, zoom: None
        )
    released.set()
    time.sleep(0.3)

    assert len(looked_at) <= 1


def test_european_decimals_read_the_comma_as_the_decimal_point(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(200, 41))
    pipeline = _Pipeline({40: "Ø23,50", 41: "R1,50 0/-0,10"})
    image = Image.new("RGB", (400, 400), "white")

    off = yolo_scan.scan_with_detector(pipeline, image, layout=_LAYOUT)
    on = yolo_scan.scan_with_detector(pipeline, image, layout=_LAYOUT, european_decimals=True)

    assert [r["text"] for r in off["regions"]] == []
    assert [r["text"] for r in on["regions"]] == ["Ø23.50", "R1.50 0/-0.10"]
    assert [r["label"] for r in on["regions"]] == ["Diameter", "Radius"]


def test_a_rejected_read_is_re_read_as_a_value_with_stacked_deviations(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(200, 41))
    pipeline = _Pipeline({40: "05,27*0.01", 41: "0,50.0"})
    pipeline.stacked = {40: "05,27+0.01/0", 41: "0,500/0"}

    result = yolo_scan.scan_with_detector(
        pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT, european_decimals=True
    )

    # No slashed ring in a blank crop: the leading 0 is left alone.
    assert [r["text"] for r in result["regions"]] == ["05.27+0.01/0"]
    # Unsigned parts are a cut-off crop glued together, not a deviation pair.
    assert [r["text"] for r in result["review_candidates"]] == ["0.50.0"]


def test_a_glued_deviation_pair_is_re_read_even_when_accepted(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(200, 41), _box(300, 42))
    # "Ø100" with -0,012 over -0,034 flattens to one long deviation.
    pipeline = _Pipeline({40: "Ø100-0,01208", 41: "1+0.0005", 42: "Ø100 -0,012/-0,034"})
    pipeline.stacked = {40: "Ø100-0,012/-0,034", 41: "1+0.0005"}

    result = yolo_scan.scan_with_detector(
        pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT, european_decimals=True
    )

    # A real fine deviation that re-reads without a pair stays as read.
    assert [r["text"] for r in result["regions"]] == [
        "Ø100-0.012/-0.034", "1+0.0005", "Ø100 -0.012/-0.034"
    ]
    assert [r["label"] for r in result["regions"]][::2] == ["Diameter", "Diameter"]


def test_a_turned_box_is_re_read_the_other_way_up_for_its_stacked_deviations(monkeypatch) -> None:
    """A vertical box's crop comes out upside down about half the time; the
    stacked re-read only matches the right way up (value ink on the left)."""

    class _Upright(_Pipeline):
        def _stacked_deviation_read(self, crop: Image.Image, res: dict[str, Any]) -> str | None:
            gray = np.asarray(crop.convert("L"), dtype=float)
            half = crop.width // 2
            left, right = gray[:, :half].sum(), gray[:, half:].sum()
            return "39 +0.5/-0.2" if left < right else None

    from PIL import ImageDraw

    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    # Two vertical boxes with the value's ink at opposite ends, and an upright
    # one whose ink is on the right: it is never turned.
    draw.rectangle((95, 30, 105, 50), fill="black")
    draw.rectangle((195, 50, 205, 70), fill="black")
    draw.rectangle((320, 145, 340, 155), fill="black")
    _detections(
        monkeypatch,
        _box(100, 40, angle=90.0),
        _box(200, 41, angle=90.0),
        _box(320, 42, cy=150),
    )
    # The line read kept the upper deviation and lost the lower one.
    pipeline = _Upright({40: "39+0.5", 41: "39+0.5", 42: "39+0.5"})

    result = yolo_scan.scan_with_detector(pipeline, image, layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["39 +0.5/-0.2", "39 +0.5/-0.2", "39+0.5"]


def test_a_number_too_long_for_its_crop_is_re_read_as_stacked_limits(monkeypatch) -> None:
    tall = Detection("dimension", 0.9, cx=40, cy=50, width=40, height=30, angle=0.0)
    wide = Detection("dimension", 0.9, cx=200, cy=50, width=120, height=12, angle=0.0)
    _detections(monkeypatch, tall, wide)
    # "66.16" over "65.41" reads flat as one number; a one-line read is kept.
    pipeline = _Pipeline({40: "66.161", 120: "66.161"})
    pipeline.stacked = {40: "66.16/65.41", 120: "66.16/65.41"}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["66.16/65.41", "66.161"]


def test_a_dropped_diameter_is_restored_only_on_slashed_ring_evidence(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(200, 41), _box(300, 42))
    pipeline = _Pipeline({40: "05,27*0.01", 41: "30-0.01", 42: "0.75±0.01"})
    pipeline.stacked = {40: "5,27+0.01/0"}
    monkeypatch.setattr(
        yolo_scan, "detect_phi_topology", lambda crop: (0.92 if crop.width in (40, 41) else 0.0, {})
    )

    result = yolo_scan.scan_with_detector(
        pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT, european_decimals=True
    )

    assert [r["text"] for r in result["regions"]] == ["Ø5.27+0.01/0", "Ø30-0.01", "0.75±0.01"]
    assert [r["label"] for r in result["regions"]][:2] == ["Diameter", "Diameter"]


def test_section_keeps_centres_in_scope_and_skips_existing_balloons(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(120, 41), _box(300, 42))
    pipeline = _Pipeline({40: "10", 41: "20", 42: "30"})
    existing = [{"x": 100, "y": 44, "width": 41, "height": 12}]

    result = yolo_scan.scan_with_detector(
        pipeline,
        Image.new("RGB", (400, 100), "white"),
        layout=_LAYOUT,
        scope_bbox={"x": 0, "y": 0, "width": 200, "height": 100},
        existing_value_boxes=existing,
    )

    assert [r["text"] for r in result["regions"]] == ["10"]
    assert result["skipped_existing_count"] == 1


def test_detail_image_is_read_but_results_are_in_page_pixels(monkeypatch) -> None:
    _detections(monkeypatch, _box(80, 80))
    pipeline = _Pipeline({80: "1.25"})

    result = yolo_scan.scan_with_detector(
        pipeline,
        Image.new("RGB", (200, 50), "white"),
        layout=_LAYOUT,
        detail_image=Image.new("RGB", (400, 100), "white"),
    )

    assert pipeline.crop_sizes == [(80, 12)]
    assert result["regions"][0]["bbox"] == {"x": 20.0, "y": 22.0, "width": 40.0, "height": 6.0}


def _section_scan(
    monkeypatch, page_found: list[Detection], texts: dict[int, str], twins: int = 1
) -> tuple[dict, list]:
    """A section scan of (100, 100, 100, 100) whose zoomed render shows one
    40x12 box centred at (150, 150) on the page."""
    scope = {"x": 100, "y": 100, "width": 100, "height": 100}
    x, y, w, h = yolo_scan._section_region(scope, (400, 400))
    zoom = callout_detector.INPUT_SIZE / max(w, h)
    zoomed = Detection("dimension", 0.9, cx=(150 - x) * zoom, cy=(150 - y) * zoom, width=40 * zoom, height=12 * zoom, angle=0.0)
    calls = iter([page_found, [zoomed] * twins])
    monkeypatch.setattr(callout_detector, "detect", lambda image: next(calls))
    monkeypatch.setattr(yolo_scan, "_hidden_detections", lambda image, found: [])
    rendered = []

    def render_region(box, scale):
        rendered.append((box, scale))
        return Image.new("RGB", (round(box[2] * scale), round(box[3] * scale)), "white")

    result = yolo_scan.scan_with_detector(
        _Pipeline(texts),
        Image.new("RGB", (400, 400), "white"),
        layout=_LAYOUT,
        scope_bbox=scope,
        render_region=render_region,
    )
    assert rendered == [((x, y, w, h), zoom)]
    return result, rendered


def test_a_section_adds_what_its_zoomed_render_finds_in_page_pixels(monkeypatch) -> None:
    """Stacked chains the model misses at page scale it finds zoomed."""
    result, _ = _section_scan(monkeypatch, [_box(120, 41, cy=120)], {40: "1.5", 41: "20"})

    assert sorted(r["text"] for r in result["regions"]) == ["1.5", "20"]
    added = next(r for r in result["regions"] if r["text"] == "1.5")
    assert added["bbox"] == {"x": 130.0, "y": 144.0, "width": 40.0, "height": 12.0}


def test_a_section_adds_a_zoomed_box_the_render_found_twice_once(monkeypatch) -> None:
    result, _ = _section_scan(monkeypatch, [], {40: "1.5"}, twins=2)

    assert [r["text"] for r in result["regions"]] == ["1.5"]


def test_a_section_keeps_the_page_box_where_the_zoomed_render_found_it_too(monkeypatch) -> None:
    result, _ = _section_scan(monkeypatch, [_box(150, 44, cy=150)], {40: "1.5", 44: "1.25"})

    assert [r["text"] for r in result["regions"]] == ["1.25"]


def test_a_small_section_grows_about_its_centre_rather_than_zooming_further() -> None:
    x, y, w, h = yolo_scan._section_region({"x": 10, "y": 190, "width": 20, "height": 20}, (300, 400))
    assert max(w, h) == pytest.approx(400 / yolo_scan.SECTION_MAX_ZOOM)
    assert x == 0.0  # clamped at the page edge
    assert y + h / 2 == pytest.approx(200.0)


def test_a_page_with_no_drawing_views_is_not_looked_at_zoomed(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40))

    def render_region(box, scale):
        raise AssertionError("a blank page has no views to zoom into")

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "10"}), Image.new("RGB", (400, 100), "white"), layout=_LAYOUT, render_region=render_region
    )

    assert [r["text"] for r in result["regions"]] == ["10"]


def test_a_page_adds_what_its_zoomed_views_find_after_its_own_balloons(monkeypatch) -> None:
    """The first balloons never wait on the zoomed pass."""
    view = {"x": 100, "y": 100, "width": 100, "height": 100}
    monkeypatch.setattr(yolo_scan, "_view_scopes", lambda image, layout: [view])
    x, y, w, h = yolo_scan._section_region(view, (400, 400))
    zoom = callout_detector.INPUT_SIZE / max(w, h)
    zoomed = Detection("dimension", 0.9, cx=(150 - x) * zoom, cy=(150 - y) * zoom, width=40 * zoom, height=12 * zoom, angle=0.0)
    calls = iter([[_box(300, 41, cy=300)], [zoomed, zoomed]])
    monkeypatch.setattr(callout_detector, "detect", lambda image: next(calls))
    monkeypatch.setattr(yolo_scan, "_hidden_detections", lambda image, found: [])
    partials = []

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "1.5", 41: "20"}),
        Image.new("RGB", (400, 400), "white"),
        layout=_LAYOUT,
        render_region=lambda box, scale: Image.new("RGB", (round(box[2] * scale), round(box[3] * scale)), "white"),
        progress_callback=lambda **p: partials.append(p["partial_result"]) if "partial_result" in p else None,
    )

    assert [r["text"] for r in partials[0]["regions"]] == ["20"]
    assert [r["text"] for r in result["regions"]] == ["20", "1.5"]


def test_a_box_found_with_the_page_boxes_hidden_is_read_after_them(monkeypatch) -> None:
    """The hidden pass sees the page with every first-pass box painted white."""
    seen = []

    def detect(image):
        seen.append(image.getpixel((40, 50)))
        return [_box(40, 40)] if len(seen) == 1 else [_box(40, 40), _box(200, 42)]

    monkeypatch.setattr(callout_detector, "detect", detect)
    partials = []

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "10", 42: "0.29"}),
        Image.new("RGB", (400, 100), "black"),
        layout=_LAYOUT,
        progress_callback=lambda **p: partials.append(p["partial_result"]) if "partial_result" in p else None,
    )

    assert seen == [(0, 0, 0), (255, 255, 255)]
    assert [r["text"] for r in partials[0]["regions"]] == ["10"]
    assert [r["text"] for r in result["regions"]] == ["10", "0.29"]


def test_a_hidden_pass_box_is_published_only_when_read_surely(monkeypatch) -> None:
    """With every value whited out, the detector boxes the bare gaps between
    extension lines: a hidden-pass box read unsurely, or as no value, is
    neither published nor reviewed."""
    calls = iter([[_box(40, 40)], [_box(120, 41), _box(200, 42), _box(280, 43), _box(360, 44)]])
    monkeypatch.setattr(callout_detector, "detect", lambda image: next(calls))
    pipeline = _Pipeline({40: "10", 41: "0.29", 42: "2", 43: "1", 44: "C"})
    pipeline.confidences = {40: 0.9, 41: 0.99, 42: 0.26, 43: 0.95, 44: 0.99}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 100), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["10", "0.29"]
    assert result["review_candidates"] == []
    rules = {round(o["bbox"]["width"]): (o["state"], o["rule"]) for o in result["candidate_outcomes"]}
    assert rules[42] == rules[43] == rules[44] == ("excluded", "unsure_revealed")


def test_a_hidden_pass_box_sharing_a_found_box_is_not_read_again(monkeypatch) -> None:
    """Ink left at a whited-out box's edge is that value again; a box that
    only touches a found one is a value of its own."""
    calls = iter([[_box(100, 40)], [_box(125, 40), _box(141, 42)]])
    monkeypatch.setattr(callout_detector, "detect", lambda image: next(calls))

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "2.064", 42: "0.29"}),
        Image.new("RGB", (400, 100), "white"),
        layout=_LAYOUT,
    )

    assert [r["text"] for r in result["regions"]] == ["2.064", "0.29"]


def test_hidden_balloons_are_white_in_every_image_the_detector_sees(monkeypatch) -> None:
    """A balloon hidden in the viewer is whited out on the detail page and
    in each zoomed view, and the progress overlay says where."""
    scope = {"x": 100, "y": 100, "width": 100, "height": 100}
    x, y, w, h = yolo_scan._section_region(scope, (400, 400))
    hidden = {"x": 140.0, "y": 140.0, "width": 20.0, "height": 20.0}
    seen = []

    def detect(image):
        seen.append(image)
        return []

    monkeypatch.setattr(callout_detector, "detect", detect)
    progress = []

    yolo_scan.scan_with_detector(
        _Pipeline({}),
        Image.new("RGB", (400, 400), "black"),
        layout=_LAYOUT,
        scope_bbox=scope,
        hidden_value_boxes=[hidden],
        detail_image=Image.new("RGB", (800, 800), "black"),
        render_region=lambda box, zoom: Image.new("RGB", (round(box[2] * zoom), round(box[3] * zoom)), "black"),
        progress_callback=lambda **p: progress.append(p),
    )

    detail, zoomed = seen[0], seen[1]
    assert detail.size == (800, 800)
    assert detail.getpixel((300, 300)) == (255, 255, 255)
    assert detail.getpixel((270, 270)) == (0, 0, 0)
    zoom = callout_detector.INPUT_SIZE / max(w, h)
    assert zoomed.getpixel((round((150 - x) * zoom), round((150 - y) * zoom))) == (255, 255, 255)
    assert zoomed.getpixel((round((130 - x) * zoom), round((130 - y) * zoom))) == (0, 0, 0)
    overlays = [p["overlay"] for p in progress if p.get("overlay")]
    assert overlays[0]["hidden_masks"] == [hidden]


def test_a_detected_note_is_read_line_by_line_and_replaces_values_inside(monkeypatch) -> None:
    note = Detection("note", 0.8, cx=300, cy=50, width=200, height=40, angle=0.0)
    _detections(monkeypatch, _box(40, 40), _box(230, 41), note)
    # Every note line crop is the note crop's width less the padding.
    pipeline = _Pipeline({40: "10", 41: "2", 224: "DEBURR ALL EDGES"})
    partials = []

    result = yolo_scan.scan_with_detector(
        pipeline,
        Image.new("RGB", (400, 100), "white"),
        layout=_LAYOUT,
        progress_callback=lambda **p: partials.append(p["partial_result"]) if "partial_result" in p else None,
    )

    texts = [r["text"] for r in result["regions"]]
    assert texts == ["10", "DEBURR ALL EDGES\nDEBURR ALL EDGES"]
    assert result["regions"][1]["label"] == "General Notes"
    # The "2" inside the note is never published: as a balloon it would
    # outlive the note's withdrawal and block the note itself.
    assert partials and all(r["text"] != "2" for p in partials for r in p["regions"])


def test_a_re_read_keeps_the_line_read_s_decimal_point() -> None:
    """The finer detection can drop the value's point (113-M02 "22.2",
    43100-ktea "1.5"); the line read had it."""
    assert yolo_scan._keep_nominal_point("2.2±0.3", "2+0.3/0") == "2.2+0.3/0"
    assert yolo_scan._keep_nominal_point(".5-0.4", "5+0/-0.4") == ".5+0/-0.4"
    # A different value, or one the re-read kept the point of, is the re-read's.
    assert yolo_scan._keep_nominal_point("Ø2.0±0.80", "Ø8+0.2/0") == "Ø8+0.2/0"
    assert yolo_scan._keep_nominal_point("91.81±0.5", "91.8+0.2/-0.5") == "91.8+0.2/-0.5"
    assert yolo_scan._keep_nominal_point("Ø35-0.12", "Ø35-0.1/-0.2") == "Ø35-0.1/-0.2"


def test_a_square_box_around_a_short_bare_read_is_two_rows():
    """Ø33.30 over 33.27 read flat as "332": too few characters for the
    width test, but a squarish box around three digits is a stack."""
    stack = Image.new("RGB", (205, 135), "white")
    stack.paste((0, 0, 0), (100, 15, 190, 60))
    stack.paste((0, 0, 0), (100, 75, 190, 120))
    assert yolo_scan._two_rows("332", stack)
    # One band of ink is a single line, however square its box.
    line = Image.new("RGB", (205, 135), "white")
    line.paste((0, 0, 0), (100, 40, 190, 95))
    assert not yolo_scan._two_rows("332", line)
    # A single-line value fills a wide box, and one or two digits are no stack.
    assert not yolo_scan._two_rows("332", Image.new("RGB", (205, 60), "white"))
    assert not yolo_scan._two_rows("12", Image.new("RGB", (60, 50), "white"))
    assert not yolo_scan._two_rows("M3×0.5", stack)


def test_a_vertical_crop_is_turned_the_right_way_up_by_its_points(monkeypatch) -> None:
    crop = Image.new("RGB", (80, 30), "white")
    vertical = SimpleNamespace(upright=False, angle=89.5)
    monkeypatch.setattr(callout_detector, "point_vote", lambda image: -2)
    turned, settled = yolo_scan._right_way_up(crop, vertical)
    assert settled and turned is not crop
    monkeypatch.setattr(callout_detector, "point_vote", lambda image: 1)
    assert yolo_scan._right_way_up(crop, vertical) == (crop, True)
    # No points: left as cut, and the stacked re-read still tries both ways.
    monkeypatch.setattr(callout_detector, "point_vote", lambda image: 0)
    assert yolo_scan._right_way_up(crop, vertical) == (crop, False)
    # Slanted boxes are cut reading rightward and never voted on.
    assert yolo_scan._right_way_up(crop, SimpleNamespace(upright=False, angle=30.0)) == (crop, False)


def test_a_value_with_words_is_published_whole_and_labelled_by_its_value(monkeypatch) -> None:
    _detections(monkeypatch, _box(40, 40), _box(200, 41), _box(300, 42))
    pipeline = _Pipeline({40: "(ALL AROUND) R2(全周)", 41: "6-※R8 +0.05/0", 42: "※10 +0.1/0 (#4422キー溝)"})
    # The same kind of read, too unsure to publish unchecked.
    pipeline.confidences = {42: 0.4}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    published = {r["text"]: r for r in result["regions"]}
    assert list(published) == ["(ALL AROUND) R2(全周)", "6-※R8 +0.05/0"]
    words, counted = published["(ALL AROUND) R2(全周)"], published["6-※R8 +0.05/0"]
    assert (words["value"], words["annotations"], words["label"]) == ("R2", ["ALL AROUND", "全周"], "Radius")
    assert (counted["value"], counted["count"], counted["inspection"], counted["label"]) == (
        "6-※R8 +0.05/0", 6, True, "Radius"
    )
    review = result["review_candidates"]
    assert [r["text"] for r in review] == ["※10 +0.1/0 (#4422キー溝)"]
    assert review[0]["page_filter_rule"] == "unsure_annotated_value"


def test_a_marked_value_still_read_flat_stays_in_review(monkeypatch) -> None:
    # "※R7.57" with "0" over "-0.05", read flat, and no re-read found the pair.
    _detections(monkeypatch, _box(40, 40))
    pipeline = _Pipeline({40: "※R7.57-0.05"})

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert result["regions"] == []
    assert [r["text"] for r in result["review_candidates"]] == ["※R7.57-0.05"]


def test_dimension_line_ends_read_as_dashes_are_left_off_published_values(monkeypatch) -> None:
    # A box cut through the dimension line broken around "1.79" and "197.89".
    _detections(monkeypatch, _box(40, 40), _box(200, 41), _box(300, 42))
    pipeline = _Pipeline({40: "1.79-", 41: "R0.1—", 42: "197.89 +56 -"})

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["1.79", "R0.1"]
    raw = {o["text"]: o["raw_text"] for o in result["candidate_outcomes"]}
    assert raw["1.79"] == "1.79-"
    # The whole-number deviation is a stacked pair read flat: checked by a person.
    review = result["review_candidates"]
    assert [r["text"] for r in review] == ["197.89 +56 -"]
    assert review[0]["page_filter_rule"] == "implausible_deviation"


def test_an_unsure_fragment_is_replaced_by_its_callout_read_line_by_line(monkeypatch) -> None:
    # "※Ø8 +0.015/0 (H7)(#4421)" over "[Ø8 +0.024/+0.015 (p6)(KNOCK PIN)]",
    # read flat as "Ø8" at 0.36: the value is the first line, the second a note.
    upper, lower = "※Ø8 +0.015/0 (H7)(#4421)", "[Ø8 +0.024/+0.015 (p6)(KNOCK PIN)]"
    lines = {"text": f"{upper} {lower}", "confidence": 0.7, "lines": 2, "texts": [upper, lower], "stacked": 2}
    read = []

    def read_lines(*_args, lines_only=False, **_kwargs):
        # A sure read's box is read only for more lines; this one has none.
        read.append(lines_only)
        return None if lines_only else lines

    monkeypatch.setattr(yolo_scan, "read_callout_lines", read_lines)
    _detections(monkeypatch, _box(40, 40), _box(200, 41))
    pipeline = _Pipeline({40: "Ø8", 41: "Ø8"})
    pipeline.confidences = {40: 0.36}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    # The sure "Ø8" is only asked whether its box holds more lines.
    assert read == [False, True]
    region = result["regions"][0]
    assert region["text"] == f"{upper} {lower}"
    assert (region["value"], region["inspection"], region["label"]) == ("※Ø8 +0.015/0", True, "Diameter")
    assert region["annotations"] == ["H7", "#4421", "Ø8 +0.024/+0.015 (p6)(KNOCK PIN)"]
    assert result["regions"][1]["text"] == "Ø8"


def test_an_unsure_fragment_of_lines_that_do_not_read_goes_to_review(monkeypatch) -> None:
    lines = {"text": "Ø8 0((H7) [08 KNOCK", "confidence": 0.5, "lines": 2, "texts": ["Ø8 0((H7)", "[08 KNOCK"], "stacked": 0}
    monkeypatch.setattr(yolo_scan, "read_callout_lines", lambda *a, **k: lines)
    _detections(monkeypatch, _box(40, 40))
    pipeline = _Pipeline({40: "Ø8"})
    pipeline.confidences = {40: 0.36}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert result["regions"] == []
    review = result["review_candidates"]
    assert [(r["text"], r["page_filter_rule"]) for r in review] == [("Ø8 0((H7) [08 KNOCK", "unsure_fragment")]


def _lines_for(monkeypatch, texts):
    """The line reader finding ``texts`` in a box that holds more than one line."""
    read = {"text": " ".join(texts), "confidence": 0.95, "lines": len(texts), "texts": texts, "stacked": 0}
    monkeypatch.setattr(yolo_scan, "read_callout_lines", lambda *a, **k: read)


def test_a_sure_read_of_one_line_takes_the_words_printed_over_it(monkeypatch) -> None:
    # "(ALL AROUND)" over "R2(全周)", read flat as "2" at 0.9.
    _lines_for(monkeypatch, ["(ALL AROUND)", "R2(全周)"])
    _detections(monkeypatch, _box(40, 40))
    pipeline = _Pipeline({40: "2"})
    pipeline.confidences = {40: 0.9}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    region = result["regions"][0]
    assert region["text"] == "(ALL AROUND) R2(全周)"
    assert (region["value"], region["annotations"]) == ("R2", ["ALL AROUND", "全周"])


def test_a_neighbours_glyph_clipped_by_the_box_is_not_a_line_of_the_value(monkeypatch) -> None:
    # The box round "0.76" clips the arrow and digit tops below it: "a".
    _lines_for(monkeypatch, ["a", "-0.76"])
    _detections(monkeypatch, _box(40, 40))
    pipeline = _Pipeline({40: "0.76"})
    pipeline.confidences = {40: 0.9}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["0.76"]


def test_a_revealed_read_that_is_part_of_an_overlapping_read_is_residue():
    """81810200044: the box of "3-※R137.6 +0.05/0" cut its "3"; with that box
    whited out the rest of the "3" was boxed and read "3" at 1.0."""
    from yolo_scan import _revealed_residue

    callout = {"bbox": {"x": 1087, "y": 3295, "width": 274, "height": 88}, "text": "3-※R137.6 +0.05/0"}
    left_over = {"x": 1004, "y": 3278, "width": 111, "height": 100}
    assert _revealed_residue("3", left_over, [callout])
    # crankcase 0.29 touches the 0.36 box it was hidden behind: not residue.
    beside = {"bbox": {"x": 0, "y": 0, "width": 60, "height": 20}, "text": "0.36"}
    assert not _revealed_residue("0.29", {"x": 50, "y": 0, "width": 60, "height": 20}, [beside])
    # The same text far away is not residue either.
    assert not _revealed_residue("3", {"x": 5000, "y": 5000, "width": 40, "height": 40}, [callout])
