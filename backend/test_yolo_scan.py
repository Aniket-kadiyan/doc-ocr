"""Detector-driven page and section scans keep the scan-job contract."""

from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

import callout_detector
import yolo_scan
from callout_detector import Detection


class _Pipeline:
    """Stands in for OcrPipeline: reads come from a text per crop width."""

    def __init__(self, texts: dict[int, str], frames: list[dict] = ()) -> None:
        self.texts = texts
        self.frames = list(frames)
        self.crop_sizes: list[tuple[int, int]] = []

    def _recognize_page_batch(self, crops: list[Image.Image], *, batch_size: int) -> list[dict[str, Any]]:
        self.crop_sizes += [crop.size for crop in crops]
        return [{"text": self.texts.get(crop.width, ""), "confidence": 0.9} for crop in crops]

    def _run_text_detector(self, image: Image.Image) -> list[tuple[float, float, float, float, float]]:
        """Two lines filling the padded note crop's width."""
        return [(12, 12, image.width - 24, 10, 0.9), (12, 30, image.width - 24, 10, 0.9)]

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


def test_a_detected_note_is_read_line_by_line_and_replaces_values_inside(monkeypatch) -> None:
    note = Detection("note", 0.8, cx=300, cy=50, width=200, height=40, angle=0.0)
    _detections(monkeypatch, _box(40, 40), _box(230, 41), note)
    # Every note line crop is the note crop's width less the padding.
    pipeline = _Pipeline({40: "10", 41: "2", 224: "DEBURR ALL EDGES"})

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 100), "white"), layout=_LAYOUT)

    texts = [r["text"] for r in result["regions"]]
    assert texts == ["10", "DEBURR ALL EDGES\nDEBURR ALL EDGES"]
    assert result["regions"][1]["label"] == "General Notes"
