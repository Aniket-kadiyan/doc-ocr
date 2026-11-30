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
        self.stacked: dict[int, str] = {}
        self.frames = list(frames)
        self.crop_sizes: list[tuple[int, int]] = []

    def _recognize_page_batch(self, crops: list[Image.Image], *, batch_size: int) -> list[dict[str, Any]]:
        self.crop_sizes += [crop.size for crop in crops]
        return [{"text": self.texts.get(crop.width, ""), "confidence": 0.9} for crop in crops]

    def _stacked_deviation_read(self, crop: Image.Image, res: dict[str, Any]) -> str | None:
        return self.stacked.get(crop.width)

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


def test_a_number_too_long_for_its_crop_is_re_read_as_stacked_limits(monkeypatch) -> None:
    tall = Detection("dimension", 0.9, cx=40, cy=50, width=40, height=30, angle=0.0)
    wide = Detection("dimension", 0.9, cx=200, cy=50, width=120, height=12, angle=0.0)
    _detections(monkeypatch, tall, wide)
    # "66.16" over "65.41" reads flat as one number; a one-line read is kept.
    pipeline = _Pipeline({40: "66.161", 120: "66.161"})
    pipeline.stacked = {40: "66.16/65.41", 120: "66.16/65.41"}

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 400), "white"), layout=_LAYOUT)

    assert [r["text"] for r in result["regions"]] == ["66.16/65.41", "66.161"]


def test_cancelled_scan_does_not_start_a_stacked_limit_reread(monkeypatch) -> None:
    tall = Detection("dimension", 0.9, cx=40, cy=50, width=40, height=30, angle=0.0)
    _detections(monkeypatch, tall)

    class Cancelled(Exception):
        pass

    cancelled = False
    pipeline = _Pipeline({40: "66.161"})
    recognize = pipeline._recognize_page_batch

    def recognize_and_cancel(*args, **kwargs):
        nonlocal cancelled
        reads = recognize(*args, **kwargs)
        cancelled = True
        return reads

    def check_cancelled():
        if cancelled:
            raise Cancelled

    def no_reread(*args):
        pytest.fail("started another OCR read after cancellation")

    monkeypatch.setattr(pipeline, "_recognize_page_batch", recognize_and_cancel)
    monkeypatch.setattr(pipeline, "_stacked_deviation_read", no_reread)
    with pytest.raises(Cancelled):
        yolo_scan.scan_with_detector(
            pipeline, Image.new("RGB", (400, 400), "white"),
            layout=_LAYOUT, check_cancelled=check_cancelled,
        )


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


def test_a_page_returns_base_and_zoomed_values_only_in_the_final_result(monkeypatch) -> None:
    view = {"x": 100, "y": 100, "width": 100, "height": 100}
    monkeypatch.setattr(yolo_scan, "_view_scopes", lambda image, layout: [view])
    x, y, w, h = yolo_scan._section_region(view, (400, 400))
    zoom = callout_detector.INPUT_SIZE / max(w, h)
    zoomed = Detection("dimension", 0.9, cx=(150 - x) * zoom, cy=(150 - y) * zoom, width=40 * zoom, height=12 * zoom, angle=0.0)
    calls = iter([[_box(300, 41, cy=300)], [zoomed, zoomed]])
    monkeypatch.setattr(callout_detector, "detect", lambda image: next(calls))
    monkeypatch.setattr(yolo_scan, "_hidden_detections", lambda image, found: [])
    progress = []

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "1.5", 41: "20"}),
        Image.new("RGB", (400, 400), "white"),
        layout=_LAYOUT,
        render_region=lambda box, scale: Image.new("RGB", (round(box[2] * scale), round(box[3] * scale)), "white"),
        progress_callback=lambda **p: progress.append(p),
    )

    assert progress[-1]["stage"] == "finalizing"
    assert all("partial_result" not in entry and "regions" not in entry for entry in progress)
    assert [r["text"] for r in result["regions"]] == ["20", "1.5"]


def test_a_box_found_with_the_page_boxes_hidden_is_read_after_them(monkeypatch) -> None:
    """The hidden pass sees the page with every first-pass box painted white."""
    seen = []

    def detect(image):
        seen.append(image.getpixel((40, 50)))
        return [_box(40, 40)] if len(seen) == 1 else [_box(40, 40), _box(200, 42)]

    monkeypatch.setattr(callout_detector, "detect", detect)
    progress = []

    result = yolo_scan.scan_with_detector(
        _Pipeline({40: "10", 42: "0.29"}),
        Image.new("RGB", (400, 100), "black"),
        layout=_LAYOUT,
        progress_callback=lambda **p: progress.append(p),
    )

    assert seen == [(0, 0, 0), (255, 255, 255)]
    assert all("partial_result" not in entry and "regions" not in entry for entry in progress)
    assert [r["text"] for r in result["regions"]] == ["10", "0.29"]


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

    result = yolo_scan.scan_with_detector(pipeline, Image.new("RGB", (400, 100), "white"), layout=_LAYOUT)

    texts = [r["text"] for r in result["regions"]]
    assert texts == ["10", "DEBURR ALL EDGES\nDEBURR ALL EDGES"]
    assert result["regions"][1]["label"] == "General Notes"
