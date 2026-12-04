"""
PaddleOCR pipeline: best digit read + balanced symbol compose.
"""

from __future__ import annotations
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Callable, Iterator as TypingIterator, Mapping, Sequence
import logging
import re

import numpy as np
from PIL import Image

from debug_dump import StepDumper, dump_force, dump_status, should_dump
from config_env import load_runtime_config
from dimension_compose import compose_engineering_dimension
from feature_classifier import classify_feature
from dimension_digits import normalize_cad_number_string
from image_preprocess import (
    bbox_from_oriented_to_original,
    is_vertical_dimension,
    pad_image,
    prepare_primary_ocr_variant,
    prepare_ocr_variants,
    primary_oriented,
    sharpen_rgb,
    upscale_min_edge,
    clahe_rgb,
)
from inference_gate import InferenceCapacityGate, get_inference_gate
from run_report import StepHandle, current_run, model_identity, step, trace_span
from ocr_model_pool import OcrModelBundlePool
from ocr_runtime import (
    PaddleRuntimeInfo,
    configured_device_label,
    configured_ocr_device,
    effective_device,
    is_gpu_device,
    probe_paddle_runtime,
    validate_configured_device,
)
from paddle_parse import (
    PaddleLine,
    extract_paddle_detection_boxes,
    extract_paddle_detection_regions,
    extract_paddle_lines,
    extract_text_orientation_result,
    extract_text_recognition_result,
)
from symbol_normalize import fix_engineering_symbols_light
from symbol_regions import enlarge_zone, split_symbol_zones
from symbol_vision import (
    DetectedSymbols,
    detect_prefix_from_ocr_text,
    detect_symbols,
    merge_symbol_scores,
    symbols_to_dict,
)

logger = logging.getLogger(__name__)

_PADDLE_MODELS = {
    "text_detector": "PP-OCRv5_mobile_det",
    "text_recognizer": "PP-OCRv6_medium_rec",
    "text_line_orientation": "PP-LCNet_x1_0_textline_ori",
}

# Identifies the OCR package the running backend actually loaded, surfaced on
# /health. The backend imports these modules once at startup, so editing them
# changes nothing until `npm run ocr-api` is restarted -- and a scan from a
# stale process is indistinguishable from a scan that found nothing, which has
# cost real debugging time. Bump this whenever scan behaviour changes.
OCR_CHANGESET_ID = "mvp2-model-based-scan-accuracy"
#: A section-scan value read below this confidence is excluded rather than
#: ballooned. See the gate in ``segment`` for the measurement behind it.
SECTION_MIN_CONFIDENCE = 0.6


def _final_scan_counts(
    regions: Sequence[Mapping[str, Any]],
    review_candidates: Sequence[Mapping[str, Any]],
    candidate_outcomes: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Count one scan only after every replacement and merge has finished.

    ``candidate_outcomes`` is the audit trail for the detector's original
    objects. Its eligible and review entries may have since been deduplicated,
    grouped, removed as cross-direction fragments, or replaced by notes/GD&T.
    Only excluded outcomes remain final objects from that list; the final
    eligible and review objects are the two explicit collections.
    """

    excluded = [
        outcome
        for outcome in candidate_outcomes
        if outcome.get("state") == "excluded"
    ]
    final_objects = [*regions, *review_candidates, *excluded]

    def was_recognized(item: Mapping[str, Any]) -> bool:
        if "recognized" in item:
            return bool(item.get("recognized"))
        return bool(str(item.get("text") or "").strip())

    eligible_count = len(regions)
    review_count = len(review_candidates)
    excluded_count = len(excluded)
    detected_count = len(final_objects)
    recognized_count = sum(was_recognized(item) for item in final_objects)
    unread_count = detected_count - recognized_count

    if detected_count != eligible_count + excluded_count + review_count:
        raise AssertionError("Every detected scan object must have one final state")
    if detected_count != recognized_count + unread_count:
        raise AssertionError("Every detected scan object must be recognized or unread")

    return {
        "detected_count": detected_count,
        "recognized_count": recognized_count,
        "eligible_count": eligible_count,
        "excluded_count": excluded_count,
        "review_count": review_count,
        "unread_count": unread_count,
    }

LINE_THRESHOLD = 15
# A single callout is wider than it is tall; a stacked pair is not. Used to
# spot a fused read whose text collapsed to one value and hid the second.
_PAGE_SPLIT_LINE_RATIO = 0.35
# Long edge a slanted-callout neighbourhood is enlarged to before it is read.
_ANGLED_MIN_EDGE = 700
# A crop at least this much taller than it is wide might be upright text seen
# sideways, so the page route reads it both ways and keeps the better answer.
# Well below the 1.35 ratio ``is_vertical_dimension`` needs, because a one or
# two glyph quarter-turn callout is close to square and that test calls it
# horizontal.
ROTATED_READING_RATIO = 0.8
# ...but only for a crop compact enough to be one callout. A sheet's margin
# boilerplate is a 38x566 strip of vertical prose: read along its own
# direction it returns nothing, and read across it returns a short confident
# number like "207" -- which, being a complete value, then outranks the empty
# read. Eighteen of those reached one sheet's review queue. A strip that long
# is a line of text, and the single oriented read it had before is right.
ROTATED_READING_MAX_ASPECT = 6.0
# Paddle confidence is expressed from 0.0 to 1.0.
# This comparison is intentionally strict: exactly 0.95 continues.
EARLY_ACCEPT_CONFIDENCE = 0.95

# If visual Ø detection is close to its 0.32 acceptance threshold, use the
# dedicated prefix OCR as a second opinion.
PREFIX_RECHECK_PHI_SCORE = 0.20

# Oversized-cluster refinement is a best-effort accuracy improvement. It must
# never expand into unbounded OCR work during a whole-page scan.
GROUPING_MAX_REFINEMENTS = 8

# Height one table row is rescaled to before a reference table is recognised,
# and how many ruled tables one reference-points call may read. The sheet that
# set both carries five ruled grids and finds its coordinate table in the
# first one read.
TABLE_READ_ROW_HEIGHT = 30.0
MAX_TABLES_READ = 6

# How much of a sheet one notes paragraph may cover and still be allowed to
# suppress the balloons inside it. The two blocks on the sheet this was
# measured on cover 2.7% and 1.7%, so the cap is far away; it exists only so
# that a block which grew wrong cannot delete a drawing's worth of values.
NOTES_MAX_PAGE_FRACTION = 0.25


def sort_reading_order(
    items: list[PaddleLine],
    vertical: bool,
) -> list[PaddleLine]:
    if vertical:
        return sorted(items, key=lambda x: x[2])
    return sorted(
        items,
        key=lambda x: (round(x[2] / LINE_THRESHOLD), x[1]),
    )


def assemble_paddle_lines(
    result: Any,
    force_vertical: bool = False,
) -> tuple[str, float, list[dict[str, Any]]]:
    parsed = extract_paddle_lines(result)
    if not parsed:
        return "", 0.0, []

    confidences = [p[5] for p in parsed]
    avg_h = sum(p[4] for p in parsed) / len(parsed)
    avg_w = sum(p[3] for p in parsed) / len(parsed)
    vertical = force_vertical or (avg_h > avg_w * 2.5)
    ordered = sort_reading_order(parsed, vertical)

    words = [
        {
            "text": t,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "confidence": c,
            # The detector's four corners. They carry the line's angle, which
            # the rect above cannot, and the angled-callout pass groups a
            # slanted value with its deviation using them.
            "polygon": poly,
        }
        for t, x, y, w, h, c, poly in ordered
    ]

    raw = (
        "".join(w["text"].strip() for w in words)
        if vertical
        else " ".join(w["text"].strip() for w in words)
    )

    conf = sum(confidences) / len(confidences) if confidences else 0.0
    return fix_engineering_symbols_light(raw), conf, words


# ── Drawing NOTES block ────────────────────────────────────────────────────
# One numbered note line: "1.MAT'L GRADE…", "2) HOT DIP…". The marker must be
# followed by a letter, so a decimal callout (".12R", "1.5") can never match.
# The "." or ")" separator is REQUIRED here. Simply making it optional was
# tried and is a regression: it turns ordinary lines into false markers.
# A comma counts as the separator: a scanned "3." with a heavy dot is read as
# "3," often enough that LP58 lost its whole list over it. It still needs
# the letter after it, so a thousands figure ("1,326") never matches.
_NOTE_POINT_RE = re.compile(r"^\s*(\d{1,2})\s*[.,)]\s*[A-Za-z]")

# Plenty of drawing offices number their notes with no separator at all —
# "1 UNSPECIFIED BENDING RADIUS OF PIPE IS". Admitting that shape needs a
# narrower test than "digit then letter", because "2 PLACES" and "4 HOLES"
# are callouts, not notes: the marker has to be followed by a word of three
# or more letters AND then by something else, which is prose and not a count.
# `[^\W\d_]` is a letter in any script, so a Japanese note block matches too.
_NOTE_POINT_PROSE_RE = re.compile(r"^\s*(\d{1,2})\s+[^\W\d_]{3,}\s+\S")

# A marker recognised as its own box, with the note's text in a separate box
# beside it. Wide-set CJK note blocks come back this way, the detector having
# nothing to bridge the gap between the number and the first character.
_NOTE_MARKER_ONLY_RE = re.compile(r"^\s*(\d{1,2})\s*[.,)]?\s*$")

# How many climbing markers each shape has to produce before the block is
# believed. The punctuated shape is distinctive enough on its own; the two
# looser shapes have to show a longer list, because that is the evidence that
# replaces the separator they are missing.
_NOTE_MIN_POINTS = 2
_NOTE_MIN_POINTS_UNPUNCTUATED = 3

# A numbered list is a COLUMN: its markers hang off one left edge. Markers
# that do not share one are not a list, they are separate things that each
# happen to start with a number — a row of lone dimension values beside a
# word apiece will otherwise assemble into one "note" the width of the
# sheet. Measured against the marker height so it holds at any resolution.
_NOTE_MARKER_COLUMN_TOLERANCE = 1.5

# One numbered marker: its index among the detection boxes, the marker box,
# the number it carries, and the marker joined to its text. The last is the
# marker box itself unless the two were detected separately, and it is what
# the block's bounds are measured from.
_NotePoint = tuple[int, dict[str, Any], int, dict[str, Any]]
# The block's own heading. PaddleOCR reads the CAD "O" as a zero often enough
# on these sheets that both spellings are accepted.
_NOTES_HEADING_RE = re.compile(r"^\s*N[O0]TES?\s*[:.\-]?\s*$", re.I)

# Note re-reads are taken with a line about this many pixels tall: two sizes,
# because sheets differ in which one the recogniser reads best.
NOTE_REREAD_LINE_PX = (28.0, 40.0)

# A detection box below this confidence is too unsure to steer how lines and
# paragraphs are grouped; it would bridge two notes or split one.
NOTE_MIN_FRAGMENT_CONFIDENCE = 0.5

# Vertical text: boxes at least this many times taller than wide, in clusters
# of at least this many, are re-read turned. The turned read must beat the
# upright scraps by this factor to replace them.
ROTATED_TEXT_MIN_ASPECT = 1.8
ROTATED_TEXT_REACH = 3.0

# A wide detection box whose text is this sparse for its width (characters per
# box-height of width) is a misread: "THNDIA" across a 1209px line. Real text
# runs at 1.5 to 2.
GARBLED_TEXT_DENSITY = 0.6
GARBLED_MIN_CONFIDENCE = 0.75
# Targeted re-reads per page, so a sheet of garbage cannot cost minutes.
NOTE_BOX_REPAIR_LIMIT = 24
ROTATED_TEXT_MIN_BOXES = 3
ROTATED_TEXT_GAIN = 1.5


def strip_note_debris(text: str) -> str:
    """
    A detection box's text with the recogniser's stray foreign glyphs removed.

    Only from text that is otherwise Latin: the recogniser emits a CJK glyph
    for a stroke it cannot resolve, but a Japanese note block is CJK
    throughout, and stripping it the way a dimension read is stripped
    (``strip_foreign_glyphs``) would erase the whole note.
    """
    from segment_quality import strip_foreign_glyphs

    text = (text or "").strip()
    letters = [c for c in text if c.isalpha()]
    foreign = sum(1 for c in letters if ord(c) >= 0x2E80)
    if letters and foreign < 0.3 * len(letters):
        return strip_foreign_glyphs(text).strip()
    return text

# Words that belong to the title block or the revision table, never to the prose
# of a general note. On a real sheet the title block starts TEN PIXELS under the
# last note line, so no distance rule can separate them — the boundary has to be
# recognised by what the text says.
_TITLE_BLOCK_WORDS_RE = re.compile(
    r"\b(TOLERANCES?|DWG|DRAWN|CHECKED|APPROVED|SCALE|SHEET|UNITS?"
    r"|FRACTION|DECIMAL|REVISIONS|DESCRIPTION|ZONE|INCHES|MILLIMETERS)\b",
    re.I,
)


def _inside_border(bbox: Mapping[str, float], border: Any | None) -> bool:
    """True unless `bbox`'s centre lies outside the drawing border."""

    return border is None or _centre_inside(bbox, border.to_dict())


def _centre_inside(inner: Mapping[str, float], outer: Mapping[str, float]) -> bool:
    """True when `inner`'s centre falls within `outer`.

    Centre rather than overlap: a note line's box routinely pokes a pixel or
    two past the paragraph the block assembled, and an overlap test would let
    it survive as a balloon on the strength of that pixel.
    """

    centre_x = float(inner["x"]) + float(inner["width"]) / 2
    centre_y = float(inner["y"]) + float(inner["height"]) / 2
    return (
        float(outer["x"]) <= centre_x <= float(outer["x"]) + float(outer["width"])
        and float(outer["y"]) <= centre_y <= float(outer["y"]) + float(outer["height"])
    )


def _covers_digits(whole: str, part: str) -> bool:
    """
    True when ``part``'s digits all appear in ``whole``, in order.

    A subsequence rather than a substring: the upright pass may read a
    deviation pair in a different order from the levelled pass (``Ø33-0.05``
    against ``Ø33-0.1-0.05``), and that is still the same callout.
    """
    if not part:
        return False
    it = iter(whole)
    return all(c in it for c in part)


def _share_inside(inner: Mapping[str, float], outer: Mapping[str, float]) -> float:
    """The fraction of ``inner``'s area that lies within ``outer``."""

    width = min(inner["x"] + inner["width"], outer["x"] + outer["width"]) - max(
        inner["x"], outer["x"]
    )
    height = min(inner["y"] + inner["height"], outer["y"] + outer["height"]) - max(
        inner["y"], outer["y"]
    )
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max(inner["width"] * inner["height"], 1.0)


def _levelled_min_aspect(text: str) -> float:
    """
    How elongated a levelled read's ink must be to count as a line of text.

    A long callout is plainly a line, but a short one is not much longer than
    it is tall, and the dimension line it sits on adds to its height. On
    129E01 "R19" and "R4.5" read at 0.98+ came back 1.47–1.59 long, under
    the flat 1.8 that used to apply to every read, and both were dropped.
    So the bar rises with the glyph count: points and spaces are too narrow
    to lengthen the ink, and two glyphs still need 1.3 to be told from a
    patch of the part.
    """

    glyphs = sum(1 for char in text if not char.isspace() and char not in ".,")
    return min(1.8, max(1.3, 0.45 * glyphs))


class OcrPipeline:
    def __init__(
        self,
        inference_gate: InferenceCapacityGate | None = None,
    ) -> None:
        self._inference_gate = inference_gate or get_inference_gate()
        self._configured_device = configured_ocr_device()
        self._paddle_runtime = PaddleRuntimeInfo()
        self._paddle = None
        self._paddle_available = False
        self._paddle_api = 0  # 3 = PaddleOCR 3.x (.predict), 2 = 2.x (.ocr)
        self._text_detector = None
        self._text_detector_available = False
        self._text_recognizer = None
        self._text_recognizer_available = False
        self._text_orientation = None
        self._text_orientation_available = False
        self._page_batch_recognition_available = False
        self._paddle_version = "unknown"
        self._init_errors: list[str] = []
        self._model_pool: OcrModelBundlePool | None = None
        self._requested_model_bundle_count = 1
        self._loaded_model_bundle_count = 0
        self._model_bundle_load_errors: list[str] = []
        self._loaded = False

    def load(self, model_bundle_count: int = 1) -> None:
        """Load and validate the requested number of independent bundles."""

        if self._loaded:
            return
        if not 1 <= model_bundle_count <= 8:
            raise ValueError("model_bundle_count must be between 1 and 8")
        self._requested_model_bundle_count = model_bundle_count
        self._load_paddle()
        bundles: list[OcrPipeline] = []
        if self._paddle_available:
            bundles.append(self)
            expected_signature = self._bundle_signature()
            for bundle_number in range(2, model_bundle_count + 1):
                candidate = OcrPipeline(
                    inference_gate=InferenceCapacityGate(1)
                )
                candidate._load_paddle()
                if (
                    candidate._paddle_available
                    and candidate._bundle_signature() == expected_signature
                ):
                    bundles.append(candidate)
                    continue

                details = "; ".join(candidate._init_errors) or (
                    "loaded components do not match bundle 1"
                )
                self._model_bundle_load_errors.append(
                    f"Bundle {bundle_number} was not added: {details}"
                )
                # A load failure is commonly exhausted GPU/CPU memory. Do not
                # make the condition worse by attempting further instances.
                break
        else:
            details = "; ".join(self._init_errors) or "PaddleOCR unavailable"
            self._model_bundle_load_errors.append(
                f"Bundle 1 was not added: {details}"
            )

        self._loaded_model_bundle_count = len(bundles)
        if bundles:
            self._model_pool = OcrModelBundlePool(bundles)
            self._inference_gate = self._model_pool.inference_gate
        else:
            self._inference_gate = InferenceCapacityGate(0)
        self._loaded = True

    def _bundle_signature(self) -> tuple[Any, ...]:
        """Capabilities that must match before a bundle joins the pool."""

        return (
            self._paddle_api,
            self._paddle_version,
            effective_device(self._configured_device, self._paddle_runtime),
            self._text_detector_available,
            self._text_recognizer_available,
            self._text_orientation_available,
            self._page_batch_recognition_available,
        )

    @property
    def inference_capacity(self) -> int:
        return self._loaded_model_bundle_count

    @property
    def inference_gate(self) -> InferenceCapacityGate:
        return self._inference_gate

    @contextmanager
    def _lease_model_bundle(
        self,
        operation: str,
    ) -> TypingIterator[OcrPipeline]:
        if current_run() is None:
            with self._lease_bundle(operation) as bundle:
                yield bundle
            return
        name = _PADDLE_MODELS.get(operation, f"PaddleOCR {self._paddle_version} pipeline")
        device = effective_device(self._configured_device, self._paddle_runtime)
        with model_identity(name, device), self._lease_bundle(operation) as bundle:
            yield bundle

    @contextmanager
    def _lease_bundle(self, operation: str) -> TypingIterator[OcrPipeline]:
        model_pool = getattr(self, "_model_pool", None)
        if model_pool is not None:
            with model_pool.lease(operation) as bundle:
                yield bundle
            return
        inference_gate = getattr(self, "_inference_gate", None)
        if inference_gate is None:
            # Several pure algorithm tests intentionally construct a pipeline
            # with ``object.__new__`` and attach fake model modules. Production
            # instances always run __init__ and therefore always have a gate.
            yield self
            return
        with inference_gate.slot(operation):
            yield self

    def _device_kwargs(self) -> dict[str, str]:
        """Pass a device only when the operator explicitly selected one."""

        if self._configured_device is None:
            return {}
        return {"device": self._configured_device}

    def _load_paddle(self) -> None:
        try:
            import paddle  # type: ignore
            import paddleocr  # type: ignore
            from paddleocr import PaddleOCR  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self._init_errors.append(f"PaddleOCR import: {exc}")
            return

        ver = str(getattr(paddleocr, "__version__", "0"))
        self._paddle_version = ver

        self._paddle_runtime = probe_paddle_runtime(paddle)
        device_error = validate_configured_device(
            self._configured_device,
            self._paddle_runtime,
        )
        if device_error:
            self._init_errors.append(device_error)
            return

        # Detect the API by VERSION, not by probing the constructor: PaddleOCR
        # 2.7.x silently swallows unknown 3.x kwargs, so a try/except on the
        # constructor would mis-detect 2.x as 3.x and then call .predict()
        # (which doesn't exist on 2.x) — yielding empty results.
        major_part = ver.split(".", 1)[0]
        major = int(major_part) if major_part.isdigit() else 0
        is_3x = major >= 3 and hasattr(PaddleOCR, "predict")

        if is_3x:
            try:
                
                self._paddle = PaddleOCR(
                    lang="en",
                    **self._device_kwargs(),

                    # The UI sends tightly cropped CAD dimensions, not full documents.
                    # Running these document-level models adds latency without helping OCR.
                    text_detection_model_name=_PADDLE_MODELS["text_detector"],
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    
                    # Handle crops rotated by 0°, 90°, 180°, or 270°.
                    #use_doc_orientation_classify=True,

                    # Retain text-line orientation for the current POC.
                    use_textline_orientation=True,
                    text_det_thresh=0.2,
                    text_det_box_thresh=0.4,
                )
                self._paddle_api = 3
                self._paddle_available = True
                self._load_text_detector(paddleocr)
                self._load_page_recognition_models(paddleocr)
                self._paddle_runtime = probe_paddle_runtime(paddle)
                return
            except Exception as exc:  # noqa: BLE001
                self._init_errors.append(f"PaddleOCR 3.x: {exc}")
                # Version detection already established that this is 3.x.
                # Never hide a bad GPU/device configuration by retrying the
                # same package with legacy 2.x constructor arguments.
                return

        # PaddleOCR 2.x.
        try:
            kwargs: dict[str, Any] = {
                "use_angle_cls": True,
                "lang": "en",
                "show_log": False,
            }
            if self._configured_device is not None:
                kwargs["use_gpu"] = is_gpu_device(self._configured_device)
                if is_gpu_device(self._configured_device):
                    device_parts = self._configured_device.split(":", 1)
                    if len(device_parts) == 2 and device_parts[1].isdigit():
                        kwargs["gpu_id"] = int(device_parts[1])
            try:
                self._paddle = PaddleOCR(
                    **kwargs,
                    det_db_thresh=0.2,
                    det_db_box_thresh=0.4,
                    rec_batch_num=6,
                )
            except TypeError:
                self._paddle = PaddleOCR(**kwargs)
            self._paddle_api = 2
            self._paddle_available = True
        except Exception as exc:  # noqa: BLE001
            self._init_errors.append(f"PaddleOCR 2.x: {exc}")

    def _load_text_detector(self, paddleocr_module: Any) -> None:
        """Load PaddleOCR 3.x's standalone detector for auto-balloon scans."""

        detector_class = getattr(paddleocr_module, "TextDetection", None)
        if detector_class is None:
            self._init_errors.append(
                "PaddleOCR TextDetection module is unavailable; "
                "auto-ballooning will use the reduced compatibility path"
            )
            return

        try:
            self._text_detector = detector_class(
                model_name=_PADDLE_MODELS["text_detector"],
                thresh=0.2,
                box_thresh=0.4,
                **self._device_kwargs(),
            )
            self._text_detector_available = True
        except Exception as exc:  # noqa: BLE001
            self._init_errors.append(f"PaddleOCR TextDetection: {exc}")

    def _load_page_recognition_models(self, paddleocr_module: Any) -> None:
        """Load reusable recognition-only modules for whole-page batches."""

        recognizer_class = getattr(paddleocr_module, "TextRecognition", None)
        orientation_class = getattr(
            paddleocr_module,
            "TextLineOrientationClassification",
            None,
        )
        if recognizer_class is None or orientation_class is None:
            self._init_errors.append(
                "PaddleOCR standalone TextRecognition/TextLineOrientationClassification "
                "modules are unavailable"
            )
            return

        try:
            self._text_recognizer = recognizer_class(
                model_name=_PADDLE_MODELS["text_recognizer"],
                **self._device_kwargs(),
            )
            self._text_recognizer_available = True
        except Exception as exc:  # noqa: BLE001
            self._init_errors.append(f"PaddleOCR TextRecognition: {exc}")

        try:
            self._text_orientation = orientation_class(
                model_name=_PADDLE_MODELS["text_line_orientation"],
                **self._device_kwargs(),
            )
            self._text_orientation_available = True
        except Exception as exc:  # noqa: BLE001
            self._init_errors.append(
                f"PaddleOCR TextLineOrientationClassification: {exc}"
            )

        self._page_batch_recognition_available = bool(
            self._text_recognizer_available
            and self._text_orientation_available
        )

    @property
    def status(self) -> dict[str, Any]:
        return {
            "ocr_changeset": OCR_CHANGESET_ID,
            "paddleocr": self._paddle_available,
            "paddleocr_version": self._paddle_version,
            "paddleocr_api": self._paddle_api,
            "ocr_device_requested": configured_device_label(
                self._configured_device
            ),
            "ocr_device_effective": effective_device(
                self._configured_device,
                self._paddle_runtime,
            ),
            "paddle_global_device": self._paddle_runtime.global_device,
            "paddle_cuda_compiled": self._paddle_runtime.cuda_compiled,
            "paddle_available_devices": list(
                self._paddle_runtime.available_devices
            ),
            "paddle_device_probe_error": self._paddle_runtime.probe_error,
            "document_orientation_classify": False,
            "document_unwarping": False,
            "text_detector": self._text_detector_available,
            "text_recognizer": self._text_recognizer_available,
            "text_line_orientation": self._text_orientation_available,
            "page_batch_recognition": self._page_batch_recognition_available,
            "auto_balloon_detection_mode": (
                "detector_only"
                if self._text_detector_available
                else "reduced_ocr_compatibility"
            ),
            "trocr": False,
            "symbol_vision": True,
            "errors": self._init_errors,
            "model_pool": {
                "requested": self._requested_model_bundle_count,
                "loaded": self._loaded_model_bundle_count,
                "failed": max(
                    0,
                    self._requested_model_bundle_count
                    - self._loaded_model_bundle_count,
                ),
                "load_errors": list(self._model_bundle_load_errors),
                **(
                    self._model_pool.status()
                    if self._model_pool is not None
                    else {
                        "loaded_bundles": 0,
                        "leased_bundles": 0,
                        "available_bundles": 0,
                    }
                ),
            },
        }

    def _predict_3x(self, arr: np.ndarray) -> Any:
        """Run PaddleOCR 3.x; paddle_parse normalizes its Result objects."""
        with self._lease_model_bundle("paddleocr_pipeline") as bundle:
            result = bundle._paddle.predict(arr)
            return list(result) if isinstance(result, Iterator) else result

    def _predict_2x(self, arr: np.ndarray, *, det: bool) -> Any:
        """Run PaddleOCR 2.x while preserving its keyword fallback."""

        with self._lease_model_bundle("paddleocr_pipeline") as bundle:
            try:
                return (
                    bundle._paddle.ocr(arr, cls=True)
                    if det
                    else bundle._paddle.ocr(arr, det=False, cls=True)
                )
            except TypeError:
                # Older 2.x builds do not accept every optional keyword.
                return bundle._paddle.ocr(arr)

    def _predict_text_detector(self, arr: np.ndarray) -> Any:
        """Run the standalone PaddleOCR detector without recognition."""

        # The image has already been deliberately bounded/upscaled by the
        # adaptive caller. Override the model's generic document limit so it
        # does not silently downscale a 2400px engineering drawing again.
        with self._lease_model_bundle("text_detector") as bundle:
            result = bundle._text_detector.predict(
                arr,
                batch_size=1,
                limit_side_len=max(arr.shape[:2]),
                limit_type="max",
            )
            return list(result) if isinstance(result, Iterator) else result

    def _run_text_detector(
        self,
        image: Image.Image,
    ) -> list[tuple[float, float, float, float, float]]:
        """Return detector-only boxes in the supplied image coordinates."""

        if not self._text_detector_available or self._text_detector is None:
            raise RuntimeError("The standalone PaddleOCR text detector is unavailable")
        try:
            result = self._predict_text_detector(np.asarray(image.convert("RGB")))
        except Exception as exc:
            raise RuntimeError(
                f"PaddleOCR {self._paddle_version} detector-only inference failed: {exc}"
            ) from exc
        return extract_paddle_detection_boxes(result)

    def _run_text_detector_regions(
        self,
        image: Image.Image,
    ) -> list[dict[str, Any]]:
        """Return standalone detector boxes with their source polygons."""

        if not self._text_detector_available or self._text_detector is None:
            raise RuntimeError("The standalone PaddleOCR text detector is unavailable")
        try:
            result = self._predict_text_detector(np.asarray(image.convert("RGB")))
        except Exception as exc:
            raise RuntimeError(
                f"PaddleOCR {self._paddle_version} detector-only inference failed: {exc}"
            ) from exc
        return extract_paddle_detection_regions(result)

    @staticmethod
    def _module_inputs(images: list[Image.Image]) -> list[np.ndarray]:
        return [np.asarray(image.convert("RGB")) for image in images]

    def _predict_text_orientations(
        self,
        images: list[Image.Image],
        *,
        batch_size: int,
    ) -> list[tuple[int, float]]:
        if (
            not getattr(self, "_text_orientation_available", False)
            or self._text_orientation is None
        ):
            raise RuntimeError(
                "Whole-page auto-ballooning requires PaddleOCR's standalone "
                "text-line orientation model"
            )
        try:
            inputs = self._module_inputs(images)
            with self._lease_model_bundle("text_line_orientation") as bundle:
                output = list(
                    bundle._text_orientation.predict(
                        input=inputs,
                        batch_size=batch_size,
                    )
                )
        except Exception as exc:
            raise RuntimeError(
                "PaddleOCR standalone text-line orientation inference failed: "
                f"{exc}"
            ) from exc
        if len(output) != len(images):
            raise RuntimeError(
                "PaddleOCR text-line orientation returned "
                f"{len(output)} results for {len(images)} crops"
            )
        return [extract_text_orientation_result(item) for item in output]

    def _predict_text_recognition(
        self,
        images: list[Image.Image],
        *,
        batch_size: int,
    ) -> list[tuple[str, float]]:
        if (
            not getattr(self, "_text_recognizer_available", False)
            or self._text_recognizer is None
        ):
            raise RuntimeError(
                "Whole-page auto-ballooning requires PaddleOCR's standalone "
                "text recognition model"
            )
        try:
            inputs = self._module_inputs(images)
            with self._lease_model_bundle("text_recognizer") as bundle:
                output = list(
                    bundle._text_recognizer.predict(
                        input=inputs,
                        batch_size=batch_size,
                    )
                )
        except Exception as exc:
            raise RuntimeError(
                "PaddleOCR standalone text recognition inference failed: "
                f"{exc}"
            ) from exc
        if len(output) != len(images):
            raise RuntimeError(
                "PaddleOCR text recognition returned "
                f"{len(output)} results for {len(images)} crops"
            )
        return [extract_text_recognition_result(item) for item in output]

    def _recognize_page_batch(
        self,
        crops: list[Image.Image],
        *,
        batch_size: int,
        profile: str = "batch_recognition",
        reading_hints: Sequence[int | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Orient and recognize a crop batch without running text detection.

        ``reading_hints`` is the rotation the detector's own evidence favours
        for each crop, where it has an opinion. It settles the case merit
        cannot: both readings of a turned "10" are real numbers, so neither
        the grammar nor the confidence can tell "10" from "01".
        """

        if not getattr(self, "_page_batch_recognition_available", False):
            raise RuntimeError(
                "Whole-page auto-ballooning requires standalone PaddleOCR "
                "orientation and recognition models; the slow full-pipeline "
                "fallback is intentionally disabled"
            )
        if not crops:
            return []

        from dimension_digits import correct_numeric_confusables
        from page_value_filters import (
            is_complete_engineering_value,
            normalize_page_value_text,
        )

        def prepare(crop: Image.Image, *, orient: bool) -> Image.Image:
            """Prepare one crop, turning it only when asked to.

            The crop goes to the line recogniser as cut, with no extra white
            border. That recogniser has no detector in front of it: it scales
            the whole image to one text-line height, so the 36px pad the
            full-pipeline variants add shrank a 40px callout to a third of the
            line and it came back as noise -- 1 of 81 values on 2H-G772 read
            right padded, 65 of 81 read right as cut.
            """

            oriented = primary_oriented(crop) if orient else crop
            if profile == "recovery_expanded_sharp":
                return sharpen_rgb(oriented)
            return clahe_rgb(oriented)

        # Read a crop both ways whenever its shape cannot say which way the
        # text runs. The ratio test alone cannot: a quarter-turn "10" beside a
        # dimension line is 54x62, taller than it is wide but nowhere near the
        # 1.35 that test wants, so it was handed to the recogniser lying on its
        # side and came back as "o" at 0.29 against "10" at 0.99 the right way
        # up. A plainly horizontal line, and a strip of prose too long to be
        # one callout, each keep the single oriented read they had before.
        def direction_is_open(crop: Image.Image) -> bool:
            long_edge = max(crop.width, crop.height)
            short_edge = max(min(crop.width, crop.height), 1)
            return (
                crop.height > crop.width * ROTATED_READING_RATIO
                and long_edge / short_edge <= ROTATED_READING_MAX_ASPECT
            )

        hypotheses: list[tuple[int, int, Image.Image]] = []
        for index, crop in enumerate(crops):
            open_direction = direction_is_open(crop)
            hypotheses.append((index, 0, prepare(crop, orient=not open_direction)))
            if open_direction:
                turned = crop.rotate(
                    -90,
                    expand=True,
                    fillcolor=(255, 255, 255),
                )
                hypotheses.append((index, 90, prepare(turned, orient=False)))

        prepared = [image for _index, _rotation, image in hypotheses]
        orientations = self._predict_text_orientations(
            prepared,
            batch_size=batch_size,
        )
        oriented_images = [
            image.rotate(180, expand=False, fillcolor=(255, 255, 255))
            if degrees == 180
            else image
            for image, (degrees, _score) in zip(prepared, orientations)
        ]
        recognized = self._predict_text_recognition(
            oriented_images,
            batch_size=batch_size,
        )

        by_crop: list[list[dict[str, Any]]] = [[] for _ in crops]
        for (
            (index, reading_rotation, _prepared),
            (raw_text, confidence),
            (degrees, orientation_score),
        ) in zip(hypotheses, recognized, orientations):
            crop = crops[index]
            fixed, corrected = correct_numeric_confusables(raw_text)
            text_hints = detect_prefix_from_ocr_text(fixed)
            composed = compose_engineering_dimension(
                fixed,
                crop,
                text_hints,
            )
            text = fix_engineering_symbols_light(composed.text).strip()
            by_crop[index].append(
                {
                    "text": text,
                    "raw_ocr": raw_text,
                    "confidence": float(confidence),
                    "confusable_corrected": bool(corrected),
                    "agreement": 1.0 if text else 0.0,
                    # Confidence and orientation quality help rank alternative
                    # reads; they are not approval gates for a usable value.
                    "needs_review": False,
                    "type": composed.kind,
                    "engine": "paddleocr+compose"
                    if composed.applied
                    else "paddleocr",
                    "orientation": (
                        "vertical" if is_vertical_dimension(crop) else "horizontal"
                    ),
                    # The box stays axis-aligned in page pixels; only the text
                    # inside it was turned, so the geometry this feeds is
                    # unaffected. The direction that won is reported beside it.
                    "rotation": 0,
                    "reading_rotation_cw": reading_rotation,
                    "symbols_detected": symbols_to_dict(text_hints),
                    "orientation_correction": degrees,
                    "orientation_confidence": float(orientation_score),
                    "ocr_profile": profile,
                }
            )

        def reading_rank(
            result: dict[str, Any],
            hint: int | None,
        ) -> tuple[float, float, float, float]:
            """Rank one direction's read: a real value, the detector, then confidence."""

            text = str(result.get("text") or "")
            complete = is_complete_engineering_value(
                normalize_page_value_text(text)
            )
            favoured = (
                hint is not None
                and int(result.get("reading_rotation_cw") or 0) == hint
            )
            return (
                1.0 if complete else 0.0,
                1.0 if text else 0.0,
                1.0 if favoured else 0.0,
                float(result.get("confidence") or 0.0),
            )

        results: list[dict[str, Any]] = []
        for index, reads in enumerate(by_crop):
            if not reads:
                raise RuntimeError(
                    "Page recognition produced no reading for a crop"
                )
            hint = (
                reading_hints[index]
                if reading_hints is not None and index < len(reading_hints)
                else None
            )
            # Stable: an unturned read keeps a remaining tie, because it is
            # listed first and ``max`` returns the earliest of equal keys.
            results.append(max(reads, key=lambda read: reading_rank(read, hint)))
        return results

    def _run_paddle(
        self,
        image: Image.Image,
        det: bool = True,
        *,
        timing_label: str | None = None,
        timings: list[dict[str, Any]] | None = None,
    ) -> tuple[str, float, list]:
        """
        Run one PaddleOCR prediction.

        When ``timings`` is supplied, the complete wall-clock time for the pass is
        appended to it. This includes image conversion, inference and result parsing.
        """
        if not self._paddle_available or self._paddle is None:
            return "", 0.0, []

        started = perf_counter()

        try:
            arr = np.array(image.convert("RGB"))

            if self._paddle_api == 3:
                try:
                    result: Any = self._predict_3x(arr)
                except Exception as exc:
                    raise RuntimeError(
                        f"PaddleOCR {self._paddle_version} inference failed "
                        f"(API {self._paddle_api}, det={det}): {exc}"
                    ) from exc
            else:
                try:
                    result = self._predict_2x(arr, det=det)
                except Exception as exc:
                    raise RuntimeError(
                        f"PaddleOCR {self._paddle_version} inference failed "
                        f"(API {self._paddle_api}, det={det}): {exc}"
                    ) from exc

            try:
                return assemble_paddle_lines(result, force_vertical=False)
            except Exception as exc:
                raise RuntimeError(
                    f"PaddleOCR {self._paddle_version} result parsing failed "
                    f"(API {self._paddle_api}, det={det}): {exc}"
                ) from exc
        finally:
            if timings is not None:
                timings.append(
                    {
                        "stage": timing_label or "paddle",
                        "elapsed_ms": round(
                            (perf_counter() - started) * 1000,
                            2,
                        ),
                        "width": image.width,
                        "height": image.height,
                        "det": det,
                    }
                )

    def recognize_paddle(
        self,
        image: Image.Image,
        dumper: StepDumper | None = None,
        timings: list[dict[str, Any]] | None = None,
        *,
        max_predictions: int | None = None,
    ) -> tuple[str, float, list, float, bool]:
        """
        Run preprocessing variants and vote across the candidates.

        ``max_predictions=1`` selects the fast primary variant and does not
        construct retry variants. The default preserves the accuracy profile.

        Returns (text, confidence, words, agreement, corrected) where
        `agreement` is the fraction of candidates that agree with the winning
        value and `corrected` is True when a numeric-confusable fix was applied.
        """
        from collections import defaultdict

        from dimension_digits import correct_numeric_confusables
        from ocr_select import digit_quality_score

        if max_predictions is not None and max_predictions < 1:
            raise ValueError("max_predictions must be at least one")

        # 3.x .predict() always detects, so det=False is redundant there.
        det_modes = (True,) if self._paddle_api == 3 else (True, False)

        # Group candidates by their normalized text.
        groups: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"score": 0.0, "count": 0, "conf": 0.0,
                     "words": [], "corrected": False}
        )
        total = 0
        predictions_run = 0

        # A candidate above the strict confidence threshold wins immediately.
        # Variants still execute sequentially; no parallel model calls are introduced.
        early_winner: dict[str, Any] | None = None
        candidates_log: list[dict[str, Any]] = []

        variants = (
            [prepare_primary_ocr_variant(image)]
            if max_predictions == 1
            else prepare_ocr_variants(image)
        )
        for _name, variant in variants:
            for det in det_modes:
                if (
                    max_predictions is not None
                    and predictions_run >= max_predictions
                ):
                    break
                predictions_run += 1
                text, conf, words = self._run_paddle(
                    variant,
                    det=det,
                    timing_label=f"variant:{_name}",
                    timings=timings,
                )

                if not text:
                    candidates_log.append(
                        {
                            "variant": _name,
                            "det": det,
                            "raw": "",
                            "skipped": "empty",
                        }
                    )
                    continue

                fixed, corrected = correct_numeric_confusables(text)
                normalized = normalize_cad_number_string(fixed)
                score = digit_quality_score(normalized, conf)
                early_accepted = bool(
                    normalized.strip()
                    and conf > EARLY_ACCEPT_CONFIDENCE
                )

                total += 1
                g = groups[normalized]
                g["score"] += score
                g["count"] += 1
                g["corrected"] = g["corrected"] or corrected

                if conf > g["conf"]:
                    g["conf"] = conf
                    g["words"] = words

                candidates_log.append(
                    {
                        "variant": _name,
                        "det": det,
                        "raw": text,
                        "after_confusables": fixed,
                        "normalized": normalized,
                        "score": round(score, 2),
                        "confidence": conf,
                        "corrected": corrected,
                        "early_accepted": early_accepted,
                    }
                )

                if early_accepted:
                    early_winner = {
                        "variant": _name,
                        "det": det,
                        "text": normalized,
                        "confidence": conf,
                        "words": words,
                        "corrected": corrected,
                    }
                    break

            # Stop before constructing or running the next preprocessing variant.
            if (
                early_winner is not None
                or (
                    max_predictions is not None
                    and predictions_run >= max_predictions
                )
            ):
                break

        if dumper and dumper.active:
            dumper.stage(
                "paddle_candidates",
                {
                    "paddle_api": self._paddle_api,
                    "early_stop_threshold": EARLY_ACCEPT_CONFIDENCE,
                    "early_stop": (
                        {
                            "variant": early_winner["variant"],
                            "det": early_winner["det"],
                            "text": early_winner["text"],
                            "confidence": early_winner["confidence"],
                        }
                        if early_winner is not None
                        else None
                    ),
                    "total_passes": total,
                    "predictions_run": predictions_run,
                    "prediction_limit": max_predictions,
                    "candidates": candidates_log,
                    "groups": {
                        k: {
                            "votes": v["count"],
                            "total_score": round(v["score"], 2),
                            "confidence": v["conf"],
                            "corrected": v["corrected"],
                        }
                        for k, v in groups.items()
                    },
                },
            )

        if early_winner is not None:
            if dumper and dumper.active:
                dumper.stage(
                    "paddle_winner",
                    {
                        "text": early_winner["text"],
                        "confidence": early_winner["confidence"],
                        "agreement": 1.0,
                        "corrected": early_winner["corrected"],
                        "selection": "early_confidence",
                        "threshold": EARLY_ACCEPT_CONFIDENCE,
                    },
                )

            return (
                early_winner["text"],
                early_winner["confidence"],
                early_winner["words"],
                1.0,
                early_winner["corrected"],
            )

        if not groups:
            return "", 0.0, [], 0.0, False

        best_text = max(groups, key=lambda k: groups[k]["score"])
        g = groups[best_text]
        agreement = g["count"] / total if total else 0.0
        if dumper and dumper.active:
            dumper.stage(
                "paddle_winner",
                {
                    "text": best_text,
                    "confidence": g["conf"],
                    "agreement": round(agreement, 3),
                    "corrected": g["corrected"],
                },
            )
        return best_text, g["conf"], g["words"], round(agreement, 3), g["corrected"]

    @staticmethod
    def _text_bbox_from_main_words(
        words: list[dict[str, Any]],
        *,
        image: Image.Image,
        prep: Image.Image,
        oriented: Image.Image,
        vertical: bool,
    ) -> dict[str, float] | None:
        """
        Map the winning main OCR word boxes back to received-image pixels.

        Main OCR already detects word boxes. Reusing those coordinates avoids
        an additional full PaddleOCR prediction solely for balloon placement.
        """
        if not words:
            return None

        try:
            x0 = min(float(word["x"]) for word in words)
            y0 = min(float(word["y"]) for word in words)
            x1 = max(
                float(word["x"]) + float(word["width"])
                for word in words
            )
            y1 = max(
                float(word["y"]) + float(word["height"])
                for word in words
            )
        except (KeyError, TypeError, ValueError):
            return None

        # prepare_ocr_variants() adds a 36-pixel border around `oriented`.
        # `oriented` already has a long edge >= 280, so that inner image is
        # never enlarged again by upscale_min_edge().
        inner_pad = 36.0
        x0 -= inner_pad
        y0 -= inner_pad
        x1 -= inner_pad
        y1 -= inner_pad

        x0 = max(0.0, min(x0, float(oriented.width)))
        y0 = max(0.0, min(y0, float(oriented.height)))
        x1 = max(0.0, min(x1, float(oriented.width)))
        y1 = max(0.0, min(y1, float(oriented.height)))
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            return None

        bbox = {
            "x": x0,
            "y": y0,
            "width": x1 - x0,
            "height": y1 - y0,
        }

        # Undo the clockwise orientation used for vertical dimensions.
        if vertical:
            bbox = bbox_from_oriented_to_original(
                bbox,
                prep.width,
                prep.height,
            )

        # Undo the outer upscale and 36-pixel padding added in recognize().
        outer_pad = 36.0
        padded_width = image.width + int(outer_pad * 2)
        padded_height = image.height + int(outer_pad * 2)
        scale_x = prep.width / max(padded_width, 1)
        scale_y = prep.height / max(padded_height, 1)

        x0 = bbox["x"] / scale_x - outer_pad
        y0 = bbox["y"] / scale_y - outer_pad
        x1 = (bbox["x"] + bbox["width"]) / scale_x - outer_pad
        y1 = (bbox["y"] + bbox["height"]) / scale_y - outer_pad

        x0 = max(0.0, min(x0, float(image.width)))
        y0 = max(0.0, min(y0, float(image.height)))
        x1 = max(0.0, min(x1, float(image.width)))
        y1 = max(0.0, min(y1, float(image.height)))
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            return None

        return {
            "x": round(x0, 1),
            "y": round(y0, 1),
            "width": round(x1 - x0, 1),
            "height": round(y1 - y0, 1),
        }

    def _detect_text_bbox(
        self,
        image: Image.Image,
        timings: list[dict[str, Any]] | None = None,
    ) -> dict[str, float] | None:
        """
        Tight bounding box of the detected text in *received-image* pixels.

        Uses the same primary orientation as OCR (rotate vertical crops -90°)
        so detection boxes line up with the read value, then maps back into
        received-image space. Returns None if no text.
        """
        vertical = is_vertical_dimension(image)
        iw, ih = image.size
        det_image = primary_oriented(image) if vertical else image

        pad = 36
        padded = pad_image(det_image, px=pad)
        pw, ph = padded.size
        edge = max(pw, ph)
        factor = 1.0 if edge >= 280 else min(12.0, 280 / max(edge, 1))
        det_img = (
            padded.resize((int(pw * factor), int(ph * factor)),
                          Image.Resampling.LANCZOS)
            if factor > 1.0
            else padded
        )

        _, _, words = self._run_paddle(
            clahe_rgb(det_img),
            det=True,
            timing_label="text_bbox",
            timings=timings,
        )
        if not words:
            return None

        x0 = min(w["x"] for w in words)
        y0 = min(w["y"] for w in words)
        x1 = max(w["x"] + w["width"] for w in words)
        y1 = max(w["y"] + w["height"] for w in words)

        # Invert upscale, then padding -> oriented-image coordinates.
        x0, y0, x1, y1 = (v / factor for v in (x0, y0, x1, y1))
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 - pad, y1 - pad

        ow, oh = det_image.size
        x0, x1 = max(0.0, min(x0, ow)), max(0.0, min(x1, ow))
        y0, y1 = max(0.0, min(y0, oh)), max(0.0, min(y1, oh))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None

        bbox = {
            "x": round(x0, 1),
            "y": round(y0, 1),
            "width": round(x1 - x0, 1),
            "height": round(y1 - y0, 1),
        }
        if vertical:
            bbox = bbox_from_oriented_to_original(bbox, iw, ih)
        return bbox


    def detect_regions(
        self,
        image: Image.Image,
        *,
        progress_callback: Callable[..., None] | None = None,
        thorough: bool = True,
    ) -> list[dict[str, Any]]:
        """Propose text boxes in the received image's original coordinates.

        A top-level auto-balloon scan uses the bounded Milestone 2B adaptive
        cascade. Oversized-cluster refinement can request the earlier quick
        path so one refinement does not recursively launch another page scan.
        """

        if not thorough:
            return self._detect_regions_quick(image)

        from detection_passes import (
            DETECTION_FALLBACK_MAX_REFINEMENT_REGIONS,
            DETECTION_MAX_REFINEMENT_REGIONS,
            DETECTION_REFINEMENT_TARGET_EDGE,
            build_detection_pass_plan,
            build_primary_detection_image,
            build_refinement_regions,
            map_deskewed_box_to_original,
            map_quarter_turn_box_to_source,
            prepare_detection_source,
            refinement_rotation,
            rotate_for_detection,
        )
        from region_detect import propose_text_regions

        prepared = prepare_detection_source(image)
        pass_plan = build_detection_pass_plan(prepared.image)
        primary_total = len(pass_plan)
        morphology_candidates: list[dict[str, Any]] = []
        primary_candidates: list[dict[str, Any]] = []

        def emit(
            *,
            phase: str,
            completed: int,
            total: int,
            state: str,
            label: str,
            pass_current: int,
            proposals: int,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    phase=phase,
                    completed=completed,
                    total=total,
                    state=state,
                    label=label,
                    proposals=proposals,
                    deskew_angle=prepared.correction_angle,
                    pass_current=pass_current,
                    pass_total=total,
                    tile_current=1,
                    tile_total=1,
                )

        # Morphology runs once at source resolution.  It is inexpensive enough
        # to preserve faint/small proposals that the bounded page detector may
        # miss, and it defines where local detector retries are useful.
        emit(
            phase="proposing",
            completed=0,
            total=1,
            state="running",
            label="source-resolution morphology proposals",
            pass_current=1,
            proposals=0,
        )
        for box in propose_text_regions(prepared.image):
            morphology_candidates.append(
                {
                    **box,
                    "text": "",
                    "conf": 0.0,
                    "_detection_pass": "morphology",
                }
            )
        emit(
            phase="proposing",
            completed=1,
            total=1,
            state="completed",
            label="source-resolution morphology proposals",
            pass_current=1,
            proposals=len(morphology_candidates),
        )

        primary_image = build_primary_detection_image(prepared.image)
        detector_mode = (
            "detector only"
            if getattr(self, "_text_detector_available", False)
            else "reduced OCR compatibility"
        )
        for plan_index, spec in enumerate(pass_plan, start=1):
            pass_current = plan_index
            label = f"{spec.label}, {detector_mode}"
            emit(
                phase="detecting",
                completed=plan_index - 1,
                total=primary_total,
                state="running",
                label=label,
                pass_current=pass_current,
                proposals=len(morphology_candidates) + len(primary_candidates),
            )
            rotated = rotate_for_detection(primary_image, spec.rotation_cw)
            for box in self._detector_only_boxes(
                rotated,
                target_long_edge=spec.target_long_edge,
            ):
                mapped = map_quarter_turn_box_to_source(
                    box,
                    spec.rotation_cw,
                    prepared.image.size,
                )
                if mapped is None:
                    continue
                mapped["_detection_pass"] = spec.label
                primary_candidates.append(mapped)
            emit(
                phase="detecting",
                completed=plan_index,
                total=primary_total,
                state="completed",
                label=label,
                pass_current=pass_current,
                proposals=len(morphology_candidates) + len(primary_candidates),
            )

        max_refinements = (
            DETECTION_MAX_REFINEMENT_REGIONS
            if getattr(self, "_text_detector_available", False)
            else DETECTION_FALLBACK_MAX_REFINEMENT_REGIONS
        )
        refinement_regions = build_refinement_regions(
            morphology_candidates,
            primary_candidates,
            source_size=prepared.image.size,
            max_regions=max_refinements,
        )
        refinement_candidates: list[dict[str, Any]] = []
        source_width, source_height = prepared.image.size
        for region_index, region in enumerate(refinement_regions, start=1):
            rotation = refinement_rotation(region)
            label = (
                f"local coverage gap {region_index}, {rotation} deg, "
                f"{DETECTION_REFINEMENT_TARGET_EDGE}px"
            )
            emit(
                phase="refining",
                completed=region_index - 1,
                total=len(refinement_regions),
                state="running",
                label=label,
                pass_current=region_index,
                proposals=(
                    len(morphology_candidates)
                    + len(primary_candidates)
                    + len(refinement_candidates)
                ),
            )

            x0 = max(0, int(region["x"]))
            y0 = max(0, int(region["y"]))
            x1 = min(
                source_width,
                max(x0 + 1, int(region["x"] + region["w"] + 0.999)),
            )
            y1 = min(
                source_height,
                max(y0 + 1, int(region["y"] + region["h"] + 0.999)),
            )
            crop = build_primary_detection_image(
                prepared.image.crop((x0, y0, x1, y1))
            )
            rotated = rotate_for_detection(crop, rotation)
            for box in self._detector_only_boxes(
                rotated,
                target_long_edge=DETECTION_REFINEMENT_TARGET_EDGE,
            ):
                local = map_quarter_turn_box_to_source(
                    box,
                    rotation,
                    crop.size,
                )
                if local is None:
                    continue
                local["x"] = float(local["x"]) + x0
                local["y"] = float(local["y"]) + y0
                local["_detection_pass"] = label
                refinement_candidates.append(local)

            emit(
                phase="refining",
                completed=region_index,
                total=len(refinement_regions),
                state="completed",
                label=label,
                pass_current=region_index,
                proposals=(
                    len(morphology_candidates)
                    + len(primary_candidates)
                    + len(refinement_candidates)
                ),
            )

        # All three proposal sources currently use deskewed coordinates. Restore
        # them once, after the adaptive plan is complete, then apply only coarse
        # same-position suppression. Logical-object deduplication is Milestone 3.
        # A morphology proposal is a connected blob, not a read line, so a
        # shaded region or a hatched area can come back as one box covering a
        # large part of the sheet. Left in, it bridges every callout it touches
        # into a single cluster: on a real drawing an 877x628 blob (9% of the
        # sheet) fused three dimensions and the notes block into one unusable
        # read. The detector passes are unaffected — they emit one box per text
        # line — so the guard is scoped to morphology and measured against the
        # detector's own line height.
        line_scale = OcrPipeline._text_scale(primary_candidates)
        if line_scale:
            blob_limit = line_scale * 6.0
            morphology_candidates = [
                b
                for b in morphology_candidates
                if min(b["w"], b["h"]) <= blob_limit
            ]

        restored: list[dict[str, Any]] = []
        for candidate in (
            morphology_candidates + primary_candidates + refinement_candidates
        ):
            mapped = map_deskewed_box_to_original(
                candidate,
                prepared.image.size,
                prepared.correction_angle,
            )
            if mapped is not None:
                restored.append(mapped)
        return self._dedupe_det_boxes(restored, overlap_thresh=0.62)

    def _detect_regions_quick(self, image: Image.Image) -> list[dict[str, Any]]:
        """Earlier two-orientation proposer used only for local refinement."""

        from region_detect import opencv_available, propose_text_regions

        paddle_boxes = self._detect_regions_paddle_ink(image)
        if paddle_boxes:
            return paddle_boxes

        boxes: list[dict[str, Any]] = []
        if opencv_available():
            cv_boxes = propose_text_regions(image)
            if cv_boxes:
                boxes = [{**b, "text": "", "conf": 0.0} for b in cv_boxes]

        ocr_boxes = self._detect_regions_ocr(image)
        if not boxes:
            return ocr_boxes

        # Add substantial Paddle det boxes only when morphology missed a value.
        return self._merge_region_proposals(boxes, ocr_boxes)

    def _detector_only_boxes(
        self,
        pil_img: Image.Image,
        *,
        target_long_edge: int,
    ) -> list[dict[str, Any]]:
        """Run bounded localization and restore boxes to ``pil_img`` pixels.

        PaddleOCR 3.x uses its standalone ``TextDetection`` model here, so no
        text recognition is performed.  Older compatible installations use
        the same bounded image with the general OCR pipeline, but the adaptive
        caller reduces their local retry cap separately.
        """

        pad = 24
        padded = pad_image(pil_img, px=pad)
        pw, ph = padded.size
        edge = max(pw, ph)
        factor = min(6.0, target_long_edge / max(edge, 1))
        if abs(factor - 1.0) > 0.01:
            detector_input = padded.resize(
                (
                    max(1, int(round(pw * factor))),
                    max(1, int(round(ph * factor))),
                ),
                Image.Resampling.LANCZOS,
            )
        else:
            factor = 1.0
            detector_input = padded

        detections: list[dict[str, Any]] = []
        if getattr(self, "_text_detector_available", False):
            detections = [
                {**region, "text": ""}
                for region in self._run_text_detector_regions(detector_input)
            ]
        else:
            _, _, words = self._run_paddle(detector_input, det=True)
            detections = [
                {
                    "x": float(word["x"]),
                    "y": float(word["y"]),
                    "width": float(word["width"]),
                    "height": float(word["height"]),
                    "confidence": float(word.get("confidence", 0.0)),
                    "text": str(word.get("text", "")),
                    "polygon": [
                        [float(word["x"]), float(word["y"])],
                        [
                            float(word["x"]) + float(word["width"]),
                            float(word["y"]),
                        ],
                        [
                            float(word["x"]) + float(word["width"]),
                            float(word["y"]) + float(word["height"]),
                        ],
                        [
                            float(word["x"]),
                            float(word["y"]) + float(word["height"]),
                        ],
                    ],
                }
                for word in words
            ]

        return [
            {
                "x": float(region["x"]) / factor - pad,
                "y": float(region["y"]) / factor - pad,
                "w": float(region["width"]) / factor,
                "h": float(region["height"]) / factor,
                "text": str(region.get("text", "")),
                "conf": float(region.get("confidence", 0.0)),
                "polygon": [
                    [
                        float(point[0]) / factor - pad,
                        float(point[1]) / factor - pad,
                    ]
                    for point in region.get("polygon", [])
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ],
            }
            for region in detections
        ]

    def _paddle_det_boxes(
        self,
        pil_img: Image.Image,
        *,
        target_long_edge: int = 1100,
        preprocess: bool = True,
    ) -> list[dict[str, Any]]:
        """Paddle detection with boxes restored to the supplied image pixels."""

        pad = 24
        padded = pad_image(pil_img, px=pad)
        pw, ph = padded.size
        edge = max(pw, ph)
        factor = min(12.0, max(1.0, target_long_edge / max(edge, 1)))
        det_img = (
            padded.resize((int(pw * factor), int(ph * factor)),
                          Image.Resampling.LANCZOS)
            if factor > 1.0
            else padded
        )
        # Legacy callers pass an ink image and expect this final CLAHE step.
        # Accuracy-first callers supply an already prepared pass variant.
        paddle_input = clahe_rgb(det_img) if preprocess else det_img
        _, _, words = self._run_paddle(paddle_input, det=True)
        out: list[dict[str, Any]] = []
        for w in words:
            # paddle_parse names a word's corners "polygon" on this pipeline;
            # this method was written against "quad". Same four points.
            quad = w.get("quad") or w.get("polygon")
            out.append(
                {
                    "x": w["x"] / factor - pad,
                    "y": w["y"] / factor - pad,
                    "w": w["width"] / factor,
                    "h": w["height"] / factor,
                    "text": w.get("text", ""),
                    "conf": float(w.get("confidence", 0.0)),
                    # The detector's own corners, back in this image's pixels.
                    # They carry the text's angle; the axis-aligned box above
                    # does not. The angled pass groups a slanted value with its
                    # deviation using them, so without this "Ø18H10 +0.070"
                    # comes back as two separate balloons.
                    "quad": (
                        [(px / factor - pad, py / factor - pad) for px, py in quad]
                        if quad
                        else None
                    ),
                }
            )
        return out

    def _detect_regions_paddle_ink(self, image: Image.Image) -> list[dict[str, Any]]:
        """
        Learned text-line proposer: two-pass PaddleOCR detection on the ink mask.

        ``cad_ink_to_gray`` isolates the (usually blue) dimension strokes from
        the black geometry. PaddleOCR's detector reads horizontal text well but
        misses 90°-rotated CAD dimensions, so we run it twice — on the upright
        image (horizontal text, e.g. angles) and on a 90°-clockwise rotation
        (vertical Ø dimensions) — and map the rotated boxes back into the upright
        frame. Returns {x, y, w, h, text, conf} dicts, deduped across passes.
        """
        from image_preprocess import cad_ink_to_gray

        ink = cad_ink_to_gray(image).convert("RGB")
        iw, ih = image.size

        # Collect candidates from both passes (keep every box + its read text).
        cand: list[dict[str, Any]] = list(self._paddle_det_boxes(ink))

        # Vertical pass: rotate 90° CW so upright-vertical text reads horizontally
        # (PaddleOCR's strength). A box (xr, yr, wr, hr) in the rotated frame maps
        # back to the upright frame as: x = yr, y = ih - (xr + wr), w = hr, h = wr.
        rotated = ink.transpose(Image.ROTATE_270)
        for b in self._paddle_det_boxes(rotated):
            cand.append(
                {
                    "x": b["y"],
                    "y": ih - (b["x"] + b["w"]),
                    "w": b["h"],
                    "h": b["w"],
                    "text": b["text"],
                    "conf": b["conf"],
                }
            )

        # Ink mask: the discriminator between a real detection (sits tightly on
        # its strokes) and a phantom (the other pass re-reads rotated text into a
        # displaced box). Higher ink-fill = the box actually covers text.
        ink_mask = None
        try:
            import cv2

            ink_gray = np.asarray(cad_ink_to_gray(image).convert("L"))
            _, ink_mask = cv2.threshold(
                ink_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        except Exception:  # noqa: BLE001 - ink check is best-effort
            ink_mask = None

        scored: list[dict[str, Any]] = []
        for b in cand:
            x0 = max(0.0, min(b["x"], iw))
            y0 = max(0.0, min(b["y"], ih))
            x1 = max(0.0, min(b["x"] + b["w"], iw))
            y1 = max(0.0, min(b["y"] + b["h"], ih))
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            fill = 1.0
            if ink_mask is not None:
                roi = ink_mask[int(y0):int(y1), int(x0):int(x1)]
                fill = float((roi > 0).mean()) if roi.size else 0.0
                if fill < 0.025:
                    continue  # box sits on (near-)empty space -> phantom
            scored.append(
                {
                    "x": round(x0, 1),
                    "y": round(y0, 1),
                    "w": round(x1 - x0, 1),
                    "h": round(y1 - y0, 1),
                    "text": b["text"],
                    "conf": b["conf"],
                    "_fill": fill,
                }
            )
        kept = self._dedupe_det_boxes(scored)
        for b in kept:
            b.pop("_fill", None)
        return kept

    @staticmethod
    def _overlap_area(a: dict[str, Any], b: dict[str, Any]) -> float:
        ix0, iy0 = max(a["x"], b["x"]), max(a["y"], b["y"])
        ix1 = min(a["x"] + a["w"], b["x"] + b["w"])
        iy1 = min(a["y"] + a["h"], b["y"] + b["h"])
        return (ix1 - ix0) * (iy1 - iy0) if ix1 > ix0 and iy1 > iy0 else 0.0

    @classmethod
    def _dedupe_det_boxes(
        cls, boxes: list[dict[str, Any]], *, overlap_thresh: float = 0.5
    ) -> list[dict[str, Any]]:
        """
        Merge only *positional* duplicates from the two passes.

        We deliberately do NOT try to pick the "correct" box per value here — the
        two passes disagree (a value's correct box and a displaced phantom of it
        rarely overlap, and ink-fill can favour a phantom sitting on geometry).
        Instead we keep both and let the downstream ``recognize`` + worthiness
        filter drop the phantom (cropping its wrong location reads nothing) while
        keeping the real box. Only boxes at the *same* location are deduped, so a
        value detected twice in the same place isn't proposed twice.

        Overlap is measured against the SMALLER of the two boxes, so a fragment
        sitting inside a line counts as a duplicate of that line. Which of the
        two survives is therefore decided by the visiting order, and that order
        has to put the box that covers the location first. It did not: the
        morphology proposals were visited before the detector's, and the
        detector's own boxes in whatever order the model emitted them, so a
        55x38 morphology fragment over the "48" of ``Ø0.148 [3.76] REF.``
        displaced the 402x62 detector line around the whole callout, and a
        12x12 speck displaced the line over ``0.20 [5.08]``. Measured on a real
        sheet that cost every small-text callout on it: six of nineteen values
        reached recognition as a bare "4.99", "33", "08" or "48".

        So the order is: the ink-fill the quick path scores, then learned
        detector boxes before morphology blobs (the detector was handed the
        page to find text lines; morphology is the backstop for what it
        missed), then larger before smaller. A fragment inside a kept line is
        then the one dropped, and nothing that only the smaller box covered is
        lost, because the kept box covers it too.
        """
        ordered = sorted(
            boxes,
            key=lambda b: (
                b.get("_fill", 1.0),
                1 if float(b.get("conf", 0.0) or 0.0) > 0.0 else 0,
                b["w"] * b["h"],
            ),
            reverse=True,
        )
        kept: list[dict[str, Any]] = []
        for b in ordered:
            barea = max(b["w"] * b["h"], 1.0)
            if any(
                cls._overlap_area(b, k) / min(barea, max(k["w"] * k["h"], 1.0))
                >= overlap_thresh
                for k in kept
            ):
                continue
            kept.append(b)
        return kept

    def _detect_regions_ocr(self, image: Image.Image) -> list[dict[str, Any]]:
        """
        Fallback proposer: a single geometry-preserving PaddleOCR detection pass
        (pad + upscale only, no rotation), coordinates inverted back to received
        image space — mirroring `_detect_text_bbox` but keeping each box.
        """
        pad = 36
        padded = pad_image(image, px=pad)
        pw, ph = padded.size
        edge = max(pw, ph)
        factor = 1.0 if edge >= 280 else min(12.0, 280 / max(edge, 1))
        det_img = (
            padded.resize((int(pw * factor), int(ph * factor)),
                          Image.Resampling.LANCZOS)
            if factor > 1.0
            else padded
        )

        _, _, words = self._run_paddle(clahe_rgb(det_img), det=True)
        iw, ih = image.size
        regions: list[dict[str, Any]] = []
        for w in words:
            # Invert upscale then padding -> received-image coordinates.
            x = w["x"] / factor - pad
            y = w["y"] / factor - pad
            bw = w["width"] / factor
            bh = w["height"] / factor
            # Clamp to the received image and drop degenerate boxes.
            x0 = max(0.0, min(x, iw))
            y0 = max(0.0, min(y, ih))
            x1 = max(0.0, min(x + bw, iw))
            y1 = max(0.0, min(y + bh, ih))
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            regions.append(
                {
                    "x": round(x0, 1),
                    "y": round(y0, 1),
                    "w": round(x1 - x0, 1),
                    "h": round(y1 - y0, 1),
                    "text": w.get("text", ""),
                    "conf": float(w.get("confidence", 0.0)),
                }
            )
        return regions

    @staticmethod
    def _merge_region_proposals(
        vision: list[dict[str, Any]],
        ocr: list[dict[str, Any]],
        *,
        contain_ratio: float = 0.72,
    ) -> list[dict[str, Any]]:
        """
        Keep vision proposals and add OCR boxes that are not already covered.

        When morphology over-merges, Paddle det usually still returns separate
        tight boxes for each stacked dimension.
        """
        merged = list(vision)

        def covered(box: dict[str, Any]) -> bool:
            bx0, by0 = box["x"], box["y"]
            bx1, by1 = bx0 + box["w"], by0 + box["h"]
            b_area = max(box["w"] * box["h"], 1.0)
            for v in vision:
                vx0, vy0 = v["x"], v["y"]
                vx1, vy1 = vx0 + v["w"], vy0 + v["h"]
                ix0, iy0 = max(bx0, vx0), max(by0, vy0)
                ix1, iy1 = min(bx1, vx1), min(by1, vy1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                inter = (ix1 - ix0) * (iy1 - iy0)
                if inter / b_area >= contain_ratio:
                    return True
            return False

        for box in ocr:
            short = min(box["w"], box["h"])
            if short < 11 or box["w"] * box["h"] < 180:
                continue
            if not covered(box):
                merged.append(box)
        return merged

    def _expand_clusters(
        self,
        image: Image.Image,
        clusters: list[list[dict[str, Any]]],
        *,
        cluster_margin: float,
        max_refinements: int = GROUPING_MAX_REFINEMENTS,
        progress_callback: Callable[..., None] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """
        Refine a bounded number of oversized clusters with detector-only calls.

        Clusters beyond the cap, and all clusters when the standalone detector
        is unavailable, remain in the result unchanged. Grouping therefore
        cannot silently launch the complete OCR pipeline or discard candidates.
        """
        from detection_passes import (
            DETECTION_REFINEMENT_TARGET_EDGE,
            map_quarter_turn_box_to_source,
            refinement_rotation,
            rotate_for_detection,
        )
        from region_cluster import (
            cluster_boxes,
            order_clusters,
            split_mixed_clusters,
            union_bbox,
        )

        iw, ih = image.size
        median_h = 0.0
        if clusters:
            heights = [union_bbox(c)["height"] for c in clusters]
            median_h = sorted(heights)[len(heights) // 2]

        height_limit = max(median_h * 2.8, ih * 0.28)
        width_limit = iw * 0.38
        area_limit = max(float(iw * ih) * 0.07, 1.0)
        oversized: list[tuple[float, int]] = []
        for index, cluster in enumerate(clusters):
            ub = union_bbox(cluster)
            score = max(
                ub["height"] / max(height_limit, 1.0),
                ub["width"] / max(width_limit, 1.0),
                (ub["width"] * ub["height"]) / area_limit,
            )
            if score > 1.0:
                oversized.append((score, index))

        detector_available = bool(
            getattr(self, "_text_detector_available", False)
        )
        selected = (
            {
                index
                for _score, index in sorted(
                    oversized,
                    key=lambda item: (-item[0], item[1]),
                )[: max(0, max_refinements)]
            }
            if detector_available
            else set()
        )
        refinement_total = len(selected)

        def emit(
            *,
            completed: int,
            state: str,
            label: str,
            candidate_count: int,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    completed=completed,
                    total=refinement_total,
                    state=state,
                    label=label,
                    candidate_count=candidate_count,
                )

        if not detector_available:
            emit(
                completed=0,
                state="skipped",
                label="Standalone detector unavailable; retaining oversized candidates",
                candidate_count=len(clusters),
            )
        elif refinement_total == 0:
            emit(
                completed=0,
                state="skipped",
                label="No oversized candidates require local refinement",
                candidate_count=len(clusters),
            )

        out: list[list[dict[str, Any]]] = []
        refined = 0
        for cluster_index, cluster in enumerate(clusters):
            ub = union_bbox(cluster)
            if cluster_index not in selected:
                out.append(cluster)
                continue

            refined += 1
            label = f"oversized candidate {refined} of {refinement_total}"
            emit(
                completed=refined - 1,
                state="running",
                label=label,
                candidate_count=len(out) + len(clusters) - cluster_index,
            )
            margin = 4
            cx0 = max(0, int(ub["x"] - margin))
            cy0 = max(0, int(ub["y"] - margin))
            cx1 = min(iw, int(ub["x"] + ub["width"] + margin))
            cy1 = min(ih, int(ub["y"] + ub["height"] + margin))
            sub = image.crop((cx0, cy0, cx1, cy1))
            rotation = refinement_rotation(
                {"w": float(sub.width), "h": float(sub.height)}
            )
            detector_input = rotate_for_detection(sub, rotation)
            sub_boxes: list[dict[str, Any]] = []
            for detected in self._detector_only_boxes(
                detector_input,
                target_long_edge=DETECTION_REFINEMENT_TARGET_EDGE,
            ):
                mapped = map_quarter_turn_box_to_source(
                    detected,
                    rotation,
                    sub.size,
                )
                if mapped is not None:
                    sub_boxes.append(mapped)
            if not sub_boxes:
                out.append(cluster)
                emit(
                    completed=refined,
                    state="completed",
                    label=label,
                    candidate_count=len(out) + len(clusters) - cluster_index - 1,
                )
                continue
            sub_clusters = split_mixed_clusters(
                cluster_boxes(
                    sub_boxes,
                    margin_ratio=cluster_margin,
                    img_w=cx1 - cx0,
                    img_h=cy1 - cy0,
                )
            )
            if len(sub_clusters) <= 1:
                out.append(cluster)
            else:
                for sub_cluster in sub_clusters:
                    for box in sub_cluster:
                        box["x"] = round(float(box["x"]) + cx0, 1)
                        box["y"] = round(float(box["y"]) + cy0, 1)
                out.extend(sub_clusters)
            emit(
                completed=refined,
                state="completed",
                label=label,
                candidate_count=len(out) + len(clusters) - cluster_index - 1,
            )
        return order_clusters(out)


    def title_fields(
        self,
        image: Image.Image,
        keywords: list[str],
    ) -> list[dict[str, Any]]:
        """
        Read the configured title-block fields from a WHOLE drawing sheet.

        Deliberately separate from `segment`: the title block is a fixed part of
        the sheet, but Auto-Segment only ever sees the rectangle the user drew
        around a cluster of dimensions. Running the keyword scan on that crop
        made the result depend on where the box happened to land — a selection
        covering the upper sheet found the revision table's REV and missed the
        DWG NO. printed at the bottom.

        Only the detection pass runs here, not the per-cluster recognition, so
        this costs a fraction of a full segment.
        """
        from title_fields import extract_title_fields

        if not keywords:
            return []

        def _read(region: Image.Image, dx: int, dy: int) -> list[dict[str, Any]]:
            """Recognise a region and return its boxes in page coordinates."""
            boxes = self._detect_regions_ocr(region)
            for box in boxes:
                box["x"] = float(box["x"]) + dx
                box["y"] = float(box["y"]) + dy
            return boxes

        # detect_regions is DETECTOR-ONLY on this pipeline: it returns geometry
        # with empty text, so matching a keyword against it can never succeed.
        # Recognition is required here, and it is run on the bottom-right
        # corner first — the title block's labels are small, and reading just
        # that corner resolves them far better than one pass over the sheet.
        width, height = image.size
        corner_x = int(width * 0.45)
        corner_y = int(height * 0.70)
        corner = image.crop((corner_x, corner_y, width, height))
        fields = extract_title_fields(_read(corner, corner_x, corner_y), keywords)

        # Some title-block labels are printed small enough that the detector
        # fuses them with their own value and the keyword has nothing to match
        # — "REV" over its number is the usual one. Re-read the corner enlarged
        # and fill in only the fields still blank, so a keyword that already
        # resolved is never second-guessed. Capped to stay inside the
        # detector's 4000px side limit.
        if any(not field["value"] for field in fields):
            limit = 4000 / max(corner.width, corner.height, 1)
            factor = min(2.5, max(limit, 1.0))
            if factor > 1.05:
                enlarged = corner.resize(
                    (int(corner.width * factor), int(corner.height * factor)),
                    Image.LANCZOS,
                )
                boxes = self._detect_regions_ocr(enlarged)
                for box in boxes:
                    box["x"] = float(box["x"]) / factor + corner_x
                    box["y"] = float(box["y"]) / factor + corner_y
                    box["w"] = float(box["w"]) / factor
                    box["h"] = float(box["h"]) / factor
                retry = {
                    field["keyword"]: field
                    for field in extract_title_fields(boxes, keywords)
                }
                fields = [
                    retry.get(field["keyword"], field)
                    if not field["value"] and retry.get(field["keyword"], {}).get("value")
                    else field
                    for field in fields
                ]

        if any(field["value"] for field in fields):
            return fields

        # Nothing in the corner: the sheet may place its title block elsewhere,
        # or the caller may have handed us a crop of the block itself.
        whole = extract_title_fields(_read(image, 0, 0), keywords)
        return whole if any(field["value"] for field in whole) else fields

    def _read_table_cells(
        self,
        image: Image.Image,
        table: "GridTable",
    ) -> dict[tuple[int, int], str]:
        """Recognise one ruled table and return its text per cell.

        The crop is rescaled so that one row stands about
        :data:`TABLE_READ_ROW_HEIGHT` pixels tall before it is recognised.
        Row height is a direct proxy for the size of the type inside it, and
        the detector is far more accurate on text in a narrow band of sizes:
        handed the reference table at its printed resolution it returned the
        last five rows and nothing above them, and normalised it returned all
        nine with every coordinate exact.
        """

        from reference_table import assign_text_to_cells

        heights = sorted(cell.box.height for cell in table.cells)
        row_height = float(heights[len(heights) // 2]) if heights else 0.0
        if row_height <= 0:
            return {}
        factor = max(0.1, min(4.0, TABLE_READ_ROW_HEIGHT / row_height))

        crop = image.crop(table.bbox.box)
        if abs(factor - 1.0) > 0.02:
            crop = crop.resize(
                (
                    max(1, int(round(crop.width * factor))),
                    max(1, int(round(crop.height * factor))),
                ),
                Image.LANCZOS,
            )
        boxes = self._detect_regions_ocr(crop)
        for box in boxes:
            box["x"] = float(box["x"]) / factor + table.bbox.x
            box["y"] = float(box["y"]) / factor + table.bbox.y
            box["w"] = float(box["w"]) / factor
            box["h"] = float(box["h"]) / factor
        return assign_text_to_cells(table, boxes)

    def reference_points(self, image: Image.Image) -> dict[str, Any]:
        """Read the sheet's coordinate table and find its names in the views.

        Two stages, both documented in their own modules:
        :mod:`reference_table` recovers the ruled grids and decides which one
        is a coordinate table from its header, and :mod:`symbol_markers`
        matches the point names it found against the glyphs printed in the
        drawing.

        Candidate tables are read largest-first and the search stops at the
        first one that identifies, because recognition is the whole cost of
        this call and a sheet carries several ruled tables that are plainly
        not coordinate tables. The order only decides which qualifying table
        is reported when a sheet somehow has two.
        """

        from reference_table import (
            MAX_TABLE_COLUMNS,
            MIN_TABLE_COLUMNS,
            MIN_TABLE_ROWS,
            extract_grid_tables,
            identify_reference_table,
        )
        from symbol_markers import build_templates, locate_markers

        page = image.convert("RGB")
        tables = extract_grid_tables(page)
        readable = sorted(
            (
                table
                for table in tables
                if table.row_count > MIN_TABLE_ROWS
                and MIN_TABLE_COLUMNS <= table.column_count <= MAX_TABLE_COLUMNS
            ),
            key=lambda table: (
                table.row_count,
                table.bbox.width * table.bbox.height,
            ),
            reverse=True,
        )[:MAX_TABLES_READ]

        reference = None
        for table in readable:
            reference = identify_reference_table(
                [table],
                [self._read_table_cells(page, table)],
            )
            if reference is not None:
                break

        if reference is None:
            return {"table": None, "markers": [], "table_count": len(tables)}

        templates = build_templates(
            page,
            {point.symbol: point.name_box for point in reference.points},
            reference.value_boxes,
        )
        markers = locate_markers(
            page,
            templates,
            excluded=[table.bbox for table in tables],
        )
        return {
            "table": reference,
            "markers": markers,
            "table_count": len(tables),
        }

    @staticmethod
    def _lines_from_boxes(
        boxes: list[dict[str, Any]], line_h: float
    ) -> list[str]:
        """
        Assemble detection boxes into text lines, in reading order.

        At a low render scale the detector breaks one printed line into several
        boxes whose ``y`` differ by a few pixels ("2" / "HOT" / "DIP GALVANIZE
        PER ASTM…"). Sorting on exact ``y`` interleaves those fragments and the
        paragraph comes out scrambled, so boxes are first grouped into bands one
        line high, then read left to right within each band.
        """
        if not boxes:
            return []

        # Walk the boxes by vertical centre and start a new line only where the
        # centres actually step down. Measuring against the first box of a row
        # instead would drop the third fragment of a line whose boxes drift by a
        # pixel or two each ("2" 337, "HOT" 339, "DIP GALVANIZE…" 330).
        # The band comes from the boxes themselves, not from the caller's
        # line_h: that is the median height of the numbered MARKERS, which on a
        # real sheet runs nearly twice the true line pitch and fuses note 1 into
        # note 2. A low percentile of the actual box heights is a safer floor
        # for one line, while ignoring the odd oversized box.
        heights = sorted(b["h"] for b in boxes)
        basis = heights[len(heights) // 4] if heights else line_h
        if basis <= 0:
            basis = max(line_h, 1.0)
        # Chaining alone can cascade — each box within the band of the last one,
        # so three printed lines fuse into a single row. The row's own extent is
        # therefore capped at about one line as well.
        band = max(basis * 0.6, 1.0)
        extent = max(basis * 0.9, band)
        ordered = sorted(boxes, key=lambda b: b["y"] + b["h"] / 2.0)
        rows: list[list[dict[str, Any]]] = []
        previous: float | None = None
        row_start: float = 0.0
        for b in ordered:
            centre = b["y"] + b["h"] / 2.0
            same_row = (
                previous is not None
                and centre - previous <= band
                and centre - row_start <= extent
            )
            if same_row:
                rows[-1].append(b)
            else:
                rows.append([b])
                row_start = centre
            previous = centre

        lines: list[str] = []
        for row in rows:
            row.sort(key=lambda b: b["x"])
            parts = [(b.get("text") or "").strip() for b in row]
            parts = [t for t in parts if t]
            if not parts:
                continue
            # A lone leading number is a point marker whose "." the recogniser
            # dropped ("2" + "HOT DIP…"). Put it back so the sheet can split on
            # it, rather than loosening the marker pattern for every line.
            if len(parts) > 1 and re.fullmatch(r"\d{1,2}", parts[0]):
                lines.append(f"{parts[0]}. " + " ".join(parts[1:]))
            else:
                lines.append(" ".join(parts))
        return lines

    def _reread_note_block(
        self,
        image: Image.Image,
        bounds: tuple[float, float, float, float],
        line_h: float,
        *,
        reach_up: float,
        ink: Any | None = None,
    ) -> list[tuple[str, list[Any]]]:
        """
        Re-read one notes paragraph from its own crop, at two text sizes.

        The page pass reads every line in the context of the whole sheet, and
        on some sheets that is poor: LP58's notes came back as "OFTTEAD" and
        "SPOLLEOM" from the page, and read perfectly from their own crop. The
        best size differs by sheet too — 47630's small notes need enlarging,
        LP58's large ones read best SHRUNK to half size — so the crop is read
        with a line about 28px and about 40px tall, and the caller keeps
        whichever reading it believes most (``note_blocks.reading_quality``).
        The old re-read only ever enlarged, so it could not fix the second
        kind at all.

        The crop reaches above the block by ``reach_up``: a numbered block's
        top is only as high as the first marker that was read, and the lines
        above it are exactly the ones that were missed. Only lines that
        belong to a paragraph with a line inside ``bounds`` are kept, so
        whatever else the crop picked up above or beside it is dropped.

        Returns ``(label, lines)`` per size that read anything, in page
        pixels. A failed re-read returns nothing, never raises: the notes
        already in hand must not be lost to it.

        NOTE: the section route's is_segment_worthy / has_dimension_value
        gates were tried on a re-read twice and measurably hurt both times
        (56103-0182B 16/24 -> 11/24, BS1801006.020 9/12 -> 7/12). Notes are
        prose; the value grammar does not belong on them.
        """
        from note_blocks import Fragment, build_blocks, build_lines

        x0, y0, x1, y1 = bounds
        pad_x = max(0.05 * (x1 - x0), 4.0)
        crop_box = (
            max(0, int(x0 - pad_x)),
            max(0, int(y0 - reach_up)),
            min(image.width, int(x1 + pad_x)),
            min(image.height, int(y1 + 0.6 * max(line_h, 1.0))),
        )
        if crop_box[2] - crop_box[0] < 8 or crop_box[3] - crop_box[1] < 8:
            return []
        crop = image.crop(crop_box)
        basis = line_h if line_h > 0 else 30.0

        readings: list[tuple[str, list[Any]]] = []
        for target in NOTE_REREAD_LINE_PX:
            factor = max(0.4, min(4.0, target / basis))
            factor = min(factor, 4000 / max(crop.width, crop.height, 1))
            scaled = (
                crop.resize(
                    (max(1, int(crop.width * factor)), max(1, int(crop.height * factor))),
                    Image.LANCZOS,
                )
                if abs(factor - 1.0) > 0.01
                else crop
            )
            try:
                found = self._detect_regions_ocr(scaled.convert("RGB"))
            except Exception:
                continue
            fragments = [
                Fragment(
                    text=strip_note_debris(str(b.get("text") or "")),
                    x=crop_box[0] + float(b["x"]) / factor,
                    y=crop_box[1] + float(b["y"]) / factor,
                    w=float(b["w"]) / factor,
                    h=float(b["h"]) / factor,
                    source="ocr",
                    confidence=float(b.get("conf") or 0.0),
                )
                for b in found
                if float(b.get("conf") or 0.0) >= NOTE_MIN_FRAGMENT_CONFIDENCE
            ]
            fragments = [f for f in fragments if f.text]
            # A reading that runs one box across a table's vertical rule has
            # fused two cells, which the page reading already took apart; it
            # is not a better reading of the note, whatever its score.
            if ink is not None and any(
                self._interior_rules(ink, f.x, f.y, f.w, f.h)
                for f in fragments
                if f.w >= 3.0 * f.h
            ):
                continue
            kept: list[Any] = []
            for block in build_blocks(build_lines(fragments, ink), ink):
                lines = block.all_lines
                inside = any(
                    x0 <= line.centre <= x1 and y0 <= line.ly + line.lh / 2 <= y1
                    for line in lines
                )
                if not inside:
                    continue
                kept.extend(
                    line
                    for line in block.lines
                    if line.ly + line.lh / 2 >= y0 - reach_up
                    and line.ly + line.lh / 2 <= y1 + 0.6 * basis
                    # Single-glyph debris between real lines ("E", "RS");
                    # a point marker is kept whatever follows it.
                    and (
                        _NOTE_POINT_RE.match(line.text)
                        or sum(c.isalpha() for c in line.text) >= 4
                    )
                )
            if kept:
                kept.sort(key=lambda line: (line.ly, line.lx))
                readings.append((f"reread@{factor:.2f}", kept))
        return readings

    def _repair_note_boxes(
        self,
        image: Image.Image,
        boxes: list[dict[str, Any]],
        ink: Any,
    ) -> list[dict[str, Any]]:
        """
        Re-read the line boxes the page pass got wrong, from their own crops.

        Two kinds, both measured on real sheets. A box that runs across a
        table's vertical rule holds two cells' text fused into one ("ALL
        DIMENSIONS ARE IN M.M.DIMENSIONAL TOLERANCES UNLESS"): it is cut at
        the rule and each side read alone. A wide box whose text is far too
        short for its width is a misread ("THNDIA" for a 1209px line of
        REMARKS): it is read again. A re-read replaces the box only when it
        is believed more (``note_blocks.reading_quality`` on the same scale).
        """
        out: list[dict[str, Any]] = []
        budget = NOTE_BOX_REPAIR_LIMIT
        for box in boxes:
            x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
            text = str(box.get("text") or "").strip()
            conf = float(box.get("conf") or 0.0)
            if budget <= 0 or w < 3.0 * h or h < 8:
                out.append(box)
                continue
            cuts = self._interior_rules(ink, x, y, w, h)
            density = len(text) / max(w / h, 1.0)
            garbled = density < GARBLED_TEXT_DENSITY or conf < GARBLED_MIN_CONFIDENCE
            if not cuts and not garbled:
                out.append(box)
                continue
            edges = [x] + cuts + [x + w]
            replacement: list[dict[str, Any]] = []
            for left, right in zip(edges, edges[1:]):
                if right - left < 0.8 * h:
                    continue
                budget -= 1
                replacement.extend(self._reread_box(image, left, y, right - left, h))
            def believed(items: list[dict[str, Any]]) -> float:
                return sum(
                    sum(c.isalpha() for c in str(b.get("text") or ""))
                    * float(b.get("conf") or 0.0) ** 2
                    for b in items
                )
            # Cut at a rule, the two cells are kept apart even when the
            # re-read is no better: the fused text is wrong either way.
            if replacement and (cuts or believed(replacement) > believed([box])):
                out.extend(replacement)
            else:
                out.append(box)
        return out

    @staticmethod
    def _interior_rules(ink: Any, x: float, y: float, w: float, h: float) -> list[float]:
        """x positions of vertical rules crossing a box's interior."""
        pad = 0.15 * h
        cuts: list[float] = []
        column = x + 0.08 * w
        step = max(1.0, 0.1 * h)
        while column < x + 0.92 * w:
            if ink.vertical_rule(column, column + step, y - pad, y + h + pad):
                if not cuts or column - cuts[-1] > h:
                    cuts.append(column + step / 2)
            column += step
        return cuts

    def _reread_box(
        self, image: Image.Image, x: float, y: float, w: float, h: float
    ) -> list[dict[str, Any]]:
        """Read one line box from its own crop, at the better of two sizes."""
        pad = 0.25 * h
        crop_box = (
            max(0, int(x - pad)),
            max(0, int(y - pad)),
            min(image.width, int(x + w + pad)),
            min(image.height, int(y + h + pad)),
        )
        if crop_box[2] - crop_box[0] < 8 or crop_box[3] - crop_box[1] < 8:
            return []
        crop = image.crop(crop_box)
        best: tuple[float, list[dict[str, Any]]] | None = None
        for target in NOTE_REREAD_LINE_PX:
            factor = max(0.4, min(4.0, target / max(h, 1.0)))
            factor = min(factor, 4000 / max(crop.width, crop.height, 1))
            scaled = (
                crop.resize(
                    (max(1, int(crop.width * factor)), max(1, int(crop.height * factor))),
                    Image.LANCZOS,
                )
                if abs(factor - 1.0) > 0.01
                else crop
            )
            try:
                found = self._detect_regions_ocr(scaled.convert("RGB"))
            except Exception:
                continue
            mapped = [
                {
                    "x": round(crop_box[0] + float(b["x"]) / factor, 1),
                    "y": round(crop_box[1] + float(b["y"]) / factor, 1),
                    "w": round(float(b["w"]) / factor, 1),
                    "h": round(float(b["h"]) / factor, 1),
                    "text": b.get("text", ""),
                    "conf": float(b.get("conf") or 0.0),
                }
                for b in found
            ]
            # Only the line that was asked about: the crop's padding catches
            # slivers of the lines above and below ("117", "or", "J").
            mapped = [
                b for b in mapped if y <= b["y"] + b["h"] / 2 <= y + h and b["h"] >= 0.5 * h
            ]
            score = sum(
                sum(c.isalpha() for c in str(b["text"])) * b["conf"] ** 2 for b in mapped
            )
            if mapped and (best is None or score > best[0]):
                best = (score, mapped)
        return best[1] if best else []

    def _rotated_text_boxes(
        self,
        image: Image.Image,
        boxes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], set[int]]:
        """
        Read vertical text upright: margin notes, side columns, labels on end.

        The page pass reads upright text only. Text set on end comes back as
        a column of tall boxes each holding a scrap of a word ("oughess",
        "imens"), and a sheet's "Do not scale / Remove burrs…" note printed
        up its left edge was lost that way. Tall boxes are clustered, each
        cluster's area is read turned both ways, and the turn that reads
        better is kept — only if it beats the scraps by a clear margin.

        Returns ``(boxes, replaced)``: the new boxes in page pixels, each
        carrying the ``angle`` its text runs at, and the indices of the tall
        boxes they replace.
        """
        tall = [
            i
            for i, b in enumerate(boxes)
            if float(b["h"]) >= ROTATED_TEXT_MIN_ASPECT * float(b["w"])
            and float(b["h"]) >= 20.0
        ]
        if len(tall) < ROTATED_TEXT_MIN_BOXES:
            return [], set()
        widths = sorted(float(boxes[i]["w"]) for i in tall)
        # Generous: the scraps of one vertical paragraph sit a line pitch
        # apart across and a word gap apart along, and a cluster cut in two
        # is read as two garbled halves. The whole cluster is re-read and
        # regrouped, so taking in too much costs nothing but pixels.
        reach = ROTATED_TEXT_REACH * widths[len(widths) // 2]

        # Union-find over tall boxes that touch once grown by ``reach``.
        parent = {i: i for i in tall}

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a_index, a in enumerate(tall):
            ba = boxes[a]
            for b in tall[a_index + 1:]:
                bb = boxes[b]
                if (
                    ba["x"] - reach <= bb["x"] + bb["w"]
                    and bb["x"] - reach <= ba["x"] + ba["w"]
                    and ba["y"] - reach <= bb["y"] + bb["h"]
                    and bb["y"] - reach <= ba["y"] + ba["h"]
                ):
                    parent[root(a)] = root(b)
        clusters: dict[int, list[int]] = {}
        for i in tall:
            clusters.setdefault(root(i), []).append(i)

        def quality(items: Iterable[tuple[str, float]]) -> float:
            return sum(
                sum(c.isalpha() for c in text) * conf * conf for text, conf in items
            )

        out: list[dict[str, Any]] = []
        replaced: set[int] = set()
        for members in clusters.values():
            if len(members) < ROTATED_TEXT_MIN_BOXES:
                continue
            left = max(0, int(min(boxes[i]["x"] for i in members) - reach))
            top = max(0, int(min(boxes[i]["y"] for i in members) - reach))
            right = min(image.width, int(max(boxes[i]["x"] + boxes[i]["w"] for i in members) + reach))
            bottom = min(image.height, int(max(boxes[i]["y"] + boxes[i]["h"] for i in members) + reach))
            if right - left < 8 or bottom - top < 8:
                continue
            crop = image.crop((left, top, right, bottom))
            width, height = crop.size
            upright = quality(
                (str(boxes[i].get("text") or ""), float(boxes[i].get("conf") or 0.0))
                for i in members
            )
            best: tuple[float, int, list[dict[str, Any]]] | None = None
            # PIL turns counter-clockwise; text angles are clockwise, as
            # pdfium reports them. Turning 270 levels text that runs up the
            # page (angle 270), turning 90 levels text running down (90).
            for turn in (270, 90):
                try:
                    found = self._detect_regions_ocr(crop.rotate(turn, expand=True))
                except Exception:
                    continue
                score = quality(
                    (str(b.get("text") or ""), float(b.get("conf") or 0.0)) for b in found
                )
                if best is None or score > best[0]:
                    best = (score, turn, found)
            if best is None or best[0] < ROTATED_TEXT_GAIN * upright:
                continue
            _, turn, found = best
            for b in found:
                bx, by, bw, bh = (float(b[k]) for k in ("x", "y", "w", "h"))
                if turn == 270:
                    px0, px1 = by, by + bh
                    py0, py1 = height - (bx + bw), height - bx
                    angle = 270.0
                else:
                    px0, px1 = width - (by + bh), width - by
                    py0, py1 = bx, bx + bw
                    angle = 90.0
                out.append(
                    {
                        "x": round(left + px0, 1),
                        "y": round(top + py0, 1),
                        "w": round(px1 - px0, 1),
                        "h": round(py1 - py0, 1),
                        "text": b.get("text", ""),
                        "conf": float(b.get("conf") or 0.0),
                        "angle": angle,
                    }
                )
            replaced.update(members)
        return out, replaced

    @staticmethod
    def _note_marker_points(
        boxes: list[dict[str, Any]],
    ) -> tuple[list[_NotePoint], int]:
        """Numbered markers that could open a note, and how many are needed.

        Three shapes: the punctuated "1." form, the bare "1 WORD WORD" form,
        and a lone number in its own box with the note's text beside it. The
        punctuated form is distinctive enough to be used alone whenever a
        sheet has it; the other two are only ever used together, because a
        sheet that prints its notes twice, once per language, routinely needs
        one shape for each block.

        """

        punctuated: list[_NotePoint] = []
        prose: list[_NotePoint] = []
        detached: list[_NotePoint] = []

        for index, box in enumerate(boxes):
            text = box.get("text") or ""
            match = _NOTE_POINT_RE.match(text)
            if match:
                punctuated.append((index, box, int(match.group(1)), box))
                continue
            match = _NOTE_POINT_PROSE_RE.match(text)
            if match:
                prose.append((index, box, int(match.group(1)), box))
                continue
            match = _NOTE_MARKER_ONLY_RE.match(text)
            if match:
                beside = OcrPipeline._prose_beside(box, boxes)
                if beside is not None:
                    detached.append(
                        (
                            index,
                            box,
                            int(match.group(1)),
                            OcrPipeline._union_box(box, beside),
                        )
                    )

        if len(punctuated) >= _NOTE_MIN_POINTS:
            return punctuated, _NOTE_MIN_POINTS
        return prose + detached, _NOTE_MIN_POINTS_UNPUNCTUATED

    @staticmethod
    def _prose_beside(
        marker: dict[str, Any],
        boxes: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """The run of words a lone number box is the marker for, if any."""

        line_h = max(float(marker["h"]), 1.0)
        nearest: dict[str, Any] | None = None
        for box in boxes:
            if box is marker:
                continue
            text = (box.get("text") or "").strip()
            if sum(character.isalpha() for character in text) < 3:
                continue
            gap = float(box["x"]) - (float(marker["x"]) + float(marker["w"]))
            if not 0.0 <= gap <= 4.0 * line_h:
                continue
            overlap = min(
                float(box["y"]) + float(box["h"]),
                float(marker["y"]) + line_h,
            ) - max(float(box["y"]), float(marker["y"]))
            if overlap < 0.5 * min(float(box["h"]), line_h):
                continue
            if nearest is None or float(box["x"]) < float(nearest["x"]):
                nearest = box
        return nearest

    @staticmethod
    def _union_box(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
        x0 = min(float(left["x"]), float(right["x"]))
        y0 = min(float(left["y"]), float(right["y"]))
        x1 = max(float(left["x"]) + float(left["w"]), float(right["x"]) + float(right["w"]))
        y1 = max(float(left["y"]) + float(left["h"]), float(right["y"]) + float(right["h"]))
        return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}

    @staticmethod
    def _note_point_groups(
        points: list[_NotePoint],
        *,
        minimum: int,
    ) -> list[list[_NotePoint]]:
        """Split markers into one group per numbered list, top to bottom.

        A sheet often prints the same notes twice, once per language, and the
        second list restarts its numbering. Splitting wherever the number
        stops climbing separates them, and also drops a misread marker — a
        "6" that came back as "0" — out of the list rather than rejecting the
        whole block over it, because the growth pass below picks its line up
        as ordinary prose anyway.
        """

        groups: list[list[_NotePoint]] = []
        current: list[_NotePoint] = []
        for point in sorted(points, key=lambda item: item[1]["y"]):
            if current and point[2] <= current[-1][2]:
                # A restart opens a new list; anything else that fails to
                # climb is a misread and is simply not a marker.
                if point[2] > 2:
                    continue
                groups.append(current)
                current = []
            current.append(point)
        if current:
            groups.append(current)
        # The list has to hang off one left edge, and has to start at its own
        # top — otherwise a column of unrelated numbered table rows, or a row
        # of lone numbers spread across the drawing, is swept up as "notes".
        aligned = (
            OcrPipeline._one_marker_column(group) for group in groups
        )
        return [
            group
            for group in aligned
            if len(group) >= minimum and group[0][2] <= 2
        ]

    @staticmethod
    def _one_marker_column(group: list[_NotePoint]) -> list[_NotePoint]:
        """Keep only the markers that hang off the group's own left edge."""

        if not group:
            return group
        lefts = sorted(float(point[1]["x"]) for point in group)
        median_left = lefts[len(lefts) // 2]
        heights = sorted(float(point[1]["h"]) for point in group)
        tolerance = max(
            4.0, heights[len(heights) // 2] * _NOTE_MARKER_COLUMN_TOLERANCE
        )
        return [
            point
            for point in group
            if abs(float(point[1]["x"]) - median_left) <= tolerance
        ]

    @staticmethod
    def _detect_notes_blocks(
        boxes: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], list[int]]]:
        """
        Recover the drawing's NOTES paragraphs, one region per numbered list.

        Every line of a notes block fails ``has_dimension_value`` — it opens
        with a word and carries nothing measurable — so ``segment`` drops the
        whole paragraph. The notes are still wanted on the inspection sheet,
        just not as dimensions, so each block is assembled here and returned
        as a single General Note region.

        Plural because a sheet routinely prints its notes twice, once per
        language, and reporting only the larger list leaves the other one to
        break into fragments that each come back as a balloon.

        The text is taken from the detection boxes rather than by re-reading
        the crop: each box is already one line, and preserving that line
        structure is what lets the sheet split the paragraph back into its
        numbered points. Re-reading a whole paragraph through the dimension
        recogniser would also lose the line breaks.

        Returns ``(region, indices)`` per block — the region and the indices
        of the boxes it consumed.
        """
        found, minimum = OcrPipeline._note_marker_points(boxes)
        return [
            block
            for group in OcrPipeline._note_point_groups(found, minimum=minimum)
            for block in (OcrPipeline._assemble_notes_block(boxes, group),)
            if block is not None
        ]

    @staticmethod
    def _assemble_notes_block(
        boxes: list[dict[str, Any]],
        points: list[_NotePoint],
    ) -> tuple[dict[str, Any], list[int]] | None:
        """Grow one numbered list into the paragraph it heads."""

        # The span box, not the marker box: when the number and its text were
        # detected separately the marker alone is a few pixels wide, and the
        # join test below is anchored on this span.
        spans = [span for _, _, _, span in points]
        left = min(b["x"] for b in spans)
        right = max(b["x"] + b["w"] for b in spans)
        line_h = sorted(b["h"] for b in spans)[len(spans) // 2]
        top = min(b["y"] for b in spans)
        bottom = max(b["y"] + b["h"] for b in spans)

        chosen = {index for index, _, _, _ in points}

        # Wrapped continuation lines sit between and below the markers, and the
        # heading sits just above. Grow the block until it stops absorbing
        # lines, so the tail of the LAST point is not left behind.
        #
        # The bounds below are what stop the block walking off down the page and
        # swallowing whatever table is printed under the notes: the horizontal
        # span is FROZEN at the span of the numbered markers (widening it would
        # loosen the test that decides what joins next), the ceiling and floor
        # are absolute, and a line only joins if it reads like prose.
        span_left, span_right = left, right
        ceiling = top - 2.0 * line_h
        floor = bottom + 6.0 * line_h

        # The paragraph can never continue past the top of the title block, so
        # the first title-block word below the notes becomes the hard floor.
        # Only a word under the notes' own column counts: a sheet that puts
        # its notes in the bottom-left corner has the title block BESIDE
        # them, and its cells capped the block at the height of the first
        # one, cutting off every note printed lower down.
        for b in boxes:
            beside = (
                b["x"] >= span_right + line_h or b["x"] + b["w"] <= span_left - line_h
            )
            if (
                not beside
                and b["y"] >= bottom
                and _TITLE_BLOCK_WORDS_RE.search((b.get("text") or ""))
            ):
                floor = min(floor, b["y"])

        def joins(b: dict[str, Any]) -> bool:
            text = (b.get("text") or "").strip()
            if not text:
                return False
            # A title-block cell is not part of the notes, wherever it sits.
            if _TITLE_BLOCK_WORDS_RE.search(text):
                return False
            # A wrapped note line is words. A stray dimension that happens to
            # sit under the block is not part of the paragraph.
            letters = sum(c.isalpha() for c in text)
            if letters < 3 or letters < 0.5 * len(text.replace(" ", "")):
                return False
            overlap = min(b["x"] + b["w"], span_right) - max(b["x"], span_left)
            return overlap > 0.5 * b["w"]

        grew = True
        while grew:
            grew = False
            for i, b in enumerate(boxes):
                if i in chosen or not joins(b):
                    continue
                if not (ceiling <= b["y"] and b["y"] + b["h"] <= bottom + 1.6 * line_h):
                    continue
                if b["y"] + b["h"] > floor:
                    continue
                chosen.add(i)
                top = min(top, b["y"])
                bottom = max(bottom, b["y"] + b["h"])
                grew = True

        members = [boxes[i] for i in chosen]
        lines = OcrPipeline._lines_from_boxes(members, line_h)
        # Keep the heading out of the text: the sheet writes its own NOTES row.
        lines = [ln for ln in lines if ln and not _NOTES_HEADING_RE.match(ln)]
        if not lines:
            return None

        confs = [float(b.get("conf") or 0.0) for b in members]
        # The box encloses every line the block took, not only the markers:
        # a wrapped line routinely runs past the widest numbered one, and a
        # box cut short there leaves its tail to be ballooned on its own.
        left = min(left, min(float(b["x"]) for b in members))
        right = max(right, max(float(b["x"]) + float(b["w"]) for b in members))
        region = {
            "bbox": {
                "x": round(left, 1),
                "y": round(top, 1),
                "width": round(right - left, 1),
                "height": round(bottom - top, 1),
            },
            "text": "\n".join(lines),
            "confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
            "type": "General Note",
            "category": "General Note",
            "subtype": None,
            "label": "General Notes",
            "orientation": "horizontal",
            "rotation": 0,
            "needs_review": False,
            "agreement": 0.0,
            "engine": "paddleocr",
            "symbols_detected": None,
        }
        # Carried for the enlarged re-read; stripped before the region is
        # returned to the client.
        region["_bounds"] = (left, top, right, bottom)
        region["_line_h"] = line_h
        return region, sorted(chosen)


    @staticmethod
    def _detect_notes_block(
        boxes: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, list[int]]:
        """The one largest notes paragraph, for the single-region callers."""

        blocks = OcrPipeline._detect_notes_blocks(boxes)
        if not blocks:
            return None, []
        return max(blocks, key=lambda block: len(block[1]))

    @staticmethod
    def _region_from_result(
        res: dict[str, Any],
        bbox: dict[str, float],
        text: str,
    ) -> dict[str, Any]:
        """Assemble one segment region dict from a `recognize` result."""
        return {
            "bbox": bbox,
            "text": text,
            # What the recogniser actually returned, before any repair,
            # symbol injection or normalisation. ``text`` is the normalised
            # value; this is the audit trail for it.
            "raw_text": str(res.get("raw_ocr") or ""),
            "confidence": res.get("confidence", 0.0),
            "type": res.get("type"),
            "category": res.get("category"),
            "subtype": res.get("subtype"),
            "label": res.get("label"),
            "orientation": res.get("orientation", "horizontal"),
            "rotation": res.get("rotation", 0),
            "needs_review": res.get("needs_review", False),
            "agreement": res.get("agreement", 0.0),
            "engine": res.get("engine", "paddleocr"),
            "symbols_detected": res.get("symbols_detected"),
        }

    @staticmethod
    def _cluster_row_count(cluster: list[dict[str, Any]]) -> int:
        """
        Number of distinct horizontal text rows among a cluster's member boxes.

        Boxes that don't overlap on the y-axis sit on separate rows. Two stacked
        close-proximity callouts fuse into one cluster whose members span two y
        bands; this reports that so `segment` can attempt a content split even
        when the fused single-line read collapsed to one value.
        """
        spans = sorted((b["y"], b["y"] + b["h"]) for b in cluster)
        rows: list[list[float]] = []
        for y0, y1 in spans:
            for r in rows:
                if not (y1 <= r[0] or y0 >= r[1]):  # overlaps this band in y
                    r[0], r[1] = min(r[0], y0), max(r[1], y1)
                    break
            else:
                rows.append([y0, y1])
        return len(rows)

    @staticmethod
    def _region_from_result(
        res: dict[str, Any],
        bbox: dict[str, float],
        text: str,
    ) -> dict[str, Any]:
        """Assemble one segment region dict from a `recognize` result."""
        return {
            "bbox": bbox,
            "text": text,
            # What the recogniser actually returned, before any repair,
            # symbol injection or normalisation. ``text`` is the normalised
            # value; this is the audit trail for it.
            "raw_text": str(res.get("raw_ocr") or ""),
            "confidence": res.get("confidence", 0.0),
            "type": res.get("type"),
            "category": res.get("category"),
            "subtype": res.get("subtype"),
            "label": res.get("label"),
            "orientation": res.get("orientation", "horizontal"),
            "rotation": res.get("rotation", 0),
            "needs_review": res.get("needs_review", False),
            "agreement": res.get("agreement", 0.0),
            "engine": res.get("engine", "paddleocr"),
            "symbols_detected": res.get("symbols_detected"),
        }

    @staticmethod
    def _prefer_detection_text(
        cluster: list[dict[str, Any]], res: dict[str, Any], text: str
    ) -> str:
        """
        Fall back to the detector's own read when the crop re-read lost a tail.

        The detection pass reads each box in full-crop context; the per-cluster
        ``recognize`` re-reads a tight crop that may clip a small trailing part
        (``45°±3°`` → ``45°``). When a single-box cluster's detection text is a
        confident superset of the re-read (same leading digits, more content),
        compose that instead. Never replaces a read with something that
        disagrees on the digits already read.
        """
        import re

        from segment_quality import is_segment_worthy, strip_foreign_glyphs

        if len(cluster) != 1:
            return text
        det = (cluster[0].get("text") or "").strip()
        conf = float(cluster[0].get("conf") or 0.0)
        if not det or conf < 0.85 or det == text:
            return text
        d_text = re.sub(r"\D", "", text)
        d_det = re.sub(r"\D", "", det)
        if not d_det:
            return text
        # The tight re-read failed outright ("四1", "E") while the detector read
        # a complete value ("R1") — take the detector's read.
        rescue = not is_segment_worthy(text) and is_segment_worthy(det)
        clipped_tail = bool(d_text) and d_det.startswith(d_text) and len(d_det) > len(d_text)
        # "/10.03B" vs detector "// 0.03 B": the re-read turned a frame glyph's
        # stroke into a leading "1". Same digits after that stroke, and the
        # detector saw a GD&T symbol where the stroke is.
        stroke_prefix = (
            d_text.endswith(d_det)
            and set(d_text[: len(d_text) - len(d_det)]) == {"1"}
            and any(g in det for g in ("//", "∥", "⟂", "⊥", "∠", "◎", "⌖", "○", "↗"))
        )
        if not (rescue or clipped_tail or stroke_prefix):
            return text
        symbols = DetectedSymbols(**(res.get("symbols_detected") or {}))
        composed = compose_engineering_dimension(det, None, symbols)
        new = strip_foreign_glyphs((composed.text or "").strip())
        if not new or re.sub(r"\D", "", new) != d_det or not is_segment_worthy(new):
            return text
        res["text"] = new
        res["type"] = composed.kind
        res["confidence"] = min(float(res.get("confidence") or 0.0), conf)
        feature = classify_feature(new, symbols=res.get("symbols_detected") or {})
        res["category"], res["subtype"], res["label"] = (
            feature.category, feature.subtype, feature.label,
        )
        return new


    def _split_stacked_cluster(
        self,
        image: Image.Image,
        coords: tuple[int, int, int, int],
        *,
        debug_dump: bool = False,
        debug_dump_force: bool = False,
        min_values: int = 2,
    ) -> list[dict[str, Any]] | None:
        """
        Re-segment one cluster that read back as multiple stacked values.

        Detects text rows inside the cluster crop with a tighter merge margin so
        the stacked callouts separate, then runs the full `recognize` pipeline
        per row (so each gets its own dual-unit repair and balloon box). Returns
        the per-row regions, or ``None`` when the crop doesn't actually split
        into at least ``min_values`` worthy values (leaving the original single
        region untouched). The default of two is for a cluster whose fused read
        was itself a value; a caller that already knows the fused read is NOT
        one value passes one, because peeling a single callout out of the
        label it was glued to is the whole point of splitting it.
        """
        from region_cluster import (
            cluster_boxes,
            order_clusters,
            split_mixed_clusters,
            union_bbox,
        )
        from segment_quality import (
            has_dimension_value,
            is_segment_worthy,
            strip_foreign_glyphs,
        )
        from stroke_filter import is_stray_line

        cx0, cy0, cx1, cy1 = coords
        sub = image.crop((cx0, cy0, cx1, cy1))
        sub_boxes = self.detect_regions(sub)
        if len(sub_boxes) < 2:
            return None

        sub_clusters = order_clusters(
            split_mixed_clusters(
                cluster_boxes(
                    sub_boxes,
                    margin_ratio=0.45,  # tighter than the top level -> splits rows
                    img_w=cx1 - cx0,
                    img_h=cy1 - cy0,
                )
            )
        )
        if len(sub_clusters) < 2:
            return None

        m = 4
        out: list[dict[str, Any]] = []
        for c in sub_clusters:
            u = union_bbox(c)
            rx0 = max(0, int(cx0 + u["x"] - m))
            ry0 = max(0, int(cy0 + u["y"] - m))
            rx1 = min(image.width, int(cx0 + u["x"] + u["width"] + m))
            ry1 = min(image.height, int(cy0 + u["y"] + u["height"] + m))
            if rx1 - rx0 < 1 or ry1 - ry0 < 1:
                continue
            crop = image.crop((rx0, ry0, rx1, ry1))
            res = self.recognize(
                crop,
                debug_dump=debug_dump,
                debug_dump_force=debug_dump_force,
                compute_text_bbox=False,
            )
            t = strip_foreign_glyphs((res.get("text") or "").strip())
            t = self._prefer_detection_text(c, res, t)
            if not t or not is_segment_worthy(t) or is_stray_line(crop, t):
                continue
            if not has_dimension_value(t):
                continue
            bbox = {
                "x": round(cx0 + u["x"], 1),
                "y": round(cy0 + u["y"], 1),
                "width": round(u["width"], 1),
                "height": round(u["height"], 1),
            }
            out.append(self._region_from_result(res, bbox, t))

        return out if len(out) >= max(1, min_values) else None

    def _split_at_interior_rules(
        self,
        image: Image.Image,
        ink: Any,
        box: Mapping[str, float],
    ) -> list[dict[str, Any]] | None:
        """
        Cut one line of text at the vertical rules crossing it, and read each side.

        Two chained dimensions written either side of their shared extension
        line ("16.8 | 10.7") are detected as one line, and the rule between
        them reads as a glyph: "16.81±0.7" on 129E01. The rule is ink down
        the whole line and past it, which a "1" never is. Each side is read
        alone, trimmed of any rule along its own edges. ``None`` when no rule
        crosses the line or a side does not read as text.
        """
        from segment_quality import strip_foreign_glyphs

        x, y = float(box["x"]), float(box["y"])
        w, h = float(box["width"]), float(box["height"])
        if h < 8 or w < 2.5 * h:
            return None
        cuts = self._interior_rules(ink, x, y, w, h)
        if not cuts:
            return None
        pad = 0.15 * h
        step = max(1.0, 0.1 * h)

        def trim(left: float, right: float) -> tuple[float, float]:
            # A side ends on the rule it was cut at, and may start or end on
            # another a few pixels inside the detected box. Within half a line
            # height of each end, cut past the innermost rule found there.
            reach = int(0.5 * h / step)
            new_left, new_right = left, right
            for i in range(reach):
                column = left + i * step
                if ink.vertical_rule(column, column + step, y - pad, y + h + pad):
                    new_left = column + step
            for i in range(reach):
                column = right - (i + 1) * step
                if ink.vertical_rule(column, column + step, y - pad, y + h + pad):
                    new_right = column
            if new_right - new_left < h:
                return left, right
            return new_left, new_right

        edges = [x] + cuts + [x + w]
        pieces: list[dict[str, Any]] = []
        for left, right in zip(edges, edges[1:]):
            left, right = trim(left, right)
            if right - left < 0.8 * h:
                continue
            crop_box = (
                max(0, int(left)),
                max(0, int(y - 6)),
                min(image.width, int(right)),
                min(image.height, int(y + h + 6)),
            )
            res = self.recognize(image.crop(crop_box), compute_text_bbox=False)
            text = strip_foreign_glyphs((res.get("text") or "").strip())
            if not text:
                return None
            bbox = {
                "x": round(left, 1),
                "y": round(y, 1),
                "width": round(right - left, 1),
                "height": round(h, 1),
            }
            pieces.append(self._region_from_result(res, bbox, text))
        return pieces if len(pieces) >= 2 else None

    @staticmethod
    def _oriented_box_from_rot(
        bx: float, by: float, bw: float, bh: float, inv: Any
    ) -> dict[str, float]:
        """
        Map a rotated-frame axis box to a source-frame *oriented* rectangle.

        Unlike ``_bbox_rot_to_source`` (which loses orientation by taking the
        AABB of the 4 mapped corners — loose for diagonal text), this returns the
        tight rotated rectangle the frontend can draw with a Konva ``rotation``:
        the top-left corner mapped to source, the (rotation-preserved) width and
        height, and the clockwise screen-angle of the box's own x-axis.
        """
        import math

        ox = inv[0, 0] * bx + inv[0, 1] * by + inv[0, 2]
        oy = inv[1, 0] * bx + inv[1, 1] * by + inv[1, 2]
        # The box's local +x (its reading direction) maps to (inv[0,0], inv[1,0]);
        # atan2(dy, dx) with y-down is Konva's clockwise rotation.
        angle = math.degrees(math.atan2(inv[1, 0], inv[0, 0]))
        return {
            "x": round(ox, 1),
            "y": round(oy, 1),
            "width": round(bw, 1),
            "height": round(bh, 1),
            "rotation": round(angle, 1),
        }

    def _slant_neighbourhoods(
        self,
        image: Image.Image,
        det_boxes: list[dict[str, Any]],
        *,
        margin_frac: float = 1.0,
        expand_frac: float = 0.2,
        max_rois: int = 3,
    ) -> list[tuple[int, int, int, int]]:
        """
        Regions of the crop that contain diagonal text, from the detector's quads.

        Diagonal callouts sit in a few small neighbourhoods, and working on those
        rather than the whole selection matters for accuracy, not just speed:
        detection upscales a small image and not a large one, so the quad (and
        therefore the measured angle) is markedly more accurate on a local region
        than on a full sheet. Boxes are grouped when their inflated extents
        touch, and each group returns a padded, clamped bounding region.

        The padding is generous on purpose: a callout's detection box covers the
        value but not always its stacked deviation or its leader, and a region
        cropped tight to the boxes detects differently from one with room around
        it.
        """
        iw, ih = image.size
        slanted: list[dict[str, Any]] = []
        for box in det_boxes or []:
            # The branch's detector keeps a text line's corners under "polygon";
            # this pass was written against "quad". Same four points.
            angle = self._quad_angle(box.get("quad") or box.get("polygon"))
            if angle is None or abs(angle) < 8.0 or abs(angle) > 82.0:
                continue
            if box.get("w", 0) <= 1 or box.get("h", 0) <= 1:
                continue
            slanted.append(box)
        if not slanted:
            return []

        def extent(b: dict[str, Any]) -> tuple[float, float, float, float]:
            pad = max(b["w"], b["h"]) * margin_frac
            return (b["x"] - pad, b["y"] - pad,
                    b["x"] + b["w"] + pad, b["y"] + b["h"] + pad)

        parent = list(range(len(slanted)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        rects = [extent(b) for b in slanted]
        for i in range(len(slanted)):
            for j in range(i + 1, len(slanted)):
                a, b = rects[i], rects[j]
                if not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj

        groups: dict[int, list[int]] = {}
        for i in range(len(slanted)):
            groups.setdefault(find(i), []).append(i)

        rois: list[tuple[float, tuple[int, int, int, int]]] = []
        for members in groups.values():
            xs0 = min(rects[i][0] for i in members)
            ys0 = min(rects[i][1] for i in members)
            xs1 = max(rects[i][2] for i in members)
            ys1 = max(rects[i][3] for i in members)
            # Widen by a fraction of the region's own size. The slant vote and
            # the detector both behave better with surrounding context than on a
            # region cropped to the ink, and a callout's leader and stacked
            # deviation often reach past the boxes that located it.
            grow_x = (xs1 - xs0) * expand_frac
            grow_y = (ys1 - ys0) * expand_frac
            x0 = max(0, int(xs0 - grow_x))
            y0 = max(0, int(ys0 - grow_y))
            x1 = min(iw, int(xs1 + grow_x))
            y1 = min(ih, int(ys1 + grow_y))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            weight = sum(max(slanted[i]["w"], slanted[i]["h"]) for i in members)
            rois.append((weight, (x0, y0, x1, y1)))
        rois.sort(key=lambda r: r[0], reverse=True)
        return [r[1] for r in rois[:max_rois]]

    def _neighbourhood_sign(
        self,
        det_boxes: list[dict[str, Any]],
        roi: tuple[int, int, int, int],
    ) -> float | None:
        """
        Which way the diagonal text in ``roi`` leans, from the detector's quads.

        A quad's magnitude drifts for steeply slanted text, but its sign does
        not, and knowing the sign halves the passes the caller has to make.
        """
        x0, y0, x1, y1 = roi
        total = 0.0
        for box in det_boxes:
            # The branch's detector keeps a text line's corners under "polygon";
            # this pass was written against "quad". Same four points.
            angle = self._quad_angle(box.get("quad") or box.get("polygon"))
            if angle is None or abs(angle) < 8.0 or abs(angle) > 82.0:
                continue
            cx = box["x"] + box["w"] / 2.0
            cy = box["y"] + box["h"] / 2.0
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            total += max(box["w"], box["h"]) * (1.0 if angle >= 0 else -1.0)
        if total == 0.0:
            return None
        return 1.0 if total > 0 else -1.0

    @staticmethod
    def _leader_angles_for_roi(
        lines: list[dict[str, float]],
        roi: tuple[int, int, int, int],
        *,
        max_angles: int = 2,
    ) -> list[float]:
        """
        Angles of the leader lines that run through ``roi``, longest first.

        A callout lettered along a leader shares that leader's direction, so
        this is the angle to level by — measured from a long straight stroke
        rather than voted from the text's own strokes. Unlike that vote it does
        not weaken as the selection grows, which is what made the two fit
        callouts unreadable on a full sheet.
        """
        x0, y0, x1, y1 = roi
        angles: list[float] = []
        for line in lines:
            lx0, lx1 = sorted((line["x1"], line["x2"]))
            ly0, ly1 = sorted((line["y1"], line["y2"]))
            # The leader must actually pass through this region.
            if lx1 < x0 or lx0 > x1 or ly1 < y0 or ly0 > y1:
                continue
            angle = float(line["angle"])
            if all(abs(angle - kept) > 6.0 for kept in angles):
                angles.append(angle)
            if len(angles) >= max_angles:
                break
        return angles

    def _angled_in_roi(
        self,
        image: Image.Image,
        *,
        sign: float | None = None,
        max_magnitudes: int = 1,
        weight_floor: float | None = None,
        fallback_angles: list[float] | None = None,
        tally: StepHandle | None = None,
    ) -> list[dict[str, Any]]:
        """
        Read the diagonal callouts in one image, levelling it by its own slant.

        The slant magnitude comes from the Hough vote over this image, so a
        tighter image gives a sharper answer. ``sign`` resolves the vote's
        sign ambiguity when the caller already knows which way the text leans
        (from the detector's quads), halving the number of passes and leaving
        room to try more magnitudes instead. ``weight_floor`` lowers the bar a
        magnitude must clear to be worth trying, which is safe once the caller
        has established that this region really does hold diagonal text.

        ``fallback_angles`` is used only when the vote finds nothing at all —
        the angles of the leader lines running through this region. Measuring a
        long straight stroke works at any scale, so it covers regions where the
        vote over text strokes is too weak to name an angle. It does not
        override the vote, which measured better wherever both had an opinion.

        ``tally`` collects, for the run report, what became of each levelled
        cluster: skipped before OCR, read and rejected (by reason), or kept.
        """
        import re

        from image_preprocess import cad_ink_to_gray
        from region_cluster import cluster_boxes, union_bbox
        from region_detect import dominant_slant_angles
        from segment_quality import (
            contains_annotation_note,
            count_dimension_values,
            has_dimension_value,
            is_annotation_note,
            is_segment_worthy,
            strip_foreign_glyphs,
        )
        from stroke_filter import is_stray_line

        tally = tally or StepHandle()
        iw, ih = image.size
        # Preferred source: the angle each detection reports for itself. It is
        # exact, per callout, and free — the detector already computed it.
        vote_args: dict[str, Any] = {"max_magnitudes": max_magnitudes}
        if weight_floor is not None:
            vote_args["min_weight_frac"] = weight_floor
        magnitudes = dominant_slant_angles(image, **vote_args)

        angles: list[float] = []
        for m in magnitudes:
            if sign is None:
                # A slant bucket is sign-ambiguous (a line at +a and -a land in
                # the same bucket), so try both and let worthiness and dedupe
                # drop the wrong one.
                angles.extend((-m, m))
            else:
                angles.append(round(sign * m, 1))
        # Knowing the sign buys a third magnitude for the same pass count.
        voted = angles[: 3 if sign is not None else 2]
        # A leader's angle is measured from the line the text is written on, so
        # it is exact; the vote's is a 1°-bucket estimate over ink. That
        # difference decides whether a deviation stack reads as ``+0.070/0`` or
        # runs together as ``+0.0700``, so leaders are tried first and the vote
        # fills the remaining slots.
        angles = []
        for candidate in list(fallback_angles or []) + voted:
            if all(abs(candidate - kept) > 6.0 for kept in angles):
                angles.append(candidate)
        angles = angles[:4]
        if not angles:
            return []

        # Slanted callouts are thin and the client renders drawings for a
        # viewer, not for OCR. At that size "0.5×45°" came back as "6" and
        # "Ø20H10 +0.084" as "084H1000"; the same text read cleanly from a
        # sheet rendered twice as large. Levelling is already a resample, so
        # the enlargement is free here — it rides in the same affine.
        roi_edge = max(image.size)
        roi_scale = (
            1.0 if roi_edge >= _ANGLED_MIN_EDGE
            else min(3.0, _ANGLED_MIN_EDGE / max(roi_edge, 1))
        )

        found: list[dict[str, Any]] = []
        for angle in angles:
            with step(
                "Level and detect",
                "Level the area at one candidate angle and re-detect its text",
            ) as detected:
                rimg, inv = self._rotate_expand(image, angle, scale=roi_scale)
                raw = self._paddle_det_boxes(
                    cad_ink_to_gray(rimg).convert("RGB")
                )
                detected.count(boxes=len(raw or []))
            rw, rh = rimg.size
            # Detect again on the *levelled* ink. The quads told us the angle,
            # but a detector box for steeply slanted text is a poor fit — it
            # misses a stacked deviation and merges neighbours. Once the text is
            # horizontal the detector is accurate, which is what makes the
            # value-plus-deviation grouping below work. (Do NOT reuse the full
            # detect_regions/cluster pipeline here — its 90° pass and aggressive
            # merge fuse the now-diagonal axis text into giant blobs.)
            if not raw:
                continue
            # The detector's own read rides along: it is only used to skip a
            # cluster not worth a full read (see below).
            boxes = [
                {"x": b["x"], "y": b["y"], "w": b["w"], "h": b["h"],
                 "text": b.get("text", "")}
                for b in raw
                if b["w"] > 1 and b["h"] > 1
                and not is_annotation_note(b.get("text", ""))
            ]
            if not boxes:
                continue
            scale = self._text_scale(boxes)
            if scale:
                # Keep only what reads as a single line at THIS angle. Text
                # belonging to a different leader is still slanted here, so the
                # detector returns it as a tall blob — and that blob bridges the
                # two callouts into one cluster, which is how a levelled pass
                # ruins the very callout it was meant to read.
                upright_here = [b for b in boxes if b["h"] <= scale * 2.2]
                if upright_here:
                    boxes = upright_here
            # Tight merge only: join split fragments of one callout, never span
            # separate callouts. Cap the union so nothing balloons.
            # Pass the measured line height: this box set is one or two callouts
            # plus specks, where cluster_boxes' own median is unreliable.
            clusters = cluster_boxes(
                boxes, margin_ratio=0.3, img_w=rw, img_h=rh, text_scale=scale
            )

            margin = 6
            for cluster in clusters:
                ub = union_bbox(cluster)
                cx0 = max(0, int(ub["x"] - margin))
                cy0 = max(0, int(ub["y"] - margin))
                cx1 = min(rw, int(ub["x"] + ub["width"] + margin))
                cy1 = min(rh, int(ub["y"] + ub["height"] + margin))
                if cx1 - cx0 < 1 or cy1 - cy0 < 1:
                    continue
                # A callout is at most a few lines across (value + tolerance
                # stack) and a dozen or so long. Judge that against the text
                # size in this frame, not the crop: a crop-fraction cap threw
                # away clean reads on a zoomed-in selection, and rejected the
                # larger of two fit callouts purely because it sat in a small
                # rotated canvas.
                if scale and (
                    min(ub["width"], ub["height"]) > scale * 4.0
                    or max(ub["width"], ub["height"]) > scale * 12.0
                ):
                    tally.count(skipped_oversized=1)
                    continue
                # The detection above already read every box. A value needs a
                # digit, and a cluster whose detector read has none almost never
                # gains one on the full read: on 113-M02-292A and 129E01 this
                # skipped ~1 in 4 reads and published the same values.
                if not any(
                    c.isdigit() for b in cluster for c in b.get("text", "")
                ):
                    tally.count(skipped_no_digit=1)
                    continue
                sub = rimg.crop((cx0, cy0, cx1, cy1))
                # The square-patch test below, at the lowest bar any text gets.
                # It depends only on the ink, so ink this squat is rejected
                # whatever the read says; deciding before the read is the same
                # outcome without the OCR.
                ink = self._ink_extent(sub)
                if ink is not None:
                    ix0, iy0, ix1, iy1 = ink
                    if (
                        ix1 - ix0 >= 4
                        and iy1 - iy0 >= 4
                        and max(ix1 - ix0, iy1 - iy0)
                        < min(ix1 - ix0, iy1 - iy0) * _levelled_min_aspect("")
                    ):
                        tally.count(skipped_square_patch=1)
                        continue
                with step(
                    "Read callout",
                    "OCR one levelled callout crop (plus a stacked-deviation re-read)",
                ):
                    res = self.recognize(sub, compute_text_bbox=False)
                    text = strip_foreign_glyphs((res.get("text") or "").strip())
                    # A value with stacked deviations reads back interleaved.
                    # Only worth a finer pass when the text is long enough to
                    # hold one.
                    if sum(c.isdigit() for c in text) >= 5:
                        text = self._stacked_deviation_read(sub, res) or text
                tally.count(read=1)
                # "0.2-0.3×45°R1": a radius callout drawn right after the
                # chamfer is a second value; keep the chamfer.
                m_tail = re.match(r"^(.*\d°)\s*[Rr]\d[\d.]*$", text)
                if m_tail:
                    text = m_tail.group(1)
                # A fit class and a chamfer are never the same callout: "Ø18H10"
                # tolerances a bore, "0.5×45°" breaks an edge. Both in one
                # levelled read means this crop bridged two callouts on
                # neighbouring leaders and ran their text together
                # ("115H10.5×45°"). count_dimension_values scores that as one
                # value because it is a single unbroken token, so it needs its
                # own guard. The per-leader passes read each callout properly,
                # so the fusion is dropped rather than balloonned.
                if re.search(r"\d\s*[Hh]\d", text) and re.search(
                    r"[xX×]\s*\d{1,3}\s*°", text
                ):
                    tally.count(rejected_fused=1)
                    continue
                if not text or not is_segment_worthy(text):
                    tally.count(rejected_not_text=1)
                    continue
                if not has_dimension_value(text):
                    tally.count(rejected_no_value=1)
                    continue
                # A rotated re-read is speculative: the upright passes already
                # had their turn at this ink. An unconfident one is noise, and
                # on a wide selection that noise is what puts a tilted box over
                # a feature-control frame.
                if float(res.get("confidence") or 0.0) < 0.80:
                    tally.count(rejected_low_confidence=1)
                    continue
                # The box has to fit what it reports. A levelled cluster covering
                # far more area than its own characters occupy is a box drawn
                # around mostly empty drawing, which is what a stray balloon over
                # a watermark or a title block looks like on screen.
                if scale:
                    content = 0.6 * len(text) * scale * scale
                    if ub["width"] * ub["height"] > max(2.5 * content, 3.0 * scale * scale):
                        tally.count(rejected_loose_box=1)
                        continue
                # Note wording mixed into digits means this rotated crop fused a
                # callout with an annotation; the upright pass already has the
                # values, so drop it rather than emit the blob.
                if contains_annotation_note(text):
                    tally.count(rejected_note=1)
                    continue
                if is_stray_line(sub, text):
                    tally.count(rejected_stray_line=1)
                    continue
                # A single slanted callout is ONE line of text, optionally with
                # its tolerance stacked above/below it. Judge fusion by that
                # structure — rows in the levelled frame — rather than by a raw
                # digit count, which a legitimate fit callout
                # (``Ø20H10 +0.084/0``, 9 digits) trips.
                if (
                    count_dimension_values(text) >= 2
                    or self._cluster_row_count(cluster) > 3
                    or sum(c.isdigit() for c in text) > 14
                ):
                    tally.count(rejected_several_values=1)
                    continue
                # Shrink the cluster box onto the ink it actually contains, so
                # the balloon hugs the writing instead of the hull plus margin.
                box_x, box_y = ub["x"], ub["y"]
                box_w, box_h = ub["width"], ub["height"]
                if ink is not None:
                    ix0, iy0, ix1, iy1 = ink
                    if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                        box_x, box_y = cx0 + ix0, cy0 + iy0
                        box_w, box_h = ix1 - ix0, iy1 - iy0
                        # Writing along a leader is elongated once the box is on
                        # the ink. A square patch is not a line of text, it is a
                        # piece of the part caught at this angle.
                        if max(box_w, box_h) < min(box_w, box_h) * (
                            _levelled_min_aspect(text)
                        ):
                            tally.count(rejected_square_patch=1)
                            continue
                bbox = self._bbox_rot_to_source(
                    box_x, box_y, box_w, box_h, inv, iw, ih
                )
                if bbox is None:
                    tally.count(rejected_off_image=1)
                    continue
                tally.count(values=1)
                region = self._region_from_result(res, bbox, text)
                region["rotation"] = round(float(angle), 1)
                # Tight rotated rectangle for the frontend to draw; bbox stays the
                # loose AABB so dedupe/anchor logic remains axis-aligned.
                region["oriented_box"] = self._oriented_box_from_rot(
                    box_x, box_y, box_w, box_h, inv
                )
                found.append(region)

        return found

    @staticmethod
    def _dedupe_angled(
        angled: list[dict[str, Any]], base_regions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Keep angled reads that add something new.

        A diagonal callout's upright AABB is loose, so area-overlap dedupe would
        wrongly clobber neighbouring upright regions. Instead we drop an angled
        region only when its own centre sits inside a base region whose text
        already contains the same digit string (i.e. the value is genuinely a
        re-read), and drop angled-vs-angled duplicates the same way — never
        removing a base region.
        """
        import re

        import math

        from geom_utils import overlap_frac as geom_overlap_frac
        from geom_utils import polygon_area, region_polygon

        def digits(t: str) -> str:
            return re.sub(r"\D", "", t or "")

        def center(r: dict[str, Any]) -> tuple[float, float]:
            # The tight oriented box centre is exact; the AABB of a diagonal
            # box is loose and its centre can fall outside a neighbour it
            # actually re-read.
            ob = r.get("oriented_box")
            if ob:
                a = math.radians(ob["rotation"])
                hx, hy = ob["width"] / 2.0, ob["height"] / 2.0
                return (
                    ob["x"] + hx * math.cos(a) - hy * math.sin(a),
                    ob["y"] + hx * math.sin(a) + hy * math.cos(a),
                )
            b = r["bbox"]
            return (b["x"] + b["width"] / 2.0, b["y"] + b["height"] / 2.0)

        def inside(pt: tuple[float, float], r: dict[str, Any]) -> bool:
            b = r["bbox"]
            return (
                b["x"] <= pt[0] <= b["x"] + b["width"]
                and b["y"] <= pt[1] <= b["y"] + b["height"]
            )

        def same_value(d: str, other: str) -> bool:
            """Digit strings of one value read twice (one may carry junk)."""
            if not d or not other:
                return False
            if d in other or other in d:
                return True
            # Same length, at most one digit differs: "753" vs "153" is the
            # same callout with one stroke-confused glyph.
            if len(d) == len(other) and len(d) >= 3:
                return sum(a != b for a, b in zip(d, other)) <= 1
            return False

        def overlaps(r: dict[str, Any], other: dict[str, Any]) -> bool:
            # Tight-rectangle overlap first: two callouts on parallel leaders
            # share almost no ink even where their axis-aligned hulls do.
            if geom_overlap_frac(r, other) >= 0.4:
                return True
            return inside(center(r), other) or inside(center(other), r)

        def symbol_count(t: str) -> int:
            return sum(t.count(ch) for ch in "Ø°±×/↧⌴⌵")

        def junk_letters(t: str) -> int:
            # Letters that belong on a dimension: the H of a fit class, R for a
            # radius, X as a multiplier. Anything else in a numeric callout is a
            # stray stroke the recogniser turned into a letter.
            return sum(1 for c in t or "" if c.isalpha() and c not in "HRXhrx")

        def quality(r: dict[str, Any]) -> float:
            """
            How well a candidate read came out.

            The same callout levelled well reads ``Ø18H10+0.070/0`` and levelled
            poorly reads ``Ø118H10V+0.070M0`` — the poor one is *longer*, so
            ranking by length alone keeps the wrong one. Resolved symbols count
            for more than length, and stray letters count against.
            """
            text = r.get("text", "")
            # A tie on text and confidence is broken by how the box sits on the
            # writing: the same callout levelled at the right angle comes back
            # in a tighter, longer box than one levelled a dozen degrees off,
            # and the off-angle box is what ends up crossing its neighbour.
            oriented = r.get("oriented_box")
            aspect = 0.0
            if oriented:
                side_a = float(oriented["width"])
                side_b = float(oriented["height"])
                aspect = max(side_a, side_b) / max(min(side_a, side_b), 1.0)
            return (
                symbol_count(text) * 2.0
                - junk_letters(text) * 2.0
                + len(digits(text)) * 0.5
                + float(r.get("confidence") or 0.0)
                + min(aspect, 8.0) * 0.15
            )

        def text_height(r: dict[str, Any]) -> float:
            ob = r.get("oriented_box")
            if ob:
                return float(min(ob["width"], ob["height"]))
            return float(min(r["bbox"]["width"], r["bbox"]["height"]))

        def speck(b: dict[str, Any], r: dict[str, Any]) -> bool:
            # Wholly inside the callout and smaller across than 0.4 of its line
            # is tall: not a value written beside it, which would be near its
            # size, but a piece of its own ink read upright (a 29 px "20"
            # inside a 120 px "R4.5"; a real digit there measures 0.5+).
            box = b["bbox"]
            return (
                geom_overlap_frac(r, b) >= 0.9
                and max(box["width"], box["height"]) < 0.4 * text_height(r)
            )

        def leader_tick_misread(d: str, bd: str) -> bool:
            # The upright read of a slanted value often picks up the leader
            # or arrowhead beside it as an extra "1" ("41.5" for "R4.5").
            if len(bd) <= len(d) or not _covers_digits(bd, d):
                return False
            extra = list(bd)
            for c in d:
                extra.remove(c)
            return set(extra) == {"1"}

        def trailing_junk(r: dict[str, Any]) -> bool:
            # The same ink levelled at two angles: one read is clean, the other
            # runs on into the leader's ticks ("R4.5" against "R4.551"). Digits
            # make the longer one rank higher, so it would win; it is dropped
            # when the clean read is at least as confident.
            text = r.get("text", "")
            for o in angled:
                ot = o.get("text", "")
                if (
                    o is not r
                    and ot
                    and len(ot) < len(text)
                    and text.startswith(ot)
                    and text[len(ot):].isdigit()
                    and float(o.get("confidence") or 0.0)
                    >= float(r.get("confidence") or 0.0)
                    and geom_overlap_frac(r, o) >= 0.5
                ):
                    return True
            return False

        kept: list[dict[str, Any]] = []
        # Best reads first, so a duplicate keeps the better one.
        order = sorted(
            (r for r in angled if not trailing_junk(r)), key=quality, reverse=True
        )
        for r in order:
            d = digits(r.get("text", ""))
            if len(d) < 2:
                continue
            # Two angled reads whose tight rectangles coincide are the same ink
            # read at two candidate angles, whatever their digits say. Only the
            # better-levelled one is worth keeping, and separate callouts never
            # coincide — that is what the oriented rectangle buys us.
            if any(geom_overlap_frac(r, k) >= 0.5 for k in kept):
                continue
            # An angled read lying across a region the upright pass already
            # produced is a second box over the same ink. Only one may be drawn.
            # It is a straight swap of one read for a better one, so it applies
            # to a single region of comparable size: overlap is measured against
            # the smaller of the two, so a long angled box contains a small
            # upright one completely, and letting that count as a swap once
            # deleted eight good callouts on one sheet. Anything broader is
            # dropped, and replacing several regions at once stays the job of
            # _supersede_fused_base.
            # Sitting on top of a region the upright pass already produced has to
            # be earned. The angled read is kept only if it is the better read;
            # otherwise it is a second box over ink that is already accounted
            # for. Quality decides this rather than size, because a long chamfer
            # box legitimately passes over a small neighbouring callout, while a
            # bloated re-read of one value does not.
            # A third of a callout covered is already a visible double box, and
            # a bloated re-read covers only part of the region it duplicates.
            overlapped = [b for b in base_regions if geom_overlap_frac(r, b) >= 0.3]
            # Upright reads that are plainly this callout's own ink misread:
            # a speck of it, or its value with the leader tick read as a "1".
            # They neither outrank the levelled read nor block it; it replaces
            # them.
            misread = [
                b for b in overlapped
                if float(r.get("confidence") or 0.0) >= 0.95
                and (
                    speck(b, r)
                    or (
                        geom_overlap_frac(r, b) >= 0.75
                        and leader_tick_misread(d, digits(b.get("text", "")))
                    )
                )
            ]
            misread_ids = {id(b) for b in misread}
            overlapped = [b for b in overlapped if id(b) not in misread_ids]
            swap_for: list[dict[str, Any]] = list(misread)
            if overlapped:
                # The upright read wins unless this one is plainly better.
                if quality(r) <= max(quality(b) for b in overlapped):
                    continue
                # Better, and now: does it account for what it covers? The
                # upright pass often splits a leader callout into its value and
                # its deviation stack, and the levelled read is those fragments
                # put back together — its digits contain each of theirs, in
                # order. Then it stands in for them. Covering a value it cannot
                # account for means it ran into a neighbour, and drawing it
                # would stack a second box over that neighbour, so it is
                # dropped instead. Fragments of one or no digits are ignored:
                # an R1 that a chamfer box merely passes over is not something
                # the chamfer has to explain.
                area_r = polygon_area(region_polygon(r))
                accounted: list[dict[str, Any]] = []
                blocked = False
                for b in overlapped:
                    bd = digits(b.get("text", ""))
                    if len(bd) < 2:
                        continue  # nothing to account for
                    if _covers_digits(d, bd):
                        accounted.append(b)
                        continue
                    # Not accounted for. It may still be a garbled fragment of
                    # this same callout, which the levelled read got right — but
                    # only if it is a decisively worse read of a box this size.
                    # Without the size test a long box overrules every small
                    # region it happens to lie across, which once deleted eight
                    # good callouts on one sheet.
                    area_b = polygon_area(region_polygon(b))
                    comparable = max(area_r, area_b) <= min(area_r, area_b) * 2.5
                    if comparable and quality(r) >= quality(b) + 2.0:
                        accounted.append(b)
                    else:
                        blocked = True
                        break
                if blocked:
                    continue
                swap_for.extend(accounted)
            # A base region the swap logic just accounted for as a FRAGMENT of
            # this callout is not a re-read of it. ``same_value`` is a containment
            # test, so a value's own deviation stack ("+0.0700" sits inside
            # "Ø18H10+0.070/0") reads as the same value twice — and treating it
            # that way dropped the levelled read and published the fragment on
            # its own, which is the upright pass's failure, not a fix for it.
            # An exact digit match is still a genuine re-read and stays on the
            # enrich path below, which keeps the base region's own identity.
            fragments = {
                id(b) for b in swap_for if digits(b.get("text", "")) != d
            }
            dup = [
                b for b in base_regions
                if id(b) not in fragments
                and overlaps(r, b) and same_value(d, digits(b.get("text", "")))
            ]
            if dup:
                # The upright read of a slanted callout keeps its digits but
                # drops the symbols only the levelled view resolves (the ° of
                # ``0.5×45°``). Same digits + more symbols → enrich the base
                # region's text in place; its box is kept.
                for b in dup:
                    bt = b.get("text", "")
                    # Same value, better read: hand the upright region the
                    # levelled text AND its box, so the balloon ends up along
                    # the line. Judged on overall quality — comparing symbol
                    # counts alone left ``V V0.5×45°`` in place, because the
                    # stray V's do not change how many symbols it has.
                    # An upright read cut short ("R4." for "R4.5") is the same
                    # value too: its digits are the start of the levelled one's.
                    bd = digits(bt)
                    truncated = (
                        len(bd) < len(d)
                        and d.startswith(bd)
                        and float(r.get("confidence") or 0.0) >= 0.95
                    )
                    if (bd == d or truncated) and quality(r) > quality(b):
                        for key in ("text", "type", "category", "subtype", "label"):
                            b[key] = r.get(key)
                        b["bbox"] = r["bbox"]
                        b["oriented_box"] = r.get("oriented_box")
                        b["rotation"] = r.get("rotation", 0)
                        b["confidence"] = r.get("confidence", b.get("confidence"))
                        b["enriched_from"] = "angled"
                continue
            if any(
                overlaps(r, k) and same_value(d, digits(k.get("text", "")))
                for k in kept
            ):
                continue
            # Only now that this read is definitely being kept does the region
            # it replaces step aside; marking earlier could delete a region and
            # then drop its replacement further down.
            for replaced in swap_for:
                replaced["superseded"] = True
            kept.append(r)
        return kept

    @staticmethod
    def _supersede_fused_base(
        angled: list[dict[str, Any]], base_regions: list[dict[str, Any]]
    ) -> set[int]:
        """
        Retire an upright region that fused several along-the-line callouts.

        When two or more *distinct* slanted reads sit inside one base region,
        that region is the axis-aligned hull of both leaders and its text is the
        garbled concatenation of them (``118H10+0.070-20H10``). The levelled
        view resolved what the upright view could not, so the base region is
        marked ``superseded`` — excluded from the redundancy check below, and
        dropped by ``segment`` — and the per-leader reads stand in its place.

        Returns the ids of the superseded base regions. Conservative: a base
        region holding a single slanted value keeps its authority, so an
        ordinary upright read is never displaced by a rotated re-read.
        """
        import re

        from geom_utils import contains_point, overlap_frac, region_center

        superseded: set[int] = set()
        for base in base_regions:
            inside = [a for a in angled if contains_point(base, region_center(a))]
            if len(inside) < 2:
                continue
            digit_sets = {re.sub(r"\D", "", a.get("text", "")) for a in inside}
            digit_sets.discard("")
            if len(digit_sets) < 2:
                continue  # the same value read twice, not a fusion
            # The two reads must occupy separate ink: overlapping rotated boxes
            # are one callout read twice, not two callouts fused.
            separate = any(
                overlap_frac(inside[i], inside[j]) < 0.3
                for i in range(len(inside))
                for j in range(i + 1, len(inside))
            )
            if not separate:
                continue
            base["superseded"] = True
            superseded.add(id(base))
        return superseded

    def _detect_angled_regions(
        self,
        image: Image.Image,
        base_regions: list[dict[str, Any]],
        det_boxes: list[dict[str, Any]] | None = None,
        *,
        max_rois: int = 3,
        margin_frac: float = 1.0,
        expand_frac: float = 0.2,
        whole_image: bool = True,
        progress_callback: Callable[..., None] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Recover slanted callouts (chamfers ``0.5×45°``, angled fits) that the
        upright/90° detector misses.

        Runs per diagonal *neighbourhood* rather than over the whole selection,
        so the result no longer depends on how much of the drawing was selected —
        the failure that left the two ``H10`` fit callouts unread on a full
        sheet while they read correctly on a zoomed crop. Each neighbourhood is
        levelled by its own measured angle, re-detected, read, and mapped back.
        Results are deduped against ``base_regions`` so a value already read
        upright is not reported twice.
        """
        from collections import Counter

        from region_detect import detect_leader_lines

        with step("Find leader lines", "Measure straight leader strokes for fallback angles"):
            leaders = detect_leader_lines(image)
        with step(
            "Find slanted neighbourhoods",
            "Group diagonal detector boxes into areas levelled one angle each",
        ) as grouped:
            neighbourhoods = list(
                self._slant_neighbourhoods(
                    image,
                    det_boxes or [],
                    margin_frac=margin_frac,
                    expand_frac=expand_frac,
                    max_rois=max_rois,
                )
            )
            grouped.count(neighbourhoods=len(neighbourhoods))
        total_reads = (1 if whole_image else 0) + 2 * len(neighbourhoods)
        completed_reads = 0

        def progress(label: str, *, state: str) -> None:
            if progress_callback is not None:
                progress_callback(
                    completed=completed_reads,
                    total=total_reads,
                    state=state,
                    label=label,
                    candidate_count=len(found),
                )

        # A zoomed selection benefits from a whole-image angle. A full sheet
        # often contains several unrelated slants, making that expensive pass
        # ineffective; its neighbourhood reads still run below.
        found: list[dict[str, Any]] = []
        found_at_zoom: dict[int, float] = {}
        if whole_image:
            progress("whole-page slanted-text read", state="running")
            with step(
                "Whole-area slanted read",
                "Level the whole scanned area by its dominant slant and read it",
            ) as whole:
                whole_found = self._angled_in_roi(image)
                whole.count(values=len(whole_found))
            found.extend(whole_found)
            completed_reads += 1
            progress("whole-page slanted-text read", state="completed")

        # Then each diagonal neighbourhood, always — not only when the pass
        # above came back empty. On a large selection the slant vote is diluted
        # by the rest of the drawing and names one angle, so it recovers one
        # leader's callout and misses its neighbour on the next leader. Working
        # neighbourhood by neighbourhood picks up the rest; anything found
        # twice is reconciled by the dedupe below.
        for neighbourhood_index, (x0, y0, x1, y1) in enumerate(
            neighbourhoods,
            start=1,
        ):
            # One row per neighbourhood in the run report: its time, OCR
            # calls, and how many angles, boxes and crops it cost.
            with step(f"Neighbourhood {neighbourhood_index:02d}") as area:
                found_before = len(found)
                sign = self._neighbourhood_sign(det_boxes or [], (x0, y0, x1, y1))
                roi = image.crop((x0, y0, x1, y1))
                leader_angles = self._leader_angles_for_roi(leaders, (x0, y0, x1, y1))
                # Two zoom levels. Detection resolves a callout's parts at one
                # zoom and its neighbour's at another — on the two fit callouts
                # each is read cleanly at a different one — so gather both and
                # let the quality ranking in ``_dedupe_angled`` choose.
                for zoom in (1.0, 1.5):
                    label = (
                        f"slanted neighbourhood {neighbourhood_index} of "
                        f"{len(neighbourhoods)} at {zoom:g}x"
                    )
                    progress(label, state="running")
                    if zoom == 1.0:
                        view = roi
                    else:
                        view = roi.resize(
                            (int(roi.width * zoom), int(roi.height * zoom)),
                            Image.Resampling.LANCZOS,
                        )
                    with step(
                        f"Zoom {zoom:g}x",
                        "Read the area at this enlargement; counts say what "
                        "became of each levelled cluster",
                    ) as zoomed:
                        zoom_found = self._angled_in_roi(
                            view,
                            sign=sign,
                            max_magnitudes=3,
                            # Only consulted when no leader runs through the
                            # region: this region is known to hold diagonal
                            # text, so a magnitude needs less of the vote to be
                            # worth a try. At sheet scale the correct angle is
                            # rarely the top bucket.
                            weight_floor=0.08,
                            fallback_angles=leader_angles,
                            tally=zoomed,
                        )
                    for region in zoom_found:
                        found_at_zoom[id(region)] = zoom
                        for box in (region["bbox"], region.get("oriented_box")):
                            if not box:
                                continue
                            box["x"] = round(box["x"] / zoom + x0, 1)
                            box["y"] = round(box["y"] / zoom + y0, 1)
                            box["width"] = round(box["width"] / zoom, 1)
                            box["height"] = round(box["height"] / zoom, 1)
                        found.append(region)
                    completed_reads += 1
                    progress(label, state="completed")
                area.count(
                    width_px=x1 - x0,
                    height_px=y1 - y0,
                    values=len(found) - found_before,
                )

        with step(
            "Dedupe slanted reads",
            "Keep the best read of each callout and drop ones already read upright",
        ) as deduped:
            superseded = self._supersede_fused_base(found, base_regions)
            kept = self._dedupe_angled(
                found, [b for b in base_regions if id(b) not in superseded]
            )
            deduped.count(before=len(found), after=len(kept))
            # Which read each surviving value came from, so the report shows
            # what the 1.5x pass adds for what it costs.
            kept_at = Counter(found_at_zoom.get(id(region)) for region in kept)
            deduped.count(
                kept_from_whole_area=kept_at[None],
                kept_from_1x=kept_at[1.0],
                kept_from_1_5x=kept_at[1.5],
            )
        return kept

    @staticmethod
    def _bbox_rot_to_source(
        bx: float, by: float, bw: float, bh: float, inv: Any, iw: int, ih: int
    ) -> dict[str, float] | None:
        """Map a rotated-frame AABB to a clamped upright AABB via ``inv``."""
        corners = [
            (bx, by), (bx + bw, by), (bx, by + bh), (bx + bw, by + bh),
        ]
        xs, ys = [], []
        for px, py in corners:
            sx = inv[0, 0] * px + inv[0, 1] * py + inv[0, 2]
            sy = inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]
            xs.append(sx)
            ys.append(sy)
        x0 = max(0.0, min(xs))
        y0 = max(0.0, min(ys))
        x1 = min(float(iw), max(xs))
        y1 = min(float(ih), max(ys))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        return {
            "x": round(x0, 1),
            "y": round(y0, 1),
            "width": round(x1 - x0, 1),
            "height": round(y1 - y0, 1),
        }

    @staticmethod
    def _ink_extent(image: Image.Image) -> tuple[int, int, int, int] | None:
        """
        Tight bounds of the *text* ink in a levelled crop, or ``None``.

        A cluster's union box is the hull of its detection boxes plus a margin,
        which on a diagonal callout leaves a box noticeably larger than the
        writing — that is what makes a balloon look like it is drawn over empty
        drawing rather than along the text. Long straight strokes are removed
        first so the leader the text sits on does not stretch the bounds back
        out to the whole crop.
        """
        try:
            import cv2
        except ImportError:
            return None
        import numpy as np

        from image_preprocess import _suppress_long_lines, cad_ink_to_gray

        gray = np.asarray(cad_ink_to_gray(image).convert("L"))
        if gray.size == 0:
            return None
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = _suppress_long_lines(mask)
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    @staticmethod
    def _quad_angle(quad: Any) -> float | None:
        """
        Screen angle of a detection quad's reading direction, in degrees.

        The detector returns the four corners of a text line, so its longer edge
        *is* the direction the text runs — no estimation needed. Returns degrees
        in (-90, 90], clockwise positive (y axis down), or ``None`` when the quad
        is missing or degenerate.
        """
        import math

        if not quad or len(quad) < 4:
            return None
        (x0, y0), (x1, y1), _, (x3, y3) = quad[:4]
        top = (x1 - x0, y1 - y0)
        side = (x3 - x0, y3 - y0)
        len_top = math.hypot(*top)
        len_side = math.hypot(*side)
        if max(len_top, len_side) < 2.0:
            return None
        dx, dy = top if len_top >= len_side else side
        angle = math.degrees(math.atan2(dy, dx))
        while angle <= -90.0:
            angle += 180.0
        while angle > 90.0:
            angle -= 180.0
        return angle

    @staticmethod
    def _rotate_expand(
        image: Image.Image,
        angle: float,
        *,
        scale: float = 1.0,
        with_forward: bool = False,
    ) -> tuple[Image.Image, Any] | tuple[Image.Image, Any, Any]:
        """
        Rotate ``image`` CCW by ``angle`` degrees onto an expanded white canvas.

        Returns the rotated PIL image plus the inverse 2×3 affine that maps a
        point in the *rotated* frame back to the original (used to place a
        rotated-frame detection's balloon in received-image coordinates).
        With ``with_forward`` the forward matrix comes too, so source-frame
        detections can be projected into the rotated frame without re-detecting.
        """
        import cv2

        arr = np.asarray(image.convert("RGB"))
        h, w = arr.shape[:2]
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        # The scale rides in the same affine, so the inverse returned below
        # maps an enlarged, levelled detection straight back to source pixels
        # with no extra bookkeeping at the call sites.
        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        cos, sin = abs(M[0, 0]), abs(M[0, 1])
        nw = int(h * sin + w * cos)
        nh = int(h * cos + w * sin)
        M[0, 2] += (nw - w) / 2.0
        M[1, 2] += (nh - h) / 2.0
        rot = cv2.warpAffine(
            arr, M, (nw, nh),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        inv = cv2.invertAffineTransform(M)
        if with_forward:
            return Image.fromarray(rot), inv, M
        return Image.fromarray(rot), inv

    def _stacked_deviation_read(
        self, crop: Image.Image, res: dict[str, Any]
    ) -> str | None:
        """
        Re-read a levelled callout as ``value upper/lower``, or ``None``.

        A fit callout carries its two deviations stacked beside the value, and
        flat reading order interleaves them (``Ø18H10 +0.070/0`` comes back as
        ``1+0.07018H100``). One finer detection pass inside the crop separates
        the parts, and their geometry says which is which. Only the narrow
        stacked pattern with confidently-read parts is accepted, and the result
        is composed and classified like any other read, so ``None`` simply
        leaves the recogniser's own text in place.
        """
        from image_preprocess import cad_ink_to_gray
        from segment_quality import is_segment_worthy
        from stacked_tolerance import (
            stacked_deviation_text,
            stacked_limit_text,
            value_contradicts_line,
            with_leading_points,
        )

        line_read = str(res.get("text") or "")
        gray = np.asarray(crop.convert("L"))

        def assembled(parts: list[dict[str, Any]]) -> str | None:
            deviation = stacked_deviation_text(parts)
            if deviation and value_contradicts_line(deviation.rsplit(" ", 1)[0], line_read):
                deviation = None
            # Or a limit dimension: its maximum written over its minimum.
            return deviation or stacked_limit_text(parts)

        ink = cad_ink_to_gray(crop).convert("RGB")
        passes = [self._paddle_det_boxes(ink)]
        raw = assembled(passes[0])
        if not raw:
            # A small crop blown up past the detector's comfort finds no
            # text at all (".114" over ".104" came back as one "7"), splits
            # a row ("98.95" as "98" "3.95") or drops a glyph; half the scale
            # reads it.
            passes.append(self._paddle_det_boxes(ink, target_long_edge=550))
            raw = assembled(passes[1])
        # Last, limits whose leading points (".114" over ".104") the detector
        # dropped at both scales.
        for parts in passes:
            if raw:
                break
            raw = stacked_limit_text(with_leading_points(parts, gray))
        if not raw:
            return None
        symbols = DetectedSymbols(**(res.get("symbols_detected") or {}))
        composed = compose_engineering_dimension(raw, crop, symbols)
        text = (composed.text or "").strip()
        if not text or not is_segment_worthy(text):
            return None
        res["text"] = text
        res["type"] = composed.kind
        feature = classify_feature(text, symbols=res.get("symbols_detected") or {})
        res["category"], res["subtype"], res["label"] = (
            feature.category, feature.subtype, feature.label,
        )
        return text

    @staticmethod
    def _text_scale(boxes: list[dict[str, Any]]) -> float:
        """
        Median short side of the line-shaped detection boxes (≈ one line height).

        Near-square boxes (diagonal text, symbol frames) are excluded: their
        short side says nothing about the line height. Returns 0.0 when fewer
        than two line-shaped boxes exist, and callers then skip scale checks.
        """
        shorts = sorted(
            min(b["w"], b["h"])
            for b in boxes
            if max(b["w"], b["h"]) >= 1.5 * max(min(b["w"], b["h"]), 1.0)
        )
        if len(shorts) < 2:
            return 0.0
        return float(shorts[len(shorts) // 2])

    def _frame_regions(
        self,
        image: Image.Image,
        *,
        boxes: Sequence[tuple[tuple[float, float, float, float], bool]] | None = None,
        progress_callback: Callable[..., None] | None = None,
    ) -> list[dict[str, Any]]:
        """Every feature control frame on the page, as scan regions.

        With ``boxes`` (``((x, y, w, h), vertical)`` callouts a detector
        already found), frames are looked for only around those.

        Fails soft: the frame pass is additive to a scan that already works
        without it, and an operator mid-inspection needs the values the scan
        found even when symbol recognition cannot run.
        """
        try:
            import gdt_pipeline
            from gdt_config import get_config

            if not get_config().enabled:
                return []

            ocr_calls = 0

            def ocr_fn(crop: Image.Image) -> tuple[str, float]:
                nonlocal ocr_calls
                ocr_calls += 1
                if progress_callback is not None:
                    progress_callback(
                        completed=ocr_calls - 1,
                        total=0,
                        label=f"Reading GD&T frame cell {ocr_calls}",
                        candidate_count=ocr_calls - 1,
                    )
                try:
                    # A frame cell is one short line already cut to its rules,
                    # so the line recogniser alone reads it. The full
                    # multi-pass recognize() read the same fields on the
                    # synthetic GD&T suite (datums 4/5 vs 3/5 on scans) at a
                    # fifth of the cost; on 2H-G772 the pass took 145 s.
                    text, confidence = self._predict_text_recognition(
                        [crop],
                        batch_size=1,
                    )[0]
                    if progress_callback is not None:
                        progress_callback(
                            completed=ocr_calls,
                            total=0,
                            label=f"Read GD&T frame cell {ocr_calls}",
                            candidate_count=ocr_calls,
                        )
                    return (text or "", float(confidence or 0.0))
                except Exception:  # noqa: BLE001 - one unreadable cell
                    return ("", 0.0)

            if boxes is not None:
                return gdt_pipeline.scan_regions_in_boxes(image, boxes, ocr_fn=ocr_fn)
            return gdt_pipeline.scan_regions(
                image,
                ocr_fn=ocr_fn,
                progress_callback=progress_callback,
            )
        except Exception:  # noqa: BLE001
            logger.exception("feature control frame pass failed; scan continues")
            return []

    def _notes_regions(
        self,
        image: Image.Image,
        *,
        debug_dump: bool = False,
        debug_dump_force: bool = False,
        progress_callback: Callable[..., None] | None = None,
    ) -> list[dict[str, Any]]:
        """Every note on the sheet, each read as one region.

        The dedicated recognition pass is not redundant with the page scan's
        own, and reusing the scan's candidates here was tried and reverted:
        those are ATOMIC objects, so every lone dimension number on the sheet
        arrives as its own box, pairs with whatever word is printed near it,
        and a row of them across the drawing reads as a numbered list. One
        sheet produced a single bogus "note" 1730 pixels wide that way. This
        detector needs boxes that are whole lines.

        Two detectors share the boxes. Numbered lists go first, through
        ``_detect_notes_blocks`` and its title-block rules. Everything they
        leave goes to ``note_blocks``, which rebuilds paragraphs from
        geometry alone: an unnumbered note ("UNLESS OTHERWISE SPECIFIED…"),
        a single numbered point ("NOTE: 1. MATERIAL MUST BE FREE FROM
        CRACK."), or a list whose first markers were misread all used to be
        lost, because only a list of two or more climbing markers was ever
        looked for. Vertical text is read upright first.
        """
        from note_blocks import (
            Fragment,
            InkMap,
            TextBlock,
            block_lines_payload,
            build_lines,
            normalized_note_text,
            note_blocks,
            reading_quality,
        )

        def progress(
            completed: int,
            label: str,
            *,
            candidate_count: int = 0,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    completed=completed,
                    total=5,
                    label=label,
                    candidate_count=candidate_count,
                )

        progress(0, "Detecting note text lines")
        try:
            boxes = self._detect_regions_ocr(image)
        except Exception:
            return []
        progress(1, f"Detected {len(boxes)} note text lines", candidate_count=len(boxes))
        # Where the sheet is ruled: table rows and cells must not be read as
        # the lines of a paragraph.
        ink = InkMap(image)
        try:
            boxes = self._repair_note_boxes(image, boxes, ink)
        except Exception:  # noqa: BLE001 - the page pass is still usable
            logger.exception("note box repair failed; notes continue")
        progress(2, "Repaired note lines around drawing rules", candidate_count=len(boxes))

        def to_fragment(b: dict[str, Any]) -> Fragment:
            return Fragment(
                text=strip_note_debris(str(b.get("text") or "")),
                x=float(b["x"]),
                y=float(b["y"]),
                w=float(b["w"]),
                h=float(b["h"]),
                angle=float(b.get("angle") or 0.0),
                source="ocr",
                confidence=float(b.get("conf") or 0.0),
            )

        def finish(
            region: dict[str, Any],
            lines: list[Any],
            bounds: tuple[float, float, float, float],
            line_h: float,
            reach_up: float,
            upright: bool,
        ) -> dict[str, Any]:
            """Pick the best reading, then fill in text, box and provenance."""
            candidates: list[tuple[str, list[Any]]] = [("page", lines)]
            if upright:
                candidates += self._reread_note_block(
                    image, bounds, line_h, reach_up=reach_up, ink=ink
                )
            scored = [(reading_quality(ls), label, ls) for label, ls in candidates if ls]
            quality, label, chosen = max(scored, key=lambda item: item[0])
            block = TextBlock(lines=list(chosen))
            if label != "page":
                region["text"] = normalized_note_text(block)
                x0, y0, x1, y1 = block.levelled_bounds()
                bx = region["bbox"]
                nx0, ny0 = min(bx["x"], x0), min(bx["y"], y0)
                nx1 = max(bx["x"] + bx["width"], x1)
                ny1 = max(bx["y"] + bx["height"], y1)
                region["bbox"] = {
                    "x": round(nx0, 1),
                    "y": round(ny0, 1),
                    "width": round(nx1 - nx0, 1),
                    "height": round(ny1 - ny0, 1),
                }
            region["raw_text"] = "\n".join(line.text for line in lines)
            region["lines"] = block_lines_payload(block)
            region["provenance"] = [
                {"engine": "paddleocr", "pass": lab, "quality": round(q, 1),
                 "text": "\n".join(line.text for line in ls), "chosen": lab == label}
                for q, lab, ls in scored
            ]
            return region

        found: list[dict[str, Any]] = []
        consumed: set[int] = set()
        numbered_blocks = list(self._detect_notes_blocks(boxes))
        for block_index, (region, indices) in enumerate(numbered_blocks, start=1):
            progress(
                2,
                f"Reading numbered note block {block_index} of {len(numbered_blocks)}",
                candidate_count=len(found),
            )
            bounds = region.pop("_bounds", None)
            line_h = region.pop("_line_h", 0.0)
            consumed.update(indices)
            members = [to_fragment(boxes[i]) for i in indices]
            lines = sorted(
                build_lines(f for f in members if f.text), key=lambda l: (l.ly, l.lx)
            )
            region["note_reason"] = "numbered list"
            if bounds is not None and lines:
                height = bounds[3] - bounds[1]
                region = finish(region, lines, bounds, line_h, 0.7 * height, True)
            found.append(region)
        progress(3, "Read numbered note blocks", candidate_count=len(found))

        def inside_found(b: dict[str, Any]) -> bool:
            box = {"x": b["x"], "y": b["y"], "width": b["w"], "height": b["h"]}
            return any(_centre_inside(box, region["bbox"]) for region in found)

        rest_index = [
            i for i, b in enumerate(boxes) if i not in consumed and not inside_found(b)
        ]
        rest = [boxes[i] for i in rest_index]
        try:
            turned, replaced = self._rotated_text_boxes(image, rest)
        except Exception:  # noqa: BLE001 - upright notes must survive it
            logger.exception("vertical text pass failed; notes continue")
            turned, replaced = [], set()
        progress(4, "Read vertical note text", candidate_count=len(found))
        pool = [b for i, b in enumerate(rest) if i not in replaced] + turned
        fragments = [
            to_fragment(b)
            for b in pool
            if float(b.get("conf") or 0.0) >= NOTE_MIN_FRAGMENT_CONFIDENCE
        ]
        paragraph_blocks = list(note_blocks((f for f in fragments if f.text), ink))
        for block_index, block in enumerate(paragraph_blocks, start=1):
            if block.category != "note":
                continue
            progress(
                4,
                f"Reading note paragraph {block_index} of {len(paragraph_blocks)}",
                candidate_count=len(found),
            )
            box = block.page_box()
            upright = abs(block.angle) < 1.0
            region = {
                "bbox": {k: round(v, 1) for k, v in box.items()},
                "text": normalized_note_text(block),
                "confidence": round(block.confidence, 4),
                "type": "General Note",
                "category": "General Note",
                "subtype": None,
                "label": "General Notes",
                "orientation": "horizontal" if upright else "vertical",
                "rotation": 0 if upright else ((block.angle + 180.0) % 360.0) - 180.0,
                "needs_review": False,
                "agreement": 0.0,
                "engine": "paddleocr",
                "symbols_detected": None,
                "note_reason": block.reason,
                "heading": block.heading.text if block.heading else None,
            }
            x0, y0, x1, y1 = block.levelled_bounds()
            line_h = sorted(line.lh for line in block.lines)[len(block.lines) // 2]
            region = finish(
                region,
                block.lines,
                (x0, y0, x1, y1),
                line_h,
                0.6 * line_h,
                upright,
            )
            region["_line_h"] = line_h
            found.append(region)
        reconciled = self._reconcile_notes(found, ink)
        progress(5, f"Prepared {len(reconciled)} note regions", candidate_count=len(reconciled))
        return reconciled

    @staticmethod
    def _reconcile_notes(found: list[dict[str, Any]], ink: Any | None) -> list[dict[str, Any]]:
        """
        Join note regions that are one note, and drop one read twice.

        The two detectors and the re-reads work block by block, so one note
        can arrive in pieces: a numbered list whose last point's tail the
        list detector stopped short of and the paragraph pass then took as a
        paragraph of its own (LP58), or a centred paragraph whose re-read
        took in a line that also stood as its own block (56103). A region
        sitting directly under another, overlapping it horizontally and with
        no rule between them, continues it; a region whose box lies mostly
        inside another's, with its text already there, is a second reading.
        """

        def bounds(region: dict[str, Any]) -> tuple[float, float, float, float]:
            b = region["bbox"]
            return b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]

        def line_height(region: dict[str, Any]) -> float:
            lines = region.get("lines") or []
            heights = sorted(float(line["bbox"]["height"]) for line in lines if not line.get("heading"))
            if heights:
                return heights[len(heights) // 2]
            return float(region.get("_line_h") or 0.0) or 20.0

        def upright(region: dict[str, Any]) -> bool:
            return region.get("orientation", "horizontal") == "horizontal"

        def words(text: str) -> set[str]:
            return {w for w in re.findall(r"[0-9A-Za-z]+", text.upper()) if len(w) >= 2}

        def repeats(lower: dict[str, Any], upper: dict[str, Any]) -> bool:
            """Most of the lower region's words are already in the upper one."""
            mine = words(lower["text"])
            return bool(mine) and len(mine & words(upper["text"])) >= 0.7 * len(mine)

        regions = sorted(found, key=lambda r: (r["bbox"]["y"], r["bbox"]["x"]))
        merged = True
        while merged:
            merged = False
            for i, upper in enumerate(regions):
                ux0, uy0, ux1, uy1 = bounds(upper)
                for j, lower in enumerate(regions):
                    if i == j:
                        continue
                    lx0, ly0, lx1, ly1 = bounds(lower)
                    # A second reading of the same lines, at any angle.
                    inter = max(0.0, min(ux1, lx1) - max(ux0, lx0)) * max(0.0, min(uy1, ly1) - max(uy0, ly0))
                    area = max((lx1 - lx0) * (ly1 - ly0), 1.0)
                    upper_area = max((ux1 - ux0) * (uy1 - uy0), 1.0)
                    if inter >= 0.6 * area and area <= upper_area and repeats(lower, upper):
                        regions.pop(j)
                        merged = True
                        break
                    if not (upright(upper) and upright(lower)):
                        continue
                    # A continuation: directly under, sharing its column.
                    if lower.get("heading"):
                        continue
                    h = max(line_height(upper), line_height(lower))
                    gap = ly0 - uy1
                    if not -0.5 * h <= gap <= 1.2 * h:
                        continue
                    if min(ux1, lx1) - max(ux0, lx0) <= 0:
                        continue
                    if not (ux0 - h <= lx0 <= ux0 + 5 * h):
                        continue
                    if ink is not None and ink.table_rule(
                        max(ux0, lx0), min(ux1, lx1), uy1 - 0.2 * h, ly0 + 0.2 * h, reach=0.6 * h
                    ):
                        continue
                    upper["text"] = upper["text"].rstrip("\n") + "\n" + lower["text"]
                    upper["raw_text"] = (
                        str(upper.get("raw_text") or "") + "\n" + str(lower.get("raw_text") or lower["text"])
                    ).strip("\n")
                    upper["lines"] = list(upper.get("lines") or []) + list(lower.get("lines") or [])
                    upper["provenance"] = list(upper.get("provenance") or []) + list(lower.get("provenance") or [])
                    nx0, ny0 = min(ux0, lx0), min(uy0, ly0)
                    nx1, ny1 = max(ux1, lx1), max(uy1, ly1)
                    upper["bbox"] = {
                        "x": round(nx0, 1),
                        "y": round(ny0, 1),
                        "width": round(nx1 - nx0, 1),
                        "height": round(ny1 - ny0, 1),
                    }
                    regions.pop(j)
                    merged = True
                    break
                if merged:
                    break
        for region in regions:
            region.pop("_line_h", None)
        return regions

    def segment(
        self,
        image: Image.Image,
        *,
        debug_dump: bool = False,
        debug_dump_force: bool = False,
        cluster_margin: float = 0.72,
        progress_callback: Callable[..., None] | None = None,
        detection_only: bool = False,
        existing_value_boxes: Sequence[Mapping[str, float]] = (),
    ) -> dict[str, Any]:
        """
        Auto-segment a multi-value selection into individual dimensions.

        Detects all text regions, clusters fragments that belong to the same
        dimension, then runs the full single-value `recognize` pipeline on each
        cluster's crop. ``detection_only`` is reserved for whole-page
        orchestration: it returns those same final clusters without OCR so
        overlapping tile duplicates can be removed before recognition.

        Boxes are returned in received-image pixel coordinates (same space
        `recognize`'s `text_bbox` uses) so the client can reuse its existing
        value-box mapping.
        """
        from region_cluster import (
            cluster_boxes,
            drop_bridge_boxes,
            merge_fragment_clusters,
            merge_overlapping_clusters,
            order_clusters,
            split_mixed_clusters,
            union_bbox,
        )
        from segment_quality import (
            count_dimension_values,
            dedupe_regions,
            has_dimension_value,
            is_segment_worthy,
        )
        from stroke_filter import is_stray_line
        from page_scan import overlaps_existing_value
        from page_value_filters import (
            PageValueCandidate,
            PageValueFilterDecision,
            is_complete_engineering_value,
            evaluate_scan_value,
            normalize_page_value_text,
        )

        def report(
            *,
            stage: str,
            message: str,
            percent: int,
            completed: int = 0,
            total: int = 0,
            pass_current: int = 0,
            pass_total: int = 0,
            tile_current: int = 0,
            tile_total: int = 0,
            object_current: int = 0,
            object_total: int = 0,
            operation_label: str = "",
            candidate_count: int = 0,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    stage=stage,
                    message=message,
                    percent=percent,
                    completed=completed,
                    total=total,
                    pass_current=pass_current,
                    pass_total=pass_total,
                    tile_current=tile_current,
                    tile_total=tile_total,
                    object_current=object_current,
                    object_total=object_total,
                    operation_label=operation_label,
                    candidate_count=candidate_count,
                )

        report(
            stage="preparing",
            message="Preparing source-resolution scan and deskew",
            percent=4,
        )
        report(
            stage="detecting",
            message="Starting bounded detector-only localization",
            percent=7,
        )
        detection_state = {"completed": 0, "total": 0}

        def report_detection_pass(
            *,
            phase: str,
            completed: int,
            total: int,
            state: str,
            label: str,
            proposals: int,
            deskew_angle: float,
            pass_current: int,
            pass_total: int,
            tile_current: int,
            tile_total: int,
        ) -> None:
            detection_state["completed"] = completed
            detection_state["total"] = total
            deskew = (
                f"; deskew {deskew_angle:+.2f} deg"
                if deskew_angle != 0.0
                else ""
            )
            tile_text = (
                f"; tile {tile_current} of {tile_total}"
                if tile_total > 1
                else ""
            )
            action = "Running" if state == "running" else "Completed"
            phase_progress = {
                "proposing": (7, 3, "proposal"),
                "detecting": (10, 12, "detection"),
                "refining": (22, 8, "refinement"),
            }
            percent_start, percent_span, pass_name = phase_progress.get(
                phase,
                (7, 23, "detection"),
            )
            report(
                stage=phase,
                message=(
                    f"{action} {pass_name} pass {pass_current} of {pass_total}"
                    f"{tile_text}: {label} ({proposals} proposals{deskew})"
                ),
                percent=(
                    percent_start
                    + int(percent_span * completed / max(total, 1))
                ),
                completed=completed,
                total=total,
                pass_current=pass_current,
                pass_total=pass_total,
                tile_current=tile_current,
                tile_total=tile_total,
                operation_label=label,
                candidate_count=proposals,
            )

        boxes = self.detect_regions(
            image,
            progress_callback=report_detection_pass,
        )
        # The NOTES paragraph is lifted out BEFORE clustering: its lines are not
        # dimensions (they would all be dropped downstream), and leaving them in
        # lets a note line bridge into a neighbouring callout's cluster. The
        # region is added back untouched just before returning. Boxes are
        # excluded by geometry because the notes pass runs its own recognition
        # and its box list does not index into this one.
        # Every note in the selection, not only the largest: a selection
        # routinely holds a notes list and an unnumbered note beside it.
        notes_found = self._notes_regions(
            image, debug_dump=debug_dump, debug_dump_force=debug_dump_force
        )
        for notes_region in notes_found:
            nb = notes_region["bbox"]
            nx0, ny0 = nb["x"], nb["y"]
            nx1, ny1 = nx0 + nb["width"], ny0 + nb["height"]
            boxes = [
                b
                for b in boxes
                if not (
                    b["x"] + b["w"] > nx0
                    and b["x"] < nx1
                    and b["y"] + b["h"] > ny0
                    and b["y"] < ny1
                )
            ]
        report(
            stage="detecting",
            message=f"Detected {len(boxes)} region proposals",
            percent=30,
            completed=detection_state["completed"],
            total=detection_state["total"],
            candidate_count=len(boxes),
        )

        grouping_units = 5
        # Drop cross-column bridge boxes before clustering so separate
        # dimensions (e.g. Ø174,07 and Ø175,32) don't fuse into one cluster.
        report(
            stage="grouping",
            message=f"Filtering bridge boxes from {len(boxes)} proposals",
            percent=30,
            completed=0,
            total=grouping_units,
            operation_label="Bridge filtering",
            candidate_count=len(boxes),
        )
        boxes = drop_bridge_boxes(boxes)
        report(
            stage="grouping",
            message=f"Kept {len(boxes)} proposals after bridge filtering",
            percent=32,
            completed=1,
            total=grouping_units,
            operation_label="Bridge filtering",
            candidate_count=len(boxes),
        )
        iw, ih = image.size
        report(
            stage="grouping",
            message=f"Spatially grouping {len(boxes)} nearby proposals",
            percent=32,
            completed=1,
            total=grouping_units,
            operation_label="Spatial grouping",
            candidate_count=len(boxes),
        )
        clustered = cluster_boxes(
            boxes,
            margin_ratio=cluster_margin,
            img_w=iw,
            img_h=ih,
        )
        report(
            stage="grouping",
            message=f"Built {len(clustered)} initial candidate objects",
            percent=34,
            completed=2,
            total=grouping_units,
            operation_label="Spatial grouping",
            candidate_count=len(clustered),
        )
        report(
            stage="grouping",
            message=f"Merging small fragments into {len(clustered)} candidates",
            percent=34,
            completed=2,
            total=grouping_units,
            operation_label="Fragment merging",
            candidate_count=len(clustered),
        )
        clustered = merge_fragment_clusters(clustered)
        report(
            stage="grouping",
            message=f"Kept {len(clustered)} candidates after fragment merging",
            percent=37,
            completed=3,
            total=grouping_units,
            operation_label="Fragment merging",
            candidate_count=len(clustered),
        )
        report(
            stage="grouping",
            message=f"Separating mixed orientations in {len(clustered)} candidates",
            percent=37,
            completed=3,
            total=grouping_units,
            operation_label="Orientation splitting",
            candidate_count=len(clustered),
        )
        clusters = order_clusters(split_mixed_clusters(clustered))

        report(
            stage="grouping",
            message=f"Prepared {len(clusters)} candidates for bounded refinement",
            percent=39,
            completed=4,
            total=grouping_units,
            operation_label="Orientation splitting",
            candidate_count=len(clusters),
        )

        def report_cluster_refinement(
            *,
            completed: int,
            total: int,
            state: str,
            label: str,
            candidate_count: int,
        ) -> None:
            action = "Refining" if state == "running" else "Completed"
            if state == "skipped":
                action = "Skipped"
            pass_current = (
                completed + 1
                if state == "running"
                else completed
            )
            report(
                stage="grouping",
                message=f"{action} detector-only {label}",
                percent=(
                    39 + int(2 * completed / max(total, 1))
                    if total > 0
                    else 39
                ),
                completed=4,
                total=grouping_units,
                pass_current=(min(pass_current, total) if total > 0 else 0),
                pass_total=total,
                operation_label="Detector-only cluster refinement",
                candidate_count=candidate_count,
            )

        clusters = self._expand_clusters(
            image,
            clusters,
            cluster_margin=cluster_margin,
            progress_callback=report_cluster_refinement,
        )
        # Re-join any fragments of one dimension that landed in overlapping
        # boxes (e.g. a value split from its REF. tag onto a perpendicular axis).
        report(
            stage="grouping",
            message=f"Merging overlaps among {len(clusters)} candidate objects",
            percent=41,
            completed=4,
            total=grouping_units,
            operation_label="Overlap merging",
            candidate_count=len(clusters),
        )
        clusters = order_clusters(merge_overlapping_clusters(clusters))
        clusters_before_existing = len(clusters)
        if existing_value_boxes:
            clusters = [
                cluster
                for cluster in clusters
                if not overlaps_existing_value(
                    union_bbox(cluster),
                    existing_value_boxes,
                )
            ]
        skipped_existing_count = clusters_before_existing - len(clusters)
        report(
            stage="grouping",
            message=(
                f"Prepared {len(clusters)} candidate objects; "
                f"skipped {skipped_existing_count} existing balloons"
            ),
            percent=42,
            completed=grouping_units,
            total=grouping_units,
            operation_label="Grouping complete",
            candidate_count=len(clusters),
        )

        if should_dump(request_override=debug_dump):
            from debug_dump import dump_segment

            dump_segment(
                image,
                boxes,
                [union_bbox(c) for c in clusters],
                enabled=True,
                force=dump_force() or debug_dump_force,
            )

        if detection_only:
            detected_regions: list[dict[str, Any]] = []
            for cluster in clusters:
                ub = union_bbox(cluster)
                detected_regions.append(
                    {
                        "bbox": {
                            "x": round(ub["x"], 1),
                            "y": round(ub["y"], 1),
                            "width": round(ub["width"], 1),
                            "height": round(ub["height"], 1),
                        },
                        "detection_confidence": max(
                            (
                                float(box.get("conf", 0.0))
                                for box in cluster
                            ),
                            default=0.0,
                        ),
                    }
                )
            return {
                "count": len(detected_regions),
                "skipped_existing_count": skipped_existing_count,
                "regions": detected_regions,
            }

        margin = 6  # a few px of context around each cluster crop
        regions: list[dict[str, Any]] = []
        cluster_total = len(clusters)
        for cluster_index, cluster in enumerate(clusters, start=1):
            report(
                stage="recognizing",
                message=f"Recognizing object {cluster_index} of {cluster_total}",
                percent=42 + int(48 * (cluster_index - 1) / max(cluster_total, 1)),
                completed=cluster_index - 1,
                total=cluster_total,
                object_current=cluster_index,
                object_total=cluster_total,
                operation_label=f"Object {cluster_index}",
                candidate_count=cluster_total,
            )
            ub = union_bbox(cluster)
            cx0 = max(0, int(ub["x"] - margin))
            cy0 = max(0, int(ub["y"] - margin))
            cx1 = min(iw, int(ub["x"] + ub["width"] + margin))
            cy1 = min(ih, int(ub["y"] + ub["height"] + margin))
            if cx1 - cx0 < 1 or cy1 - cy0 < 1:
                continue

            sub = image.crop((cx0, cy0, cx1, cy1))
            res = self.recognize(
                sub,
                debug_dump=debug_dump,
                debug_dump_force=debug_dump_force,
                compute_text_bbox=False,  # balloon snaps to cluster union, not text_bbox
            )
            text = (res.get("text") or "").strip()
            if not text:
                continue

            # Content-aware split: close-proximity callouts that fused into one
            # cluster. Trigger when the fused read still shows 2+ complete values
            # OR the cluster's boxes span 2+ horizontal rows (the fused single
            # read often collapses to one value, hiding the multiplicity). The
            # split only replaces this region when it actually yields 2+ worthy
            # values, so a false trigger falls back to the single region.
            #
            # A third trigger, and the reason this runs BEFORE the gates below:
            # a cluster of several boxes whose read is not one complete value
            # is a fusion by definition -- "R10.0" glued to the "8.0 TO INT"
            # beside it, "Ø0.210 [Ø5.33]" over its "CHAMFER BOTH SIDES" note,
            # "R1.4" above an "SC-2" tag and two note lines. Gated as a whole
            # those reads failed the grammar or the prose test and the callout
            # inside them was lost; split, every part is judged on its own,
            # and ONE surviving value is enough, since the alternative is
            # publishing nothing for a callout the detector plainly found.
            multivalue = count_dimension_values(text) >= 2
            multirow = (
                self._cluster_row_count(cluster) >= 2
                and ub["width"] >= ub["height"]
            )
            fused_invalid = len(cluster) >= 2 and not is_complete_engineering_value(
                normalize_page_value_text(text)
            )
            if multivalue or multirow or fused_invalid:
                split_regions = self._split_stacked_cluster(
                    image, (cx0, cy0, cx1, cy1),
                    debug_dump=debug_dump, debug_dump_force=debug_dump_force,
                    min_values=1 if fused_invalid else 2,
                )
                if split_regions:
                    regions.extend(split_regions)
                    continue

            # A balloon is for something a person measures. These three gates
            # drop what merely looks numeric: zone letters and balloon numbers
            # ("4", "33"), revision dates ("DATE3/17/2011..."), and leader or
            # extension lines that OCR'd as a phantom digit.
            if not is_segment_worthy(text):
                continue
            if not has_dimension_value(text):
                continue
            if is_stray_line(sub, text):
                continue

            # Snap balloon to the full detected cluster, not a tight OCR sliver.
            bbox = {
                "x": round(ub["x"], 1),
                "y": round(ub["y"], 1),
                "width": round(ub["width"], 1),
                "height": round(ub["height"], 1),
            }

            regions.append(
                {
                    "bbox": bbox,
                    "text": text,
                    "raw_text": str(res.get("raw_ocr") or ""),
                    "confidence": res.get("confidence", 0.0),
                    "type": res.get("type"),
                    # Rule-engine output, so the balloon can show the feature
                    # category and its suggested label rather than the
                    # frontend's text-only guess.
                    "category": res.get("category"),
                    "subtype": res.get("subtype"),
                    "label": res.get("label"),
                    "orientation": res.get("orientation", "horizontal"),
                    "rotation": res.get("rotation", 0),
                    "needs_review": res.get("needs_review", False),
                    "agreement": res.get("agreement", 0.0),
                    "engine": res.get("engine", "paddleocr"),
                    "symbols_detected": res.get("symbols_detected"),
                }
            )

            report(
                stage="recognizing",
                message=f"Recognized object {cluster_index} of {cluster_total}",
                percent=42 + int(48 * cluster_index / max(cluster_total, 1)),
                completed=cluster_index,
                total=cluster_total,
                object_current=cluster_index,
                object_total=cluster_total,
                operation_label=f"Object {cluster_index}",
                candidate_count=cluster_total,
            )

        report(
            stage="finalizing",
            message="Checking and merging scan results",
            percent=94,
            completed=cluster_total,
            total=cluster_total,
            candidate_count=cluster_total,
        )
        regions = self._complete_angle_regions(image, regions)
        regions = dedupe_regions(regions)

        # Recover slanted callouts (chamfers, angled fits) the upright/90°
        # detector misses — the branch's detection only ever levels by a
        # quarter-turn, so text drawn along a leader line goes unread. Gated on
        # slant presence, so non-diagonal sheets pay only a single Hough call.
        # Added AFTER the base set is deduped and treated as authoritative:
        # angled reads only ADD values not already present, never displace a
        # clean upright region.
        regions.extend(self._detect_angled_regions(image, regions, det_boxes=boxes))
        # A base region the angled pass resolved into its separate callouts is
        # dropped here (it was flagged while those reads were being placed).
        regions = [r for r in regions if not r.pop("superseded", False)]
        recognized_count = len(regions)
        filtered_regions: list[dict[str, Any]] = []
        candidate_outcomes: list[dict[str, Any]] = []
        filter_rule_counts: dict[str, int] = {}
        for candidate_index, region in enumerate(regions, start=1):
            text = normalize_page_value_text(str(region.get("text") or ""))
            candidate_id = f"S{candidate_index:04d}"
            decision = evaluate_scan_value(
                PageValueCandidate(text=text, bbox=region["bbox"]),
                scope_kind="section",
                table_masks=(),
                page_size=image.size,
            )
            # The syntax gate judges the string, not the read. A recogniser
            # that is unsure produces strings that happen to parse: "8/5.5"
            # at 0.54 out of a 5/8" fraction in a title, "X577" at 0.59 out
            # of a part-list cell. Measured over three benchmark sheets every
            # genuine callout read at 0.87 or better, so a read this uncertain
            # is not a value a balloon should be put on.
            if (
                decision.accepted
                and float(region.get("confidence") or 0.0) < SECTION_MIN_CONFIDENCE
            ):
                decision = PageValueFilterDecision(
                    accepted=False,
                    rule_name="section_low_confidence",
                    reason=(
                        "Recogniser confidence below "
                        f"{SECTION_MIN_CONFIDENCE:.2f} for a section value"
                    ),
                )
            filter_rule_counts[decision.rule_name] = (
                filter_rule_counts.get(decision.rule_name, 0) + 1
            )
            state = "eligible" if decision.accepted else "excluded"
            candidate_outcomes.append(
                {
                    "candidate_id": candidate_id,
                    "bbox": dict(region["bbox"]),
                    "state": state,
                    "text": text,
                    "raw_text": str(
                        region.get("raw_ocr") or region.get("text") or ""
                    ),
                    "preliminary_text": str(region.get("text") or ""),
                    "confidence": float(region.get("confidence") or 0.0),
                    "recognized": True,
                    "reason": decision.reason,
                    "rule": decision.rule_name,
                    "type": region.get("type"),
                    "category": region.get("category"),
                    "subtype": region.get("subtype"),
                    "label": region.get("label"),
                    "orientation": region.get("orientation", "horizontal"),
                    "rotation": float(region.get("rotation") or 0.0),
                    "oriented_box": region.get("oriented_box"),
                    "recovery_attempted": bool(
                        region.get("recovery_attempted")
                    ),
                    "authoritative_reread": bool(
                        region.get("authoritative_reread")
                    ),
                }
            )
            if decision.accepted:
                filtered_regions.append(
                    {
                        **region,
                        "candidate_id": candidate_id,
                        "text": text,
                        "recognized": True,
                        "page_filter_rule": decision.rule_name,
                        "page_filter_reason": decision.reason,
                    }
                )
        regions = filtered_regions
        report(
            stage="finalizing",
            message=f"Prepared {len(regions)} balloon candidates",
            percent=99,
            completed=len(regions),
            total=len(regions),
            candidate_count=len(regions),
        )
        # Appended last so the dimension-oriented filters, which reason about
        # values, never discard or reshape the notes block. Re-read from an
        # enlarged crop when that resolves the paragraph more cleanly.
        regions.extend(notes_found)

        excluded_count = recognized_count - len(regions)
        return {
            "count": len(regions),
            "detected_count": cluster_total,
            "recognized_count": recognized_count,
            "eligible_count": len(regions),
            "excluded_count": excluded_count,
            "review_count": 0,
            "unread_count": max(0, cluster_total - recognized_count),
            "skipped_existing_count": skipped_existing_count,
            "filter_rule_counts": dict(sorted(filter_rule_counts.items())),
            "regions": regions,
            "review_candidates": [],
            "candidate_outcomes": candidate_outcomes,
        }

    def segment_page(
        self,
        image: Image.Image,
        *,
        layout: Any | None = None,
        debug_dump: bool = False,
        debug_dump_force: bool = False,
        cluster_margin: float = 0.72,
        progress_callback: Callable[..., None] | None = None,
        existing_value_boxes: Sequence[Mapping[str, float]] = (),
        read_frames: bool = True,
        read_slanted: bool = True,
        scope_bbox: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Scan a page or page-coordinate section through one shared route.

        A section keeps the full page image and layout. Only adaptive panels
        intersecting ``scope_bbox`` are processed, then only objects whose
        centres lie in that exact scope are published. Consequently detector
        scale, table masks, panel boundaries, coordinates, OCR and value rules
        match page mode instead of treating a crop as a new drawing.
        """

        from collections import Counter

        from detection_passes import (
            DETECTION_TILE_MAX_INPUT_EDGE,
            DetectionTile,
            build_primary_detection_image,
            detection_primary_target_edge,
            detection_tile_target_edge,
            map_quarter_turn_box_to_source,
            rotate_for_detection,
        )
        from page_layout import (
            PageLayout,
            analyze_page_layout,
            mask_table_regions,
        )
        from page_scan import (
            PAGE_SCAN_DETECTOR_MIN_LONG_EDGE,
            PAGE_SCAN_MAX_DETECTOR_CALLS,
            PAGE_SCAN_MAX_SLANT_NEIGHBOURHOODS,
            PAGE_SCAN_MAX_TILES,
            PAGE_SCAN_RECOGNITION_BATCH_SIZE,
            PAGE_SCAN_ROTATIONS_CW,
            PAGE_SCAN_SLANT_CONTEXT_MARGIN,
            PAGE_SCAN_SLANT_MERGE_MARGIN,
            PAGE_SCAN_SLANT_WHOLE_IMAGE_MAX_EDGE,
            assign_candidate_ids,
            bbox_center_in_scope,
            bbox_intersects_scope,
            blank_outside_section,
            deduplicate_page_candidates,
            map_tile_candidate,
            overlaps_existing_value,
            uncovered_gap_candidates,
        )
        from page_candidate_recovery import (
            CONTEXT_MAX_CANDIDATES,
            RECOVERY_MAX_CANDIDATES,
            assess_authoritative_result,
            authoritative_result_needs_retry,
            build_authoritative_crops,
            build_context_crop,
            build_recovery_crops,
            reconstruct_line_context,
            resolve_authoritative_hypotheses,
            resolve_recovery_consensus,
            result_needs_recovery,
            result_needs_second_recovery,
            select_recovery_record_indexes,
        )
        from page_value_filters import (
            PageValueCandidate,
            is_complete_engineering_value,
            evaluate_page_value,
            needs_expanded_filter_context,
            normalize_page_value_text,
        )
        from segment_quality import (
            count_dimension_values,
            dedupe_regions,
            strip_foreign_glyphs,
        )

        def report(
            *,
            stage: str,
            message: str,
            percent: int,
            completed: int = 0,
            total: int = 0,
            pass_current: int = 0,
            pass_total: int = 0,
            tile_current: int = 0,
            tile_total: int = 0,
            object_current: int = 0,
            object_total: int = 0,
            batch_current: int = 0,
            batch_total: int = 0,
            operation_label: str = "",
            candidate_count: int = 0,
            overlay: dict[str, object] | None = None,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    stage=stage,
                    message=message,
                    percent=percent,
                    completed=completed,
                    total=total,
                    pass_current=pass_current,
                    pass_total=pass_total,
                    tile_current=tile_current,
                    tile_total=tile_total,
                    object_current=object_current,
                    object_total=object_total,
                    batch_current=batch_current,
                    batch_total=batch_total,
                    operation_label=operation_label,
                    candidate_count=candidate_count,
                    overlay=overlay,
                )

        if not getattr(self, "_text_detector_available", False):
            raise RuntimeError(
                "Whole-page auto-ballooning requires the standalone "
                "PaddleOCR text detector; section scanning remains available"
            )
        if not getattr(self, "_page_batch_recognition_available", False):
            raise RuntimeError(
                "Whole-page auto-ballooning requires standalone PaddleOCR "
                "orientation and recognition models; the slow per-object "
                "fallback is intentionally disabled"
            )

        # ``cluster_margin`` remains in the public signature for compatibility
        # with existing callers. Page mode deliberately performs no grouping.
        _ = (cluster_margin, debug_dump, debug_dump_force)
        page_size = image.size
        if layout is None:
            layout = analyze_page_layout(image)
        if not isinstance(layout, PageLayout):
            raise TypeError("segment_page layout must be a PageLayout")
        if (layout.width, layout.height) != page_size:
            raise ValueError("Page layout dimensions do not match the scan image")

        scan_scope: dict[str, float] | None = None
        if scope_bbox is not None:
            try:
                raw_x = float(scope_bbox["x"])
                raw_y = float(scope_bbox["y"])
                raw_width = float(scope_bbox["width"])
                raw_height = float(scope_bbox["height"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Section scope needs numeric page coordinates"
                ) from exc
            if not all(
                np.isfinite(value)
                for value in (raw_x, raw_y, raw_width, raw_height)
            ):
                raise ValueError("Section scope coordinates must be finite")
            scope_x0 = max(0.0, raw_x)
            scope_y0 = max(0.0, raw_y)
            scope_x1 = min(float(page_size[0]), raw_x + raw_width)
            scope_y1 = min(float(page_size[1]), raw_y + raw_height)
            if (
                raw_width <= 0
                or raw_height <= 0
                or scope_x1 <= scope_x0
                or scope_y1 <= scope_y0
            ):
                raise ValueError("Section scope does not intersect the page")
            scan_scope = {
                "x": scope_x0,
                "y": scope_y0,
                "width": scope_x1 - scope_x0,
                "height": scope_y1 - scope_y0,
            }
        scan_scope_kind = "section" if scan_scope is not None else "page"
        scan_label = "section" if scan_scope is not None else "page"
        # The slanted, notes and GD&T passes have no panels to limit them;
        # they read this instead, so a section costs a section, not a page.
        context_image = (
            image if scan_scope is None else blank_outside_section(image, scan_scope)
        )

        processing_panels = [
            (panel_index, panel)
            for panel_index, panel in enumerate(layout.panels, start=1)
            if scan_scope is None
            or bbox_intersects_scope(panel.bbox.to_dict(), scan_scope)
        ]
        if not processing_panels:
            raise ValueError("No processing panel intersects the section scope")

        masked_page = mask_table_regions(image, layout.table_masks)
        tiles = [
            (
                panel_index,
                panel,
                DetectionTile(
                    x=panel.bbox.x,
                    y=panel.bbox.y,
                    width=panel.bbox.width,
                    height=panel.bbox.height,
                ),
            )
            for panel_index, panel in processing_panels
        ]
        tile_total = len(tiles)
        if tile_total < 1 or tile_total > PAGE_SCAN_MAX_TILES:
            raise AssertionError("Whole-page layout exceeded eight panels")
        # Two passes per panel at the render's own resolution, then two more
        # over an enlarged panel to recover the text too small for the first.
        # A panel the detector budget cannot enlarge has no gap passes, and
        # is left out of the total so progress counts only passes that run.
        full_target_edge = max(
            PAGE_SCAN_DETECTOR_MIN_LONG_EDGE,
            detection_primary_target_edge(masked_page),
        )
        gap_panel_ids = {
            panel.panel_id
            for _, panel, tile in tiles
            if detection_tile_target_edge(
                tile,
                full_size=page_size,
                pass_target_edge=full_target_edge,
                max_input_edge=DETECTION_TILE_MAX_INPUT_EDGE,
            )
            > detection_tile_target_edge(
                tile,
                full_size=page_size,
                pass_target_edge=full_target_edge,
            )
        }
        detector_pass_total = (tile_total + len(gap_panel_ids)) * len(
            PAGE_SCAN_ROTATIONS_CW
        )
        if detector_pass_total > PAGE_SCAN_MAX_DETECTOR_CALLS:
            raise AssertionError(
                "Whole-page scan exceeded "
                f"{PAGE_SCAN_MAX_DETECTOR_CALLS} detector calls"
            )
        page_candidates = []
        selected_panel_ids = {panel.panel_id for _, panel in processing_panels}
        panel_states = {
            panel.panel_id: (
                "pending" if panel.panel_id in selected_panel_ids else "skipped"
            )
            for panel in layout.panels
        }
        report(
            stage="preparing",
            message=(
                f"Preparing {tile_total} adaptive {scan_label} panel"
                f"{'s' if tile_total != 1 else ''}, "
                f"{len(layout.table_masks)} table masks, and "
                f"{detector_pass_total} detector-only passes"
            ),
            percent=10,
            completed=0,
            total=detector_pass_total,
            tile_total=tile_total,
            pass_total=detector_pass_total,
            operation_label="Adaptive page layout",
            overlay=layout.overlay(
                scope_kind=scan_scope_kind,
                panel_states=panel_states,
            ),
        )

        detector_pass_index = 0
        for tile_index, (panel_index, panel, tile) in enumerate(
            tiles,
            start=1,
        ):
            panel_id = panel.panel_id
            panel_states[panel_id] = "active"
            tile_image = masked_page.crop(tile.box)
            primary_image = build_primary_detection_image(tile_image)
            target_long_edge = detection_tile_target_edge(
                tile,
                full_size=page_size,
                pass_target_edge=full_target_edge,
            )
            for rotation_cw in PAGE_SCAN_ROTATIONS_CW:
                detector_pass_index += 1
                report(
                    stage="detecting",
                    message=(
                        f"Running detector-only pass {detector_pass_index} of "
                        f"{detector_pass_total}: panel {tile_index} of "
                        f"{tile_total}, {rotation_cw} deg"
                    ),
                    percent=(
                        12
                        + int(
                            40
                            * (detector_pass_index - 1)
                            / max(detector_pass_total, 1)
                        )
                    ),
                    completed=detector_pass_index - 1,
                    total=detector_pass_total,
                    pass_current=detector_pass_index,
                    pass_total=detector_pass_total,
                    tile_current=tile_index,
                    tile_total=tile_total,
                    operation_label=(
                        f"Panel {panel_id} · {rotation_cw} deg · "
                        f"{target_long_edge}px"
                    ),
                    candidate_count=len(page_candidates),
                    overlay=layout.overlay(
                        scope_kind=scan_scope_kind,
                        panel_states=panel_states,
                    ),
                )
                rotated = rotate_for_detection(primary_image, rotation_cw)
                detected_boxes = self._detector_only_boxes(
                    rotated,
                    target_long_edge=target_long_edge,
                )
                for detected in detected_boxes:
                    restored = map_quarter_turn_box_to_source(
                        detected,
                        rotation_cw,
                        tile_image.size,
                    )
                    if restored is None:
                        continue
                    mapped = map_tile_candidate(
                        {
                            "x": restored["x"],
                            "y": restored["y"],
                            "width": restored["w"],
                            "height": restored["h"],
                        },
                        tile,
                        tile_index=panel_index,
                        page_size=page_size,
                        detection_confidence=float(
                            restored.get("conf", 0.0)
                        ),
                        pass_index=detector_pass_index,
                        rotation_cw=rotation_cw,
                        polygon=restored.get("polygon"),
                    )
                    if mapped is not None:
                        page_candidates.append(mapped)

                report(
                    stage="detecting",
                    message=(
                        f"Completed detector-only pass {detector_pass_index} "
                        f"of {detector_pass_total}; collected "
                        f"{len(page_candidates)} raw candidates"
                    ),
                    percent=(
                        12
                        + int(
                            40
                            * detector_pass_index
                            / max(detector_pass_total, 1)
                        )
                    ),
                    completed=detector_pass_index,
                    total=detector_pass_total,
                    pass_current=detector_pass_index,
                    pass_total=detector_pass_total,
                    tile_current=tile_index,
                    tile_total=tile_total,
                    operation_label=(
                        f"Panel {panel_id} · {rotation_cw} deg complete"
                    ),
                    candidate_count=len(page_candidates),
                )

            panel_states[panel_id] = "completed"
            report(
                stage="detecting",
                message=f"Completed panel {tile_index} of {tile_total}",
                percent=(
                    12
                    + int(40 * detector_pass_index / max(detector_pass_total, 1))
                ),
                completed=detector_pass_index,
                total=detector_pass_total,
                pass_current=detector_pass_index,
                pass_total=detector_pass_total,
                tile_current=tile_index,
                tile_total=tile_total,
                operation_label=f"Panel {panel_id} complete",
                candidate_count=len(page_candidates),
                overlay=layout.overlay(
                    scope_kind=scan_scope_kind,
                    panel_states=panel_states,
                ),
            )

        # The primary passes above read whole callouts, because a panel at the
        # render's own resolution gives the detector one box per value. They
        # also walk past the smallest text on the sheet entirely. Enlarging
        # the panel finds it, but the same enlargement splits the values the
        # primary passes read correctly into their separate glyphs, and this
        # route does no grouping -- scanning the whole page that way turned
        # "0.5" into "5", lost "13.8±0.3" and published a dozen bare digits.
        # So the enlarged passes run second and are only allowed to add an
        # object where the primary passes found nothing at all.
        primary_candidates = deduplicate_page_candidates(page_candidates)
        gap_candidates: list[Any] = []
        for tile_index, (panel_index, panel, tile) in enumerate(
            tiles,
            start=1,
        ):
            panel_id = panel.panel_id
            tile_image = masked_page.crop(tile.box)
            primary_image = build_primary_detection_image(tile_image)
            gap_target_edge = detection_tile_target_edge(
                tile,
                full_size=page_size,
                pass_target_edge=full_target_edge,
                max_input_edge=DETECTION_TILE_MAX_INPUT_EDGE,
            )
            if panel_id not in gap_panel_ids:
                continue
            for rotation_cw in PAGE_SCAN_ROTATIONS_CW:
                detector_pass_index += 1
                report(
                    stage="detecting",
                    message=(
                        f"Running enlarged gap pass {detector_pass_index} of "
                        f"{detector_pass_total}: panel {tile_index} of "
                        f"{tile_total}, {rotation_cw} deg"
                    ),
                    percent=(
                        12
                        + int(
                            40
                            * (detector_pass_index - 1)
                            / max(detector_pass_total, 1)
                        )
                    ),
                    completed=detector_pass_index - 1,
                    total=detector_pass_total,
                    pass_current=detector_pass_index,
                    pass_total=detector_pass_total,
                    tile_current=tile_index,
                    tile_total=tile_total,
                    operation_label=(
                        f"Panel {panel_id} · gap · {rotation_cw} deg · "
                        f"{gap_target_edge}px"
                    ),
                    candidate_count=len(page_candidates),
                )
                rotated = rotate_for_detection(primary_image, rotation_cw)
                for detected in self._detector_only_boxes(
                    rotated,
                    target_long_edge=gap_target_edge,
                ):
                    restored = map_quarter_turn_box_to_source(
                        detected,
                        rotation_cw,
                        tile_image.size,
                    )
                    if restored is None:
                        continue
                    mapped = map_tile_candidate(
                        {
                            "x": restored["x"],
                            "y": restored["y"],
                            "width": restored["w"],
                            "height": restored["h"],
                        },
                        tile,
                        tile_index=panel_index,
                        page_size=page_size,
                        detection_confidence=float(restored.get("conf", 0.0)),
                        pass_index=detector_pass_index,
                        rotation_cw=rotation_cw,
                        polygon=restored.get("polygon"),
                    )
                    if mapped is not None:
                        gap_candidates.append(mapped)

        recovered_gap_candidates = uncovered_gap_candidates(
            gap_candidates,
            primary_candidates,
        )
        page_candidates.extend(recovered_gap_candidates)
        report(
            stage="detecting",
            message=(
                f"Enlarged gap passes recovered "
                f"{len(recovered_gap_candidates)} objects the primary passes "
                f"did not see, from {len(gap_candidates)} detections"
            ),
            percent=53,
            completed=detector_pass_total,
            total=detector_pass_total,
            pass_current=detector_pass_total,
            pass_total=detector_pass_total,
            tile_current=tile_total,
            tile_total=tile_total,
            operation_label="Enlarged gap passes complete",
            candidate_count=len(page_candidates),
        )

        report(
            stage="grouping",
            message=(
                f"Strictly deduplicating {len(page_candidates)} atomic "
                "detector candidates"
            ),
            percent=54,
            completed=0,
            total=1,
            tile_current=tile_total,
            tile_total=tile_total,
            pass_current=detector_pass_total,
            pass_total=detector_pass_total,
            operation_label="Atomic candidate deduplication",
            candidate_count=len(page_candidates),
        )
        deduplicated_candidates = deduplicate_page_candidates(page_candidates)
        duplicates_removed = len(page_candidates) - len(deduplicated_candidates)
        scoped_candidates = [
            candidate
            for candidate in deduplicated_candidates
            if scan_scope is None
            or bbox_center_in_scope(candidate.bbox, scan_scope)
        ]
        outside_scope_count = (
            len(deduplicated_candidates) - len(scoped_candidates)
        )
        new_candidates = [
            candidate
            for candidate in scoped_candidates
            if not overlaps_existing_value(
                candidate.bbox,
                existing_value_boxes,
            )
        ]
        skipped_existing_count = (
            len(scoped_candidates) - len(new_candidates)
        )
        final_candidates = assign_candidate_ids(new_candidates)
        neutral_overlay_candidates = [
            {
                "id": candidate.candidate_id,
                "bbox": dict(candidate.bbox),
                "state": "detected",
            }
            for candidate in final_candidates
        ]
        outside_scope_message = (
            f", skipped {outside_scope_count} outside the selection"
            if scan_scope is not None
            else ""
        )
        report(
            stage="grouping",
            message=(
                f"Prepared {len(final_candidates)} {scan_label} objects; "
                f"removed {duplicates_removed} same-object duplicates"
                f"{outside_scope_message} and "
                f"{skipped_existing_count} existing balloons"
            ),
            percent=57,
            completed=1,
            total=1,
            tile_current=tile_total,
            tile_total=tile_total,
            pass_current=detector_pass_total,
            pass_total=detector_pass_total,
            operation_label="Atomic candidate deduplication complete",
            candidate_count=len(final_candidates),
            overlay=layout.overlay(
                scope_kind=scan_scope_kind,
                panel_states=panel_states,
                candidates=neutral_overlay_candidates,
            ),
        )

        margin = 6
        page_width, page_height = page_size
        detected_count = len(final_candidates)
        primary_recognized_count = 0
        ocr_records: list[dict[str, Any]] = []
        candidate_crops: list[Image.Image] = []
        candidate_reading_hints: list[int | None] = []
        for candidate in final_candidates:
            bbox = candidate.bbox
            x0 = max(0, int(bbox["x"] - margin))
            y0 = max(0, int(bbox["y"] - margin))
            x1 = min(
                page_width,
                int(bbox["x"] + bbox["width"] + margin + 0.999),
            )
            y1 = min(
                page_height,
                int(bbox["y"] + bbox["height"] + margin + 0.999),
            )
            candidate_crops.append(
                image.crop((x0, y0, x1, y1))
                if x1 > x0 and y1 > y0
                else Image.new("RGB", (1, 1), (255, 255, 255))
            )
            # An object no upright pass ever saw is text written up the side
            # of a view. Recognition reads every ambiguous crop both ways and
            # keeps the better answer, but a short numeric callout reads as a
            # real value either way -- the drawing's "10" came back as "01" --
            # and this is the evidence that settles it.
            candidate_reading_hints.append(
                90 if candidate.quarter_turn_only else None
            )

        primary_batch_total = (
            (detected_count + PAGE_SCAN_RECOGNITION_BATCH_SIZE - 1)
            // PAGE_SCAN_RECOGNITION_BATCH_SIZE
        )
        for batch_index, batch_start in enumerate(
            range(0, detected_count, PAGE_SCAN_RECOGNITION_BATCH_SIZE),
            start=1,
        ):
            batch_end = min(
                detected_count,
                batch_start + PAGE_SCAN_RECOGNITION_BATCH_SIZE,
            )
            report(
                stage="recognizing",
                message=(
                    f"Primary recognition batch {batch_index} of "
                    f"{primary_batch_total} ({batch_start + 1}–{batch_end} "
                    f"of {detected_count} objects)"
                ),
                percent=(
                    59
                    + int(
                        17
                        * (batch_index - 1)
                        / max(primary_batch_total, 1)
                    )
                ),
                completed=batch_index - 1,
                total=primary_batch_total,
                batch_current=batch_index,
                batch_total=primary_batch_total,
                operation_label=(
                    f"Primary recognition {batch_index}/{primary_batch_total}"
                ),
                candidate_count=detected_count,
                overlay=layout.overlay(
                    scope_kind=scan_scope_kind,
                    panel_states=panel_states,
                    candidates=neutral_overlay_candidates,
                ),
            )
            with trace_span(
                "Classic batch recognition",
                first_object=batch_start + 1, object_count=batch_end - batch_start,
            ):
                batch_results = self._recognize_page_batch(
                    candidate_crops[batch_start:batch_end],
                    batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
                    reading_hints=candidate_reading_hints[batch_start:batch_end],
                )
            if len(batch_results) != batch_end - batch_start:
                raise RuntimeError(
                    "Page recognition batch returned an unexpected result count"
                )
            for candidate, result in zip(
                final_candidates[batch_start:batch_end],
                batch_results,
            ):
                text = str(result.get("text") or "").strip()
                if text:
                    primary_recognized_count += 1
                ocr_records.append(
                    {
                        "candidate": candidate,
                        "candidate_id": candidate.candidate_id,
                        "bbox": candidate.bbox,
                        "polygon": [list(point) for point in candidate.polygon],
                        "text": text,
                        "result": result,
                        "recognized": bool(text),
                        "context_text": "",
                    }
                )
            report(
                stage="recognizing",
                message=(
                    f"Completed primary batch {batch_index} of "
                    f"{primary_batch_total}; read {primary_recognized_count}"
                ),
                percent=(
                    59
                    + int(
                        17 * batch_index / max(primary_batch_total, 1)
                    )
                ),
                completed=batch_index,
                total=primary_batch_total,
                batch_current=batch_index,
                batch_total=primary_batch_total,
                operation_label=(
                    f"Primary recognition {batch_index}/{primary_batch_total}"
                ),
                candidate_count=detected_count,
            )

        selected_recovery_indexes = select_recovery_record_indexes(
            ocr_records,
            maximum=RECOVERY_MAX_CANDIDATES,
        )
        selected_recovery_set = set(selected_recovery_indexes)
        all_doubtful_indexes = {
            index
            for index, record in enumerate(ocr_records)
            if result_needs_recovery(record["result"])
        }
        budget_exhausted_indexes = (
            all_doubtful_indexes - selected_recovery_set
        )
        recovery_attempts: dict[int, list[dict[str, Any]]] = {
            index: [] for index in selected_recovery_indexes
        }
        recovery_crops = {
            index: build_recovery_crops(
                image,
                ocr_records[index]["bbox"],
                ocr_records[index]["polygon"],
            )
            for index in selected_recovery_indexes
        }
        recovery_overlay_candidates = [
            {
                "id": record["candidate_id"],
                "bbox": dict(record["bbox"]),
                "state": (
                    "recovering"
                    if index in selected_recovery_set
                    else "detected"
                ),
                "text": record["text"],
            }
            for index, record in enumerate(ocr_records)
        ]
        first_recovery_batch_total = (
            (
                len(selected_recovery_indexes)
                + PAGE_SCAN_RECOGNITION_BATCH_SIZE
                - 1
            )
            // PAGE_SCAN_RECOGNITION_BATCH_SIZE
        )
        for first_batch_index, batch_start in enumerate(
            range(
                0,
                len(selected_recovery_indexes),
                PAGE_SCAN_RECOGNITION_BATCH_SIZE,
            ),
            start=1,
        ):
            batch_indexes = selected_recovery_indexes[
                batch_start : batch_start + PAGE_SCAN_RECOGNITION_BATCH_SIZE
            ]
            batch_profile = recovery_crops[batch_indexes[0]][0].profile
            report(
                stage="recovering",
                message=(
                    f"Recovery pass 1 batch {first_batch_index} of "
                    f"{first_recovery_batch_total}: "
                    f"{batch_profile.replace('_', ' ')}"
                ),
                percent=(
                    77
                    + int(
                        6
                        * (first_batch_index - 1)
                        / max(first_recovery_batch_total, 1)
                    )
                ),
                completed=first_batch_index - 1,
                total=first_recovery_batch_total,
                batch_current=first_batch_index,
                batch_total=first_recovery_batch_total,
                operation_label=(
                    f"Recovery pass 1 "
                    f"{first_batch_index}/{first_recovery_batch_total}"
                ),
                candidate_count=len(selected_recovery_indexes),
                overlay=layout.overlay(
                    scope_kind=scan_scope_kind,
                    panel_states=panel_states,
                    candidates=recovery_overlay_candidates,
                ),
            )
            results = self._recognize_page_batch(
                [recovery_crops[index][0].image for index in batch_indexes],
                batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
                profile=batch_profile,
            )
            if len(results) != len(batch_indexes):
                raise RuntimeError(
                    "Page recovery batch returned an unexpected result count"
                )
            for record_index, result in zip(batch_indexes, results):
                recovery_attempts[record_index].append(result)
            report(
                stage="recovering",
                message=(
                    f"Completed recovery pass 1 batch {first_batch_index} of "
                    f"{first_recovery_batch_total}"
                ),
                percent=(
                    77
                    + int(
                        6
                        * first_batch_index
                        / max(first_recovery_batch_total, 1)
                    )
                ),
                completed=first_batch_index,
                total=first_recovery_batch_total,
                batch_current=first_batch_index,
                batch_total=first_recovery_batch_total,
                operation_label=(
                    f"Recovery pass 1 "
                    f"{first_batch_index}/{first_recovery_batch_total}"
                ),
                candidate_count=len(selected_recovery_indexes),
            )

        second_recovery_indexes = [
            index
            for index in selected_recovery_indexes
            if recovery_attempts[index]
            and result_needs_second_recovery(
                ocr_records[index]["result"],
                recovery_attempts[index][0],
            )
        ]
        second_recovery_batch_total = (
            (
                len(second_recovery_indexes)
                + PAGE_SCAN_RECOGNITION_BATCH_SIZE
                - 1
            )
            // PAGE_SCAN_RECOGNITION_BATCH_SIZE
        )
        recovery_batch_total = (
            first_recovery_batch_total + second_recovery_batch_total
        )
        for second_batch_index, batch_start in enumerate(
            range(
                0,
                len(second_recovery_indexes),
                PAGE_SCAN_RECOGNITION_BATCH_SIZE,
            ),
            start=1,
        ):
            recovery_batch_index = (
                first_recovery_batch_total + second_batch_index
            )
            batch_indexes = second_recovery_indexes[
                batch_start : batch_start + PAGE_SCAN_RECOGNITION_BATCH_SIZE
            ]
            batch_profile = recovery_crops[batch_indexes[0]][1].profile
            report(
                stage="recovering",
                message=(
                    f"Recovery pass 2 batch {second_batch_index} of "
                    f"{second_recovery_batch_total}: "
                    f"{batch_profile.replace('_', ' ')}"
                ),
                percent=(
                    83
                    + int(
                        6
                        * (second_batch_index - 1)
                        / max(second_recovery_batch_total, 1)
                    )
                ),
                completed=recovery_batch_index - 1,
                total=recovery_batch_total,
                batch_current=recovery_batch_index,
                batch_total=recovery_batch_total,
                operation_label=(
                    f"Recovery pass 2 "
                    f"{second_batch_index}/{second_recovery_batch_total}"
                ),
                candidate_count=len(second_recovery_indexes),
                overlay=layout.overlay(
                    scope_kind=scan_scope_kind,
                    panel_states=panel_states,
                    candidates=recovery_overlay_candidates,
                ),
            )
            results = self._recognize_page_batch(
                [recovery_crops[index][1].image for index in batch_indexes],
                batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
                profile=batch_profile,
            )
            if len(results) != len(batch_indexes):
                raise RuntimeError(
                    "Page recovery batch returned an unexpected result count"
                )
            for record_index, result in zip(batch_indexes, results):
                recovery_attempts[record_index].append(result)
            report(
                stage="recovering",
                message=(
                    f"Completed recovery pass 2 batch {second_batch_index} of "
                    f"{second_recovery_batch_total}"
                ),
                percent=(
                    83
                    + int(
                        6
                        * second_batch_index
                        / max(second_recovery_batch_total, 1)
                    )
                ),
                completed=recovery_batch_index,
                total=recovery_batch_total,
                batch_current=recovery_batch_index,
                batch_total=recovery_batch_total,
                operation_label=(
                    f"Recovery pass 2 "
                    f"{second_batch_index}/{second_recovery_batch_total}"
                ),
                candidate_count=len(second_recovery_indexes),
            )

        for index, record in enumerate(ocr_records):
            resolved = resolve_recovery_consensus(
                record["result"],
                recovery_attempts.get(index, ()),
                attempted=index in selected_recovery_set,
                budget_exhausted=index in budget_exhausted_indexes,
            )
            record["result"] = resolved
            # The multilingual recogniser emits a CJK character for a stroke
            # cluster it cannot resolve, so "R1.4" can arrive as "月1.4". The
            # section route has always stripped these; the page route did not,
            # and the residue then failed every downstream value check.
            normalized_text = normalize_page_value_text(
                strip_foreign_glyphs(str(resolved.get("text") or ""))
            )
            resolved["text"] = normalized_text
            record["text"] = normalized_text
            record["recognized"] = bool(record["text"])

        context_indexes = [
            index
            for index, record in enumerate(ocr_records)
            if record["recognized"]
            and needs_expanded_filter_context(
                record["text"],
                record["bbox"],
            )
        ]
        for index in context_indexes:
            ocr_records[index]["context_text"] = reconstruct_line_context(
                ocr_records[index],
                ocr_records,
            )
        context_ocr_indexes = context_indexes[:CONTEXT_MAX_CANDIDATES]
        context_batch_total = (
            (
                len(context_ocr_indexes)
                + PAGE_SCAN_RECOGNITION_BATCH_SIZE
                - 1
            )
            // PAGE_SCAN_RECOGNITION_BATCH_SIZE
        )
        for context_batch_index, batch_start in enumerate(
            range(
                0,
                len(context_ocr_indexes),
                PAGE_SCAN_RECOGNITION_BATCH_SIZE,
            ),
            start=1,
        ):
            batch_indexes = context_ocr_indexes[
                batch_start : batch_start + PAGE_SCAN_RECOGNITION_BATCH_SIZE
            ]
            report(
                stage="context",
                message=(
                    f"Context batch {context_batch_index} of "
                    f"{context_batch_total} for exclusion-prone values"
                ),
                percent=(
                    90
                    + int(
                        4
                        * (context_batch_index - 1)
                        / max(context_batch_total, 1)
                    )
                ),
                completed=context_batch_index - 1,
                total=context_batch_total,
                batch_current=context_batch_index,
                batch_total=context_batch_total,
                operation_label=(
                    f"Filter context {context_batch_index}/{context_batch_total}"
                ),
                candidate_count=len(context_ocr_indexes),
            )
            results = self._recognize_page_batch(
                [
                    build_context_crop(image, ocr_records[index]["bbox"])
                    for index in batch_indexes
                ],
                batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE,
                profile="context_recognition",
            )
            if len(results) != len(batch_indexes):
                raise RuntimeError(
                    "Page context batch returned an unexpected result count"
                )
            for record_index, context_result in zip(batch_indexes, results):
                parts = [
                    ocr_records[record_index]["context_text"],
                    str(context_result.get("raw_ocr") or "").strip(),
                    str(context_result.get("text") or "").strip(),
                ]
                ocr_records[record_index]["context_text"] = " ".join(
                    dict.fromkeys(part for part in parts if part)
                )
            report(
                stage="context",
                message=(
                    f"Completed context batch {context_batch_index} of "
                    f"{context_batch_total}"
                ),
                percent=(
                    90
                    + int(
                        4
                        * context_batch_index
                        / max(context_batch_total, 1)
                    )
                ),
                completed=context_batch_index,
                total=context_batch_total,
                batch_current=context_batch_index,
                batch_total=context_batch_total,
                operation_label=(
                    f"Filter context {context_batch_index}/{context_batch_total}"
                ),
                candidate_count=len(context_ocr_indexes),
            )

        table_masks = [mask.to_dict() for mask in layout.table_masks]
        hard_exclusion_rules = {
            "table_region",
            # A sheet-frame zone label is not a value a human can confirm, so
            # it is dropped outright. Left out of this set it fell through to
            # the review queue instead, which filled the queue with the very
            # "1" ... "8" border digits the rule exists to remove.
            "sheet_frame_label",
            "detail_view_section",
            "scale_information",
            "date",
            "revision_history",
            "note_information",
            "document_metadata",
            # Decided on the PRELIMINARY reading and never revisited, which
            # is the only point at which the evidence still exists: the
            # upright pass reads a printed line whole, and the authoritative
            # re-read of that same box comes back empty because a sentence is
            # not one engineering value. Excluding here also spares every
            # fragment of the line a re-read it has no use for.
            "text_line_fragment",
        }

        def build_filter_candidates() -> list[PageValueCandidate]:
            return [
                PageValueCandidate(
                    text=record["text"],
                    bbox=record["bbox"],
                    context_text=record["context_text"],
                )
                for record in ocr_records
            ]

        def resolve_candidate_state(
            record: dict[str, Any],
            decision: Any,
            *,
            authoritative: bool,
        ) -> tuple[str, str]:
            result = record["result"]
            review_reason = str(result.get("review_reason") or "").strip()
            if decision.rule_name in hard_exclusion_rules:
                return "excluded", decision.reason


            if not record["recognized"]:
                # No text at all. Once the AUTHORITATIVE pass has also come
                # back empty, the detector fired on ink that is not writing —
                # hatching, a leader line, an arrowhead — and there is nothing
                # for anyone to confirm. On a real sheet that was 27 of 57
                # queued items, all blank, which is the noise that teaches an
                # inspector to stop reading the queue.
                #
                # Before that pass runs, an empty read must stay a review: this
                # state is what SELECTS an object for the expensive re-read, so
                # excluding here would deny it its second chance. Doing that
                # cost seven published values on one sheet.
                if authoritative:
                    return (
                        "excluded",
                        review_reason
                        or "Recognition found no text at this object",
                    )
                return (
                    "review",
                    review_reason or "Accurate recognition returned no text",
                )
            if result.get("authoritative_review_required"):
                return (
                    "review",
                    review_reason
                    or "Authoritative OCR requires manual confirmation",
                )
            if not decision.accepted:
                if (
                    decision.rule_name == "no_numeric_component"
                    and (
                        result.get("stable_alpha")
                        or not result.get("needs_review", False)
                    )
                ):
                    return "excluded", decision.reason
                return (
                    "review",
                    review_reason
                    or "The detected object could not be read as an engineering value",
                )
            # Full Draw Value OCR is authoritative. Its confidence/retry flag
            # is diagnostic and must not demote a structurally valid value.
            if not authoritative and result.get("needs_review", False):
                return (
                    "review",
                    review_reason
                    or "Recognition remains genuinely ambiguous after recovery",
                )
            return "eligible", decision.reason

        # Keep the current fast page policy as the cost gate. Only objects that
        # would be published or reviewed receive the expensive Draw Value OCR.
        preliminary_filter_candidates = build_filter_candidates()
        preliminary_decisions: list[Any] = []
        authoritative_indexes: list[int] = []
        for filter_index, (record, filter_candidate) in enumerate(
            zip(ocr_records, preliminary_filter_candidates),
            start=1,
        ):
            report(
                stage="filtering",
                message=(
                    f"Checking page policy for object {filter_index} of "
                    f"{detected_count}"
                ),
                percent=94,
                completed=filter_index,
                total=detected_count,
                object_current=filter_index,
                object_total=detected_count,
                operation_label="Preliminary page value filters",
                candidate_count=detected_count,
            )
            decision = evaluate_page_value(
                filter_candidate,
                page_candidates=preliminary_filter_candidates,
                table_masks=table_masks,
                page_size=image.size,
            )
            preliminary_decisions.append(decision)
            preliminary_state, preliminary_reason = resolve_candidate_state(
                record,
                decision,
                authoritative=False,
            )
            record["preliminary_state"] = preliminary_state
            record["preliminary_reason"] = preliminary_reason
            if preliminary_state != "excluded":
                authoritative_indexes.append(filter_index - 1)

        authoritative_total = len(authoritative_indexes)
        for reread_index, record_index in enumerate(
            authoritative_indexes,
            start=1,
        ):
            record = ocr_records[record_index]
            report(
                stage="rereading",
                message=(
                    f"Reading final value {reread_index} of "
                    f"{authoritative_total} with Draw Value OCR"
                ),
                percent=(
                    95
                    + int(
                        2
                        * (reread_index - 1)
                        / max(authoritative_total, 1)
                    )
                ),
                completed=reread_index - 1,
                total=authoritative_total,
                object_current=reread_index,
                object_total=authoritative_total,
                operation_label="Authoritative value OCR",
                candidate_count=authoritative_total,
            )
            with trace_span(
                "Classic object reread", first_object=record_index + 1, object_count=1,
            ):
                previous_result = dict(record["result"])
                record["preliminary_result"] = previous_result
                authoritative_crops = build_authoritative_crops(
                    image,
                    record["bbox"],
                    record["polygon"],
                )
                tight_crop = authoritative_crops[0]
                tight_result = self.recognize(
                    tight_crop.image,
                    debug_dump=debug_dump,
                    debug_dump_force=debug_dump_force,
                    compute_text_bbox=True,
                )
                authoritative_attempts = [
                    assess_authoritative_result(tight_result, tight_crop)
                ]
                if authoritative_result_needs_retry(authoritative_attempts[0]):
                    padded_crop = authoritative_crops[1]
                    padded_result = self.recognize(
                        padded_crop.image,
                        debug_dump=debug_dump,
                        debug_dump_force=debug_dump_force,
                        compute_text_bbox=True,
                    )
                    authoritative_attempts.append(
                        assess_authoritative_result(padded_result, padded_crop)
                    )
                accurate_result = resolve_authoritative_hypotheses(
                    previous_result,
                    authoritative_attempts,
                )
                # Normalise exactly as the preliminary read is normalised above.
                # Without this the authoritative text was published raw, so a
                # value that only the re-read got right kept whatever glyph the
                # recogniser happened to emit — a depth callout reached the sheet
                # as "M3x0.5-6H \u2193 13" while the identical preliminary read
                # would have been published as "M3x0.5-6H \u21a7 13".
                accurate_text = normalize_page_value_text(
                    strip_foreign_glyphs(str(accurate_result.get("text") or ""))
                )
                accurate_result = dict(accurate_result)
                accurate_result["text"] = accurate_text
                record["result"] = accurate_result
                record["text"] = accurate_text
                record["recognized"] = bool(accurate_text)
                record["authoritative_reread"] = True
            report(
                stage="rereading",
                message=(
                    f"Read final value {reread_index} of "
                    f"{authoritative_total}"
                ),
                percent=(
                    95
                    + int(
                        2 * reread_index / max(authoritative_total, 1)
                    )
                ),
                completed=reread_index,
                total=authoritative_total,
                object_current=reread_index,
                object_total=authoritative_total,
                operation_label="Authoritative value OCR",
                candidate_count=authoritative_total,
            )

        # Refresh cheap neighbouring-token context after authoritative text has
        # replaced preliminary OCR. Existing expanded context reads are kept.
        for record in ocr_records:
            if not record["recognized"] or not needs_expanded_filter_context(
                record["text"],
                record["bbox"],
            ):
                continue
            reconstructed = reconstruct_line_context(record, ocr_records)
            record["context_text"] = " ".join(
                dict.fromkeys(
                    part
                    for part in (record["context_text"], reconstructed)
                    if part
                )
            )

        filter_candidates = build_filter_candidates()
        filter_rule_counts: Counter[str] = Counter()
        regions: list[dict[str, Any]] = []
        review_candidates: list[dict[str, Any]] = []
        candidate_outcomes: list[dict[str, Any]] = []
        filtered_overlay_candidates: list[dict[str, object]] = []

        for filter_index, (record, filter_candidate) in enumerate(
            zip(ocr_records, filter_candidates),
            start=1,
        ):
            report(
                stage="filtering",
                message=(
                    f"Resolving final state for object {filter_index} of "
                    f"{detected_count}"
                ),
                percent=97,
                completed=filter_index,
                total=detected_count,
                object_current=filter_index,
                object_total=detected_count,
                operation_label="Final page value filters",
                candidate_count=detected_count,
            )
            if (
                record.get("preliminary_state") == "excluded"
                and not record.get("authoritative_reread", False)
            ):
                decision = preliminary_decisions[filter_index - 1]
                final_state = "excluded"
                final_reason = str(record.get("preliminary_reason") or "")
            else:
                decision = evaluate_page_value(
                    filter_candidate,
                    page_candidates=filter_candidates,
                    table_masks=table_masks,
                    page_size=image.size,
                )
                final_state, final_reason = resolve_candidate_state(
                    record,
                    decision,
                    authoritative=bool(record.get("authoritative_reread")),
                )
            if not record["recognized"] and decision.rule_name != "table_region":
                filter_rule_counts["unread"] += 1
            else:
                filter_rule_counts[decision.rule_name] += 1

            candidate = record["candidate"]
            result = record["result"]
            # A non-numeric review proposal is safer as a blank editable value
            # than misleading OCR such as "rat". Raw text remains diagnostic.
            published_text = record["text"]
            if (
                final_state == "review"
                and decision.rule_name == "no_numeric_component"
            ):
                published_text = ""

            # The labelling rules, on the text actually published. This region
            # was the one place a scan built without them: on every scanned
            # drawing read by the whole-page route the values arrived with no
            # category and no label, while the section and text-layer routes
            # labelled the same values. The read's own symbols go with it, as
            # recognize() passes them.
            symbols = result.get("symbols_detected")
            feature = classify_feature(
                published_text,
                symbols=symbols if isinstance(symbols, dict) else None,
            )
            common_region = {
                "candidate_id": record["candidate_id"],
                "bbox": record["bbox"],
                "text": published_text,
                "confidence": result.get("confidence", 0.0),
                "type": result.get("type"),
                "category": feature.category,
                "subtype": feature.subtype,
                "label": feature.label,
                "orientation": result.get("orientation", "horizontal"),
                "rotation": result.get("rotation", 0),
                "needs_review": final_state == "review",
                "recognized": record["recognized"],
                "boundary_review": candidate.boundary_review,
                "agreement": result.get("agreement", 0.0),
                "engine": result.get("engine", "paddleocr"),
                "symbols_detected": result.get("symbols_detected"),
                "ocr_profile": result.get("ocr_profile", "batch_recognition"),
                "page_filter_rule": decision.rule_name,
                "page_filter_reason": decision.reason,
                "review_reason": final_reason if final_state == "review" else "",
                "recovery_attempted": bool(result.get("recovery_attempted")),
                "authoritative_reread": bool(
                    result.get("authoritative_reread")
                ),
                "authoritative_target_owned": bool(
                    result.get("authoritative_target_owned")
                ),
                "numeric_conflict": bool(result.get("numeric_conflict")),
            }
            oriented_box = result.get("oriented_box") or record.get(
                "oriented_box"
            )
            if isinstance(oriented_box, dict):
                common_region["oriented_box"] = dict(oriented_box)
            if final_state == "eligible":
                regions.append(common_region)
            elif final_state == "review":
                review_candidates.append(common_region)

            outcome = {
                "candidate_id": record["candidate_id"],
                "bbox": dict(record["bbox"]),
                "polygon": [list(point) for point in candidate.polygon],
                "state": final_state,
                "text": published_text,
                "raw_text": str(
                    result.get("raw_ocr")
                    or result.get("text")
                    or record.get("text")
                    or ""
                ),
                "preliminary_text": str(
                    (record.get("preliminary_result") or {}).get("raw_ocr")
                    or (record.get("preliminary_result") or {}).get("text")
                    or record.get("preliminary_text")
                    or ""
                ),
                "confidence": float(result.get("confidence") or 0.0),
                "recognized": record["recognized"],
                "reason": final_reason or decision.reason,
                "rule": decision.rule_name,
                "type": common_region.get("type"),
                "category": common_region.get("category"),
                "subtype": common_region.get("subtype"),
                "label": common_region.get("label"),
                "orientation": common_region.get("orientation", "horizontal"),
                "rotation": float(common_region.get("rotation") or 0.0),
                "oriented_box": common_region.get("oriented_box"),
                "recovery_attempted": bool(result.get("recovery_attempted")),
                "authoritative_reread": bool(
                    result.get("authoritative_reread")
                ),
            }
            candidate_outcomes.append(outcome)
            filtered_overlay_candidates.append(
                {
                    "id": record["candidate_id"],
                    "bbox": dict(record["bbox"]),
                    "state": final_state,
                    "text": published_text,
                    "reason": final_reason,
                    "rule": decision.rule_name,
                }
            )

        # Two callouts stacked one above the other read back as a single
        # garbled string here — "Ø0.620 / 0.612" came out as "0.020D0.612" and
        # "8.00[203.20] / 9.00[228.60]" as "8.007oo" — because this route
        # recognises each detected object once and never looks inside a fused
        # one. The section route has always re-segmented such a read; the same
        # pass runs here, replacing a region only when the finer look actually
        # resolves two or more worthy values.
        from note_blocks import InkMap

        split_regions: list[dict[str, Any]] = []
        split_ink: InkMap | None = None
        ruled_lines: list[tuple[Mapping[str, float], set[int]]] = []
        split_total = len(regions)
        report(
            stage="splitting",
            message=f"Checking {split_total} values for stacked callouts",
            percent=97,
            completed=0,
            total=split_total,
            object_current=0,
            object_total=split_total,
            operation_label="Stacked-value splitting",
            candidate_count=split_total,
        )
        from page_scan import is_limit_pair

        for split_index, region in enumerate(regions, start=1):
            text = str(region.get("text") or "")
            box = region["bbox"]
            if is_limit_pair(text):
                split_regions.append(region)
                continue
            tall = box["height"] >= 1.6 * _PAGE_SPLIT_LINE_RATIO * max(
                box["width"], 1.0
            )
            if count_dimension_values(text) < 2 and not tall:
                # Side by side rather than stacked: two values either side of
                # an extension line, read as one.
                ruled = None
                if not float(region.get("rotation") or 0.0):
                    if split_ink is None:
                        split_ink = InkMap(image)
                    try:
                        ruled = self._split_at_interior_rules(image, split_ink, box)
                    except Exception:
                        ruled = None
                if ruled and all(
                    is_complete_engineering_value(
                        normalize_page_value_text(str(piece.get("text") or ""))
                    )
                    for piece in ruled
                ):
                    split_regions.extend(ruled)
                    detected_count += len(ruled) - 1
                    ruled_lines.append((box, {id(piece) for piece in ruled}))
                else:
                    split_regions.append(region)
                report(
                    stage="splitting",
                    message=f"Checked stacked value {split_index} of {split_total}",
                    percent=97,
                    completed=split_index,
                    total=split_total,
                    object_current=split_index,
                    object_total=split_total,
                    operation_label="Stacked-value splitting",
                    candidate_count=len(split_regions),
                )
                continue
            margin = 6
            coords = (
                max(0, int(box["x"] - margin)),
                max(0, int(box["y"] - margin)),
                min(image.width, int(box["x"] + box["width"] + margin)),
                min(image.height, int(box["y"] + box["height"] + margin)),
            )
            try:
                pieces = self._split_stacked_cluster(image, coords)
            except Exception:
                pieces = None
            # Splitting a garbled read just yields garbled pieces, so the
            # finer look is only taken when every piece it produced is itself
            # a complete engineering value. That keeps the recovered
            # "8.00[203.20]" / "9.00[228.60]" pair and discards the fragments
            # a failed split leaves behind.
            usable = bool(pieces) and len(pieces) >= 2 and all(
                is_complete_engineering_value(
                    normalize_page_value_text(str(piece.get("text") or ""))
                )
                for piece in pieces
            )
            if usable:
                split_regions.extend(pieces)
                detected_count += len(pieces) - 1
            else:
                split_regions.append(region)
            report(
                stage="splitting",
                message=f"Checked stacked value {split_index} of {split_total}",
                percent=97,
                completed=split_index,
                total=split_total,
                object_current=split_index,
                object_total=split_total,
                operation_label="Stacked-value splitting",
                candidate_count=len(split_regions),
            )
        # The upright pass read pieces of a ruled line on their own as well
        # ("891" and "110.1" inside "16.8 | 10.7"). The cut has read that line
        # properly, so whatever else lies inside it gives way; left in, the
        # duplicate pass keeps "110.1" over "10.7" for its extra digit.
        if ruled_lines:
            before_ruled = len(split_regions)
            split_regions = [
                region
                for region in split_regions
                if not any(
                    id(region) not in pieces
                    and _share_inside(region["bbox"], line) >= 0.6
                    for line, pieces in ruled_lines
                )
            ]
            detected_count -= before_ruled - len(split_regions)
        regions = split_regions

        # Slanted callouts (chamfers, angled fits) that this route cannot read:
        # its detection only ever levels by a quarter turn, so text drawn along
        # a leader line — "Ø20H10 +0.084" on a real sheet — is never recovered.
        # The pass needs raw detection boxes to find the slant neighbourhoods,
        # and runs only when a slant is actually present, so an orthogonal sheet
        # pays one Hough call. Appended after the page policy, so an angled read
        # only ADDS a value the upright passes missed; detected_count moves with
        # it so the state invariant below still balances.
        try:
            if read_slanted:
                report(
                    stage="slanted",
                    message="Finding slanted callout neighbourhoods",
                    percent=98,
                    completed=0,
                    total=0,
                    operation_label="Slanted-callout recovery",
                    candidate_count=len(regions),
                )

            def report_slanted_progress(**progress: Any) -> None:
                label = str(progress.get("label") or "slanted callout read")
                report(
                    stage="slanted",
                    message=label,
                    percent=98,
                    completed=int(progress.get("completed") or 0),
                    total=int(progress.get("total") or 0),
                    operation_label="Slanted-callout recovery",
                    candidate_count=int(
                        progress.get("candidate_count") or len(regions)
                    ),
                )

            # The defaults are tuned for a zoomed-in selection, where every
            # diagonal callout belongs to one neighbourhood and a generous
            # merge margin is what keeps a value with its deviation stack. A
            # sheet is the opposite problem: inflating each diagonal box by
            # its own size merges the whole centre of this drawing into one
            # 2326x2211 region, 21% of the page. That region is then levelled
            # by a SINGLE angle, while the callouts inside it sit at four --
            # the bore stack near -60, "3.8±0.3" and "17" near -20, the R4.5
            # leaders near -30, the chamfer near -55. So none of them is read.
            #
            # Merging tightly and expanding afterwards keeps each callout's
            # context without pooling it with its neighbours: the same page
            # goes from 8 neighbourhoods, one of them 21% of the sheet, to 16
            # that are each under 0.2% of it.
            if read_slanted:
                angled_regions = self._detect_angled_regions(
                    context_image,
                    regions,
                    det_boxes=self.detect_regions(context_image),
                    max_rois=PAGE_SCAN_MAX_SLANT_NEIGHBOURHOODS,
                    margin_frac=PAGE_SCAN_SLANT_MERGE_MARGIN,
                    expand_frac=PAGE_SCAN_SLANT_CONTEXT_MARGIN,
                    whole_image=(
                        max(image.size) <= PAGE_SCAN_SLANT_WHOLE_IMAGE_MAX_EDGE
                    ),
                    progress_callback=report_slanted_progress,
                )
            else:
                angled_regions = []
        except Exception:
            # The upright balloons are the point of the scan; a failed angled
            # recovery must never discard them.
            angled_regions = []
        if scan_scope is not None:
            angled_regions = [
                region
                for region in angled_regions
                if bbox_center_in_scope(region["bbox"], scan_scope)
            ]
        if read_slanted:
            report(
                stage="slanted",
                message=f"Recovered {len(angled_regions)} slanted callouts",
                percent=98,
                completed=1,
                total=1,
                operation_label="Slanted-callout recovery",
                candidate_count=len(angled_regions),
            )
        if angled_regions:
            regions.extend(angled_regions)
            detected_count += len(angled_regions)
        # A base region the levelled read stood in for — the value's deviation
        # stack read on its own, or a garbled fragment of it — is dropped here.
        # The section route has always done this; this one did not, so both the
        # whole callout and the fragment it replaced were balloonned, leaving
        # "Ø20H10+0.084/0" next to a second balloon reading just "+0.0840".
        # detected_count drops with them so the state invariant still balances.
        before_supersede = len(regions)
        regions = [r for r in regions if not r.pop("superseded", False)]
        detected_count -= before_supersede - len(regions)

        # The NOTES paragraphs, each read as one region rather than left to
        # leak into neighbouring clusters as fragments. Same accounting as the
        # angled pass, so the state invariant below still balances.
        #
        # Publishing the paragraph is only half of it: the detector has
        # already broken the same prose into dozens of word-sized boxes, and
        # the ones carrying a number — "R15", "2", "647.8", a standard's
        # "500Y" — read as perfectly good engineering values on their own and
        # were each ballooned. One sheet's two note blocks produced forty
        # balloons that way. Nothing inside a paragraph is a dimension, so
        # every region the block covers is dropped in favour of the block.
        report(
            stage="notes",
            message="Finding and reading drawing notes",
            percent=98,
            completed=0,
            total=5,
            operation_label="Drawing note OCR",
            candidate_count=0,
        )

        def report_notes_progress(**progress: Any) -> None:
            report(
                stage="notes",
                message=str(progress.get("label") or "Reading drawing notes"),
                percent=98,
                completed=int(progress.get("completed") or 0),
                total=int(progress.get("total") or 0),
                operation_label="Drawing note OCR",
                candidate_count=int(progress.get("candidate_count") or 0),
            )

        notes_regions = self._notes_regions(
            context_image,
            debug_dump=debug_dump,
            debug_dump_force=debug_dump_force,
            progress_callback=report_notes_progress,
        )
        if scan_scope is not None:
            notes_regions = [
                region
                for region in notes_regions
                if bbox_intersects_scope(region["bbox"], scan_scope)
            ]
        # Notes are read from the unmasked page, so boilerplate outside the
        # drawing border (a hazardous-substances notice down the margin)
        # would come back as a note balloon though its strip is masked.
        notes_regions = [
            region
            for region in notes_regions
            if _inside_border(region["bbox"], layout.border)
        ]
        page_area = float(image.width) * float(image.height)
        for notes_region in notes_regions:
            before_notes = len(regions)
            # A block that has somehow grown over a quarter of the sheet is
            # not a paragraph, and deleting every balloon under it would be
            # far worse than the fragments it was meant to replace. Publish
            # it, but let it suppress nothing.
            covers = (
                notes_region["bbox"]["width"] * notes_region["bbox"]["height"]
            )
            if page_area > 0 and covers <= NOTES_MAX_PAGE_FRACTION * page_area:
                regions = [
                    region
                    for region in regions
                    if not _centre_inside(region["bbox"], notes_region["bbox"])
                ]
                # Prose the recogniser gave up on is still prose. Offering a
                # garbled half-line of a note for review is the same clutter
                # as ballooning it, and there is no value behind it to find.
                before_review = len(review_candidates)
                review_candidates = [
                    candidate
                    for candidate in review_candidates
                    if not _centre_inside(
                        candidate["bbox"], notes_region["bbox"]
                    )
                ]
                detected_count -= before_review - len(review_candidates)
            detected_count -= before_notes - len(regions)
            if scan_scope is None or bbox_center_in_scope(
                notes_region["bbox"],
                scan_scope,
            ):
                regions.append(notes_region)
                detected_count += 1

        # Feature control frames. The detector finds text, so a frame reached
        # this point as its tolerance compartment alone — "0.3", ballooned as
        # a linear dimension — plus a review box over the rest of it that no
        # OCR could read. The frames are found from their rules and read
        # structurally; everything the scan produced inside one gives way to
        # it. Same accounting as the notes blocks above.
        frame_regions: list[dict[str, Any]] = []
        if read_frames:
            report(
                stage="gdt",
                message="Reading feature control frames",
                percent=99,
                completed=detected_count,
                total=detected_count,
                candidate_count=len(regions),
                operation_label="Feature control frames",
            )

            def report_gdt_progress(**progress: Any) -> None:
                report(
                    stage="gdt",
                    message=str(
                        progress.get("label")
                        or "Reading feature control frames"
                    ),
                    percent=99,
                    completed=int(progress.get("completed") or 0),
                    total=int(progress.get("total") or 0),
                    candidate_count=int(progress.get("candidate_count") or 0),
                    operation_label="Feature control frames",
                )

            # Not filtered by existing balloons: a frame contains the balloon
            # an earlier scan put on its tolerance, and only the client knows
            # whether that balloon is untouched enough for the frame to take
            # it over (scanCandidates.frameUpgradeTarget).
            frame_regions = [
                region
                for region in self._frame_regions(
                    context_image,
                    progress_callback=report_gdt_progress,
                )
                if _inside_border(region["bbox"], layout.border)
                and (
                    scan_scope is None
                    or bbox_intersects_scope(region["bbox"], scan_scope)
                )
            ]
            report(
                stage="gdt",
                message=f"Prepared {len(frame_regions)} feature control frames",
                percent=99,
                completed=1,
                total=1,
                candidate_count=len(frame_regions),
                operation_label="Feature control frames",
            )
        if frame_regions:
            from gdt_pipeline import drop_frames_inside_text

            frame_regions = drop_frames_inside_text(
                frame_regions,
                [outcome["bbox"] for outcome in candidate_outcomes if outcome.get("bbox")],
            )
        if frame_regions:
            from gdt_pipeline import absorb_frames, attach_adjacent_text

            # Words printed against a frame ("OUTWARDS" under a profile frame)
            # carry no number, so the value filters excluded them and they
            # went nowhere. They are kept with the frame they annotate.
            attach_adjacent_text(
                frame_regions,
                [
                    (str(outcome.get("text") or ""), outcome["bbox"])
                    for outcome in candidate_outcomes
                    if outcome.get("text") and outcome.get("bbox")
                ],
            )
            regions, review_candidates, delta = absorb_frames(
                regions, review_candidates, frame_regions
            )
            detected_count += delta
            if scan_scope is not None:
                before_scope_filter = len(regions)
                regions = [
                    region
                    for region in regions
                    if bbox_center_in_scope(region["bbox"], scan_scope)
                ]
                detected_count -= before_scope_filter - len(regions)

        # Two detection passes can resolve the same callout and both survive to
        # publication, which puts a second balloon exactly on top of the first:
        # on a real sheet "Ø30-0.2" came out twice with an identical box. The
        # section route has always deduped its regions; this route did not.
        # detected_count drops with them so the state invariant still balances.
        before_dedupe = len(regions)
        report(
            stage="deduplicating",
            message=f"Removing duplicate values from {before_dedupe} results",
            percent=99,
            completed=0,
            total=before_dedupe,
            operation_label="Final duplicate removal",
            candidate_count=before_dedupe,
        )
        regions = dedupe_regions(regions)
        detected_count -= before_dedupe - len(regions)
        # The detector boxes lines, not callouts: a limit pair "4.15" over
        # "3.97" and a value over its "MAX" are each one requirement.
        from page_scan import drop_cross_direction_fragments, group_stacked_values

        regions, absorbed = group_stacked_values(
            regions,
            [
                (str(outcome.get("text") or ""), outcome["bbox"])
                for outcome in candidate_outcomes
                if outcome.get("state") == "excluded" and outcome.get("bbox")
            ],
        )
        detected_count -= absorbed
        regions, review_candidates, crossed = drop_cross_direction_fragments(
            regions, review_candidates
        )
        detected_count -= crossed
        for region in regions:
            if region.get("grouped"):
                feature = classify_feature(
                    str(region.get("text") or ""),
                    symbols=region.get("symbols_detected") if isinstance(region.get("symbols_detected"), dict) else None,
                )
                region["category"] = feature.category
                region["subtype"] = feature.subtype
                region["label"] = feature.label
        report(
            stage="deduplicating",
            message=f"Prepared {len(regions)} unique results",
            percent=99,
            completed=before_dedupe,
            total=before_dedupe,
            operation_label="Final duplicate removal",
            candidate_count=len(regions),
        )

        final_counts = _final_scan_counts(
            regions,
            review_candidates,
            candidate_outcomes,
        )
        detected_count = final_counts["detected_count"]
        recognized_count = final_counts["recognized_count"]
        eligible_count = final_counts["eligible_count"]
        excluded_count = final_counts["excluded_count"]
        review_count = final_counts["review_count"]
        unread_count = final_counts["unread_count"]

        report(
            stage="finalizing",
            message=(
                f"Prepared {eligible_count} balloons from {detected_count} "
                f"detected: {excluded_count} excluded, {review_count} review"
            ),
            percent=99,
            completed=detected_count,
            total=detected_count,
            candidate_count=eligible_count,
            operation_label=f"{scan_label.title()} scan complete",
            overlay=layout.overlay(
                scope_kind=scan_scope_kind,
                panel_states=panel_states,
                candidates=filtered_overlay_candidates,
            ),
        )
        return {
            "count": eligible_count,
            "coordinate_space": "page",
            "detected_count": detected_count,
            "recognized_count": recognized_count,
            "eligible_count": eligible_count,
            "excluded_count": excluded_count,
            "review_count": review_count,
            "unread_count": unread_count,
            "duplicates_removed": duplicates_removed,
            "skipped_existing_count": skipped_existing_count,
            "filter_rule_counts": dict(sorted(filter_rule_counts.items())),
            "regions": regions,
            "review_candidates": review_candidates,
            "candidate_outcomes": candidate_outcomes,
        }

    def _complete_angle_regions(
        self, image: Image.Image, regions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Re-read angle regions whose box clipped the trailing minute/second marks.

        Detection frequently undershoots the *end* of a left-to-right angle, so
        ``32°20'40"`` reads as just ``32°``. Expanding the crop in the reading
        direction — clipped so it cannot reach a neighbouring dimension — and
        re-OCRing recovers the full value. Strictly safe: only angle-typed
        regions are touched, and the wider read is accepted only when it parses
        as a richer DMS angle, so a correct read (or any non-angle) is untouched.
        """
        from angle_utils import parse_dms

        iw, ih = image.size
        for r in regions:
            if r.get("type") != "angle":
                continue
            old = (r.get("text") or "").strip()
            if parse_dms(old) and "'" in old and '"' in old:
                continue  # already a complete DMS angle
            b = r["bbox"]
            bx, by, bw, bh = b["x"], b["y"], b["width"], b["height"]

            # Don't let rightward growth reach a vertically-overlapping neighbour.
            right_limit = float(iw)
            for o in regions:
                if o is r:
                    continue
                ob = o["bbox"]
                oy0, oy1 = ob["y"], ob["y"] + ob["height"]
                if ob["x"] >= bx + bw and not (oy1 < by or oy0 > by + bh):
                    right_limit = min(right_limit, ob["x"] - 8)

            x0 = max(0, int(bx))
            x1 = int(min(bx + bw + max(bw, 50.0), right_limit, iw))
            y0 = max(0, int(by - 6))
            y1 = min(ih, int(by + bh + 8))
            if x1 - x0 < bw + 8:
                continue  # no room to grow

            res = self.recognize(image.crop((x0, y0, x1, y1)))
            new = (res.get("text") or "").strip()
            new_dms = parse_dms(new)
            if not new_dms:
                continue
            old_digits = sum(c.isdigit() for c in old)
            if sum(c.isdigit() for c in new_dms) <= old_digits:
                continue  # not richer than what we already have

            r["text"] = new_dms
            r["confidence"] = res.get("confidence", r.get("confidence", 0.0))
            tb = res.get("text_bbox")
            if tb:
                r["bbox"] = {
                    "x": round(x0 + tb["x"], 1),
                    "y": round(y0 + tb["y"], 1),
                    "width": round(tb["width"], 1),
                    "height": round(tb["height"], 1),
                }
        return regions

    def recognize(
        self,
        image: Image.Image,
        image_bytes: bytes | None = None,
        *,
        debug_dump: bool = False,
        debug_dump_force: bool = False,
        compute_text_bbox: bool = True,
        max_paddle_predictions: int | None = None,
        allow_prefix_ocr: bool = True,
        read_lines: bool = False,
    ) -> dict[str, Any]:
        pipeline_started = perf_counter()
        paddle_timings: list[dict[str, Any]] = []
        # DEBUG_DUMP=1 on server, or ?debug_dump=1 per request.
        enabled = should_dump(request_override=debug_dump)
        force = dump_force() or debug_dump_force
        key_bytes = image_bytes if image_bytes is not None else image.tobytes()
        dumper = StepDumper.from_bytes(key_bytes, enabled=enabled, force=force)

        padded = pad_image(image)
        prep = upscale_min_edge(padded)
        # The crop decides which way it reads, not the crop plus its 36px
        # border: padding a 33x50 quarter-turn "10" gives 105x122, which the
        # ratio test calls horizontal, so the authoritative read was taken
        # with the text on its side and published "01" over a preliminary
        # "10". ``vertical`` below has always asked the crop, so the two
        # answers openly disagreed.
        oriented = primary_oriented(prep, aspect_source=image)
        vertical = is_vertical_dimension(image)

        dumper.stage(
            "00_meta",
            {
                "debug_dump": enabled,
                "debug_dump_force": force,
                "debug_dump_per_request": debug_dump,
                "image_size": list(image.size),
                "vertical": vertical,
                "dump_dir": str(dumper.dir) if enabled else None,
                "already_done": dumper.already_done,
                "skip_reason": dumper.skip_reason,
            },
        )
        dumper.image("input", image)
        dumper.image("padded", padded)
        dumper.image("upscaled", prep)
        dumper.image("oriented", oriented)
        # Recomputing every OCR variant purely to dump it is pure overhead on the
        # hot path (recognize_paddle already built them); only do it when dumping.
        if dumper.active:
            for vname, variant in prepare_ocr_variants(image):
                dumper.image(f"variant_{vname}", variant)

        raw_text, confidence, words, agreement, corrected = self.recognize_paddle(
            oriented,
            dumper=dumper,
            timings=paddle_timings,
            max_predictions=max_paddle_predictions,
        )

        symbols, symbol_debug = detect_symbols(prep)
        symbols_before_merge = symbols_to_dict(symbols)

        # Reuse any explicit symbol information already present in the main
        # OCR result before deciding whether a dedicated prefix pass is useful.
        main_text_hints = detect_prefix_from_ocr_text(raw_text)
        symbols = merge_symbol_scores(symbols, main_text_hints)

        compact_raw = "".join(raw_text.split())
        ambiguous_leading = bool(
            len(compact_raw) > 1
            and compact_raw[0] in {"O", "0", "Q", "©", "¢", "C"}
        )
        borderline_phi = bool(
            PREFIX_RECHECK_PHI_SCORE
            <= float(symbols_before_merge["diameter_score"])
            < 0.32
        )
        reusable_symbol_hints = any(
            (
                symbols.diameter,
                symbols.plus_minus,
                symbols.degree,
                symbols.radius,
            )
        )

        # High-confidence plain values do not need a second Paddle prediction.
        # Keep the prefix pass for uncertain or symbol-ambiguous cases.
        prefix_ocr_used = bool(
            allow_prefix_ocr
            and raw_text.strip()
            and not reusable_symbol_hints
            and (
                confidence <= EARLY_ACCEPT_CONFIDENCE
                or ambiguous_leading
                or borderline_phi
            )
        )

        if not allow_prefix_ocr:
            prefix_ocr_reason = "disabled_by_scan_profile"
        elif not raw_text.strip():
            prefix_ocr_reason = "empty_main_result"
        elif reusable_symbol_hints:
            prefix_ocr_reason = "reused_main_or_visual_symbol"
        elif confidence <= EARLY_ACCEPT_CONFIDENCE:
            prefix_ocr_reason = "main_confidence_not_above_95"
        elif ambiguous_leading:
            prefix_ocr_reason = "ambiguous_leading_character"
        elif borderline_phi:
            prefix_ocr_reason = "borderline_phi_score"
        else:
            prefix_ocr_reason = "high_confidence_main_result"

        prefix_text = ""
        prefix_conf = 0.0
        prefix_words: list[dict[str, Any]] = []

        # Prefix images are constructed only for an OCR pass or an active dump.
        if prefix_ocr_used or dumper.active:
            zones = split_symbol_zones(
                oriented,
                from_vertical_rotated=vertical,
            )
            prefix_img = enlarge_zone(zones["prefix"], 3.5)
            prefix_clahe = clahe_rgb(prefix_img)

            if dumper.active:
                zone_layout = (
                    "right ~28% of oriented image "
                    "(-90° rot; Ø was at bottom of vertical)"
                    if vertical
                    else "left ~28% of crop (horizontal reading start)"
                )
                body_layout = (
                    "left ~72% of oriented image "
                    "(digits above Ø in original vertical)"
                    if vertical
                    else "right ~72% of crop (main numbers)"
                )
                dumper.image(
                    "zone_prefix",
                    zones["prefix"],
                    summary={
                        "layout": zone_layout,
                        "purpose": "Ø / R / leading ± detection",
                    },
                )
                dumper.image(
                    "zone_body",
                    zones["body"],
                    summary={
                        "layout": body_layout,
                        "purpose": "nominal value + tolerance digits",
                    },
                )
                dumper.image("prefix_enlarged", prefix_img)
                dumper.image("prefix_clahe", prefix_clahe)

            if prefix_ocr_used:
                prefix_text, prefix_conf, prefix_words = self._run_paddle(
                    prefix_clahe,
                    det=False,
                    timing_label="prefix",
                    timings=paddle_timings,
                )

        dedicated_prefix_hints = detect_prefix_from_ocr_text(prefix_text)
        symbols = merge_symbol_scores(symbols, dedicated_prefix_hints)

        dumper.stage(
            "symbol_vision",
            {
                **symbol_debug,
                "prefix_ocr": prefix_text,
                "prefix_confidence": prefix_conf,
                "prefix_ocr_used": prefix_ocr_used,
                "prefix_ocr_reason": prefix_ocr_reason,
                "main_text_hints": symbols_to_dict(main_text_hints),
                "prefix_hints": symbols_to_dict(dedicated_prefix_hints),
                "symbols_before_merge": symbols_before_merge,
                "symbols_merged": symbols_to_dict(symbols),
            },
        )

        compose_input = {
            "raw_ocr": raw_text,
            "prefix_ocr": prefix_text,
            "symbols": symbols_to_dict(symbols),
            "vertical": vertical,
        }
        dumper.stage("compose_input", compose_input)

        composed = compose_engineering_dimension(
            raw_text, prep, symbols, prefix_ocr=prefix_text
        )
        text = composed.text
        engine = "paddleocr+compose" if composed.applied else "paddleocr"

        # A drawn box around a callout printed in two rows: the flat read
        # orders a vertical callout's lines by which way it was turned
        # ("(KEY WAY)※10..."), and flattens a pair stacked inside a line
        # ("+0.1" over "0" as "+0¹"). Read line by line instead.
        annotated = None
        if read_lines:
            from callout_lines import read_callout_lines
            from page_value_filters import split_annotated_value

            # The drawn pixels, only turned: the page scan reads its crops at
            # the drawing's resolution, and the same callout must read the same
            # way in both. A horizontal box is upright; a vertical one may
            # read either way.
            lines = read_callout_lines(
                self, primary_oriented(image), upright=not vertical, max_lines=None
            )
            if lines is not None:
                text = lines["text"]
                confidence = min(confidence, lines["confidence"])
                engine = "paddleocr+lines"
            dumper.stage("callout_lines", lines or {})
            # The page scan's split: a value printed with words ("※10 +0.1/0
            # (#4422キー溝) (KEY WAY)") keeps its text whole, says which part
            # is the value, and is labelled by that value.
            annotated = split_annotated_value(text, lines["texts"] if lines else ())

        # Dual-unit (inch [mm]) cross-check: the bracket is a redundant ×25.4
        # encoding of the primary, so it validates — and, when a digit was
        # misread, repairs — the read against the ratio a human would use. A
        # no-op unless the text actually carries a numeric [bracket] pair.
        from dual_unit import repair_dual

        dual = repair_dual(text)
        if dual.status == "repaired":
            text = dual.text
            engine = f"{engine}+dual" if "+" in engine else "paddleocr+dual"
        dumper.stage(
            "dual_unit",
            {
                "status": dual.status,
                "text": dual.text,
                "direction": dual.direction,
                "expected_mm": dual.expected_mm,
                "edits": dual.edits,
            },
        )

        dumper.stage(
            "compose_output",
            {
                "text": composed.text,
                "kind": composed.kind,
                "applied": composed.applied,
            },
        )

        needs_review = bool(
            text.strip()
            and (confidence < 0.9 or agreement < 0.6 or corrected)
            and dual.status != "consistent"
        ) or dual.needs_review or dual.corrected

        text_bbox: dict[str, float] | None = None
        text_bbox_source: str | None = None

        if compute_text_bbox and text.strip():
            text_bbox = self._text_bbox_from_main_words(
                words,
                image=image,
                prep=prep,
                oriented=oriented,
                vertical=vertical,
            )

            if text_bbox is not None:
                text_bbox_source = "main_words"
            else:
                # Preserve the old detection path for unusual results without
                # usable word coordinates. Only these cases pay for another
                # full Paddle prediction.
                text_bbox = self._detect_text_bbox(
                    image,
                    timings=paddle_timings,
                )
                if text_bbox is not None:
                    text_bbox_source = "fallback_paddle"

        if text_bbox:
            dumper.stage(
                "text_bbox",
                {
                    "source": text_bbox_source,
                    **text_bbox,
                },
            )

        timings_ms = {
            # Pipeline time intentionally excludes debug-dump file writing.
            "pipeline_total": round(
                (perf_counter() - pipeline_started) * 1000,
                2,
            ),
            "paddle_total": round(
                sum(float(item["elapsed_ms"])
                    for item in paddle_timings),
                2,
            ),
            "paddle_pass_count": len(paddle_timings),
            "paddle_passes": paddle_timings,
        }

        dumper.stage("timings_ms", timings_ms)

        result: dict[str, Any] = {
            "text": text,
            "raw_ocr": raw_text,
            "confidence": confidence,
            "agreement": agreement,
            "needs_review": needs_review,
            "text_bbox": text_bbox,
            "text_bbox_source": text_bbox_source,
            "type": composed.kind,
            "engine": engine,
            "orientation": "vertical" if vertical else "horizontal",
            "rotation": 0,
            "words": words,
            "compose_steps": composed.applied,
            "symbols_detected": symbols_to_dict(symbols),
            "prefix_ocr": prefix_text,
            "prefix_ocr_used": prefix_ocr_used,
            "ocr_profile": (
                "single_pass"
                if max_paddle_predictions == 1 and not allow_prefix_ocr
                else "accuracy"
            ),
            "timings_ms": timings_ms,
        }

        # GD&T rule engine (feature_rules / feature_dictionary): assign the
        # feature category, subtype and the suggested balloon label. Without
        # this a region reaches the UI with no category and the frontend falls
        # back to its text-only classifier, losing every rule that reads the
        # detected symbols.
        feature = classify_feature(
            annotated.bare if annotated is not None else text, symbols=symbols_to_dict(symbols)
        )
        result["category"] = feature.category
        result["subtype"] = feature.subtype
        result["label"] = feature.label
        if annotated is not None:
            result.update(annotated.fields())

        dump_path = dumper.finalize(result)
        result["debug_dump"] = {
            **dump_status(),
            "active": dumper.active,
            "skipped_reason": dumper.skip_reason,
            "dir": dump_path,
        }
        if dump_path:
            result["debug_dump_dir"] = dump_path
        return result


_pipeline: OcrPipeline | None = None


def get_pipeline() -> OcrPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = OcrPipeline()
        _pipeline.load(load_runtime_config().ocr_model_instances)
    return _pipeline

