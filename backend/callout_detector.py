"""The trained callout detector: one YOLO-OBB pass over a whole page.

The model ships inside the application as ``models/callout_detector.bin``, an
AES-GCM sealed ONNX graph, so the release carries no ``.pt`` or ``.onnx`` file
that standard tooling opens. It is unsealed in memory and handed to
onnxruntime as bytes; nothing decrypted touches the disk. This deters lifting
the weights out of an installed copy. It is not DRM: the key is in this file.

``scripts/pack_callout_detector.py`` builds the sealed file from a trained
``best.onnx``.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image

from run_report import record_model_call

MODEL_PATH = Path(__file__).resolve().parent / "models" / "callout_detector.bin"
CLASS_NAMES = ("dimension", "gdt", "note")
INPUT_SIZE = 1280
# The training pages were rendered at 150 dpi. Thin strokes the model relies
# on blur away at the client's 108 dpi page: crankcase.pdf lost 12 of 43 boxes.
TRAINING_DPI = 150.0
# Ultralytics 8.4 predict defaults; detections match it box for box.
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
MAX_DETECTIONS = 300

_MAGIC = b"QTXD1"
_NONCE_BYTES = 12
_KEY_PARTS = (b"qtracx", b"callout", b"obb", b"8e1f4c")


def model_key() -> bytes:
    """The 256-bit sealing key shared with the packing script."""

    return hashlib.sha256(b"/".join(_KEY_PARTS)).digest()


def seal(model: bytes) -> bytes:
    """Encrypt a serialized ONNX graph into the shipped file format."""

    import os

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(_NONCE_BYTES)
    return _MAGIC + nonce + AESGCM(model_key()).encrypt(nonce, model, _MAGIC)


def unseal(blob: bytes) -> bytes:
    """Decrypt the shipped file back to ONNX bytes, in memory."""

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not blob.startswith(_MAGIC):
        raise ValueError("Not a sealed callout detector")
    body = blob[len(_MAGIC):]
    nonce, sealed = body[:_NONCE_BYTES], body[_NONCE_BYTES:]
    return AESGCM(model_key()).decrypt(nonce, sealed, _MAGIC)


@dataclass(frozen=True)
class Detection:
    """One oriented callout box in page pixels."""

    class_name: str
    score: float
    cx: float
    cy: float
    width: float  # along the text line, always >= height
    height: float
    angle: float  # degrees of the long side, in (-90, 90]

    def corners(self) -> list[tuple[float, float]]:
        """Top-left, top-right, bottom-right, bottom-left along the long side."""

        theta = math.radians(self.angle)
        ux, uy = math.cos(theta), math.sin(theta)
        vx, vy = -uy, ux
        hw, hh = self.width / 2.0, self.height / 2.0
        return [
            (self.cx + sx * hw * ux + sy * hh * vx, self.cy + sx * hw * uy + sy * hh * vy)
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]

    def bbox(self) -> dict[str, float]:
        xs, ys = zip(*self.corners())
        return {
            "x": round(min(xs), 1),
            "y": round(min(ys), 1),
            "width": round(max(xs) - min(xs), 1),
            "height": round(max(ys) - min(ys), 1),
        }

    def scaled(self, factor: float) -> "Detection":
        """The same box in an image ``factor`` times the size."""

        return Detection(
            class_name=self.class_name,
            score=self.score,
            cx=self.cx * factor,
            cy=self.cy * factor,
            width=self.width * factor,
            height=self.height * factor,
            angle=self.angle,
        )

    @property
    def upright(self) -> bool:
        return abs(self.angle) < 2.0

    def oriented_box(self) -> dict[str, float]:
        (tlx, tly), *_ = self.corners()
        return {
            "x": round(tlx, 1),
            "y": round(tly, 1),
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "rotation": round(self.angle, 1),
        }


_session: Any | None = None
_session_lock = threading.Lock()
_inference_lock = threading.Lock()


def available() -> bool:
    """Whether this install carries the detector and its runtime."""

    if not MODEL_PATH.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def ready() -> bool:
    """Report whether a model session loaded without probing the runtime."""
    return _session is not None


def warm() -> None:
    """Load the model now rather than on the first scan."""

    _get_session()


def _get_session() -> Any:
    global _session
    with _session_lock:
        if _session is None:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _session = ort.InferenceSession(
                unseal(MODEL_PATH.read_bytes()),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        return _session


def letterbox(rgb: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, float, float]:
    """Ultralytics' letterbox: scale to fit, centre on grey 114 padding."""

    height, width = rgb.shape[:2]
    gain = min(size / height, size / width)
    new_w, new_h = round(width * gain), round(height * gain)
    pad_x, pad_y = (size - new_w) / 2.0, (size - new_h) / 2.0
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, left = round(pad_y - 0.1), round(pad_x - 0.1)
    boxed = cv2.copyMakeBorder(
        resized,
        top,
        size - new_h - top,
        left,
        size - new_w - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return boxed, gain, float(left), float(top)


def _covariance(xywh: np.ndarray, angle: np.ndarray) -> tuple[np.ndarray, ...]:
    a, b = xywh[:, 2] ** 2 / 12.0, xywh[:, 3] ** 2 / 12.0
    cos, sin = np.cos(angle), np.sin(angle)
    return a * cos**2 + b * sin**2, a * sin**2 + b * cos**2, (a - b) * cos * sin


def _probiou_nms(xywh: np.ndarray, angle: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Ultralytics' rotated NMS: probabilistic IoU, suppressed by any better box."""

    order = np.argsort(-scores, kind="stable")
    xywh, angle = xywh[order].astype(np.float64), angle[order].astype(np.float64)
    eps = 1e-7
    a, b, c = _covariance(xywh, angle)
    x, y = xywh[:, 0], xywh[:, 1]
    a1, a2 = a[:, None], a[None, :]
    b1, b2 = b[:, None], b[None, :]
    c1, c2 = c[:, None], c[None, :]
    dx, dy = x[:, None] - x[None, :], y[:, None] - y[None, :]
    denom = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2
    t1 = ((a1 + a2) * dy**2 + (b1 + b2) * dx**2) / (denom + eps) * 0.25
    t2 = ((c1 + c2) * (-dx) * dy) / (denom + eps) * 0.5
    t3 = np.log(
        denom / (4 * np.sqrt(np.clip(a1 * b1 - c1**2, 0, None) * np.clip(a2 * b2 - c2**2, 0, None)) + eps) + eps
    ) * 0.5
    distance = np.clip(t1 + t2 + t3, eps, 100.0)
    ious = np.triu(1.0 - np.sqrt(1.0 - np.exp(-distance) + eps), k=1)
    return order[ious.max(axis=0) < threshold]


def decode(
    output: np.ndarray,
    *,
    gain: float,
    pad_x: float,
    pad_y: float,
    conf: float = CONF_THRESHOLD,
    iou: float = IOU_THRESHOLD,
) -> list[Detection]:
    """Turn the raw (1, 4 + classes + 1, anchors) head into page detections."""

    rows = output[0].T
    class_count = len(CLASS_NAMES)
    scores = rows[:, 4 : 4 + class_count]
    classes = scores.argmax(axis=1)
    best = scores.max(axis=1)
    keep = best > conf
    rows, classes, best = rows[keep], classes[keep], best[keep]

    regularized = []
    for row in rows:
        cx, cy, w, h = (float(v) for v in row[:4])
        angle = float(row[4 + class_count])
        if w < h:  # ultralytics regularize_rboxes
            w, h, angle = h, w, angle + math.pi / 2
        degrees = math.degrees(angle % math.pi)
        if degrees > 90.0:
            degrees -= 180.0
        regularized.append((cx, cy, w, h, degrees))

    detections: list[Detection] = []
    for class_index in range(class_count):
        members = np.flatnonzero(classes == class_index)
        if not members.size:
            continue
        for index in _probiou_nms(rows[members, :4], rows[members, 4 + class_count], best[members], iou):
            cx, cy, w, h, degrees = regularized[int(members[index])]
            detections.append(
                Detection(
                    class_name=CLASS_NAMES[class_index],
                    score=float(best[members[index]]),
                    cx=(cx - pad_x) / gain,
                    cy=(cy - pad_y) / gain,
                    width=w / gain,
                    height=h / gain,
                    angle=degrees,
                )
            )
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections[:MAX_DETECTIONS]


def detect(image: Image.Image) -> list[Detection]:
    """Every callout the model finds on one page image."""

    rgb = np.asarray(image.convert("RGB"))
    boxed, gain, pad_x, pad_y = letterbox(rgb)
    tensor = boxed.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    session = _get_session()
    # ONNX is a separate CPU resource, not a lease from the Paddle pool.
    # Allow one detector call at a time even with multiple scan workers.
    wait_started = perf_counter()
    started = None
    try:
        with _inference_lock:
            started = perf_counter()
            try:
                (output,) = session.run(None, {session.get_inputs()[0].name: tensor})
            finally:
                ended = perf_counter()
    finally:
        if started is not None:
            record_model_call(
                "callout_detector",
                model="YOLO OBB", device="CPU", started_at=started,
                waited_seconds=started - wait_started, active_seconds=ended - started,
            )
    return decode(output, gain=gain, pad_x=pad_x, pad_y=pad_y)


def render_pdf_page(pdf: bytes, page_index: int) -> Image.Image:
    """One PDF page at the resolution the detector was trained on."""

    from pdfium_runtime import open_pdf_page, render_pdf_page as render_page

    with open_pdf_page(pdf, page_index) as page:
        return render_page(page, scale=TRAINING_DPI / 72.0)


def render_pdf_region(
    pdf: bytes, page_index: int, box: tuple[float, float, float, float], scale: float
) -> Image.Image:
    """``box`` ``(x, y, w, h)`` of a page, in points from its top-left corner
    as rendered, at ``scale`` pixels per point."""

    from pdfium_runtime import open_pdf_page, render_pdf_page as render_page

    with open_pdf_page(pdf, page_index) as page:
        page_width, page_height = page.get_size()
        x, y, w, h = box
        crop = (x, page_height - (y + h), page_width - (x + w), y)
        return render_page(page, scale=scale, crop=crop)


def upright_crop(image: Image.Image, detection: Detection) -> Image.Image:
    """The box's text turned to run left to right (possibly upside down).

    Only the box's own neighbourhood is rotated, never the page. The crop is
    cut exactly to the box: the batch recogniser has no detector in front of
    it, and padding shrinks the text in its fixed line height.
    """

    reach = int(math.ceil(math.hypot(detection.width, detection.height) / 2.0)) + 2
    # The neighbourhood is cut onto white, so a box at the sheet's edge turns
    # with paper around it rather than with edge pixels smeared across it.
    left, top = int(detection.cx) - reach, int(detection.cy) - reach
    canvas = Image.new("RGB", (2 * reach + 1, 2 * reach + 1), "white")
    x0, y0 = max(left, 0), max(top, 0)
    x1 = min(left + 2 * reach + 1, image.width)
    y1 = min(top + 2 * reach + 1, image.height)
    canvas.paste(image.convert("RGB").crop((x0, y0, x1, y1)), (x0 - left, y0 - top))
    patch = np.asarray(canvas)
    centre = (detection.cx - left, detection.cy - top)
    matrix = cv2.getRotationMatrix2D(centre, detection.angle, 1.0)
    turned = cv2.warpAffine(
        patch,
        matrix,
        (patch.shape[1], patch.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderValue=(255, 255, 255),
    )
    crop = cv2.getRectSubPix(
        turned,
        (max(int(round(detection.width)), 1), max(int(round(detection.height)), 1)),
        centre,
    )
    return Image.fromarray(crop)


def point_vote(crop: Image.Image) -> int:
    """Which way up a turned crop's text is, from its decimal points.

    The OBB angle cannot tell a box turned 90 degrees from one turned 270, so
    about half of vertical crops come out upside down. A decimal point sits
    on its digits' baseline: upright, its bottom lines up with the digit's
    bottom; upside down, its top lines up with the digit's top. Each solid
    point beside a digit votes +1 (upright) or -1 (upside down); 0 means the
    crop has no point to go by.
    """

    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    darkest, lightest = np.percentile(gray, 1), np.percentile(gray, 99)
    if lightest - darkest < 40:
        return 0
    ink = (gray < lightest - 0.3 * (lightest - darkest)).astype(np.uint8)
    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    parts = [tuple(int(v) for v in stats[i]) for i in range(1, count)]
    # Digits: tall strokes, at least a quarter of the crop's height.
    digits = [p for p in parts if p[3] >= 0.25 * crop.height and p[3] > 0.8 * p[2]]
    vote = 0
    for x, y, w, h, area in parts:
        if min(w, h) < 2 or max(w, h) > 2.2 * min(w, h):
            continue
        # A degree sign is a ring raised to the top of its digits: upright it
        # would vote upside down. A point is solid.
        if min(w, h) >= 5 and area < 0.6 * w * h:
            continue
        centre_y = y + h / 2

        def gap(d: tuple[int, ...]) -> int:
            return min(abs(x - (d[0] + d[2])), abs(d[0] - (x + w)))

        beside = [
            d for d in digits
            if d[1] <= centre_y <= d[1] + d[3] and h <= 0.3 * d[3] and gap(d) <= 0.8 * d[3]
        ]
        if not beside:
            continue
        digit = min(beside, key=gap)
        to_bottom = abs((y + h) - (digit[1] + digit[3]))
        to_top = abs(y - digit[1])
        if min(to_bottom, to_top) <= 0.2 * digit[3]:
            vote += 1 if to_bottom < to_top else -1
    return vote
