"""EXPERIMENT: a vision language model reads what the callout detector boxed.

With ``OCR_VLM_READ_ENABLED=1`` and an API key, a detector scan sends each
value crop to the model in place of the PaddleOCR line recogniser and its
stacked-tolerance and line-by-line re-reads, and re-reads each feature control
frame the frame finder located. Detection, the value gate, labels, notes and
the frame finder are untouched. Off (the default), nothing here runs.

Any OpenAI-compatible chat endpoint works; the defaults are Groq's:

    OCR_VLM_READ_ENABLED=1
    OCR_VLM_API_KEY=...            (or GROQ_API_KEY)
    OCR_VLM_MODEL=qwen/qwen3.8-27b
    OCR_VLM_BASE_URL=https://api.groq.com/openai/v1
    OCR_VLM_CONCURRENCY=8          requests in flight at once
    OCR_VLM_EXTRA_BODY={"reasoning_effort": "none"}   extra request fields
    OCR_VLM_AUTOSTART=gcp          start and use our Google Cloud server
                                   (``gcp_vlm.py``); replaces MODEL and BASE_URL

Crops of the drawing leave the machine for that endpoint.

``scripts/serve_qwen.sh`` (a Linux GPU server) and
``scripts/colab_qwen_server.ipynb`` (Colab) serve a Qwen model and print these
settings for it: no rate limit, and no third party's API.

``scripts/gdt_finetune_server.sh`` fine-tunes a smaller Qwen on frames,
with data from ``scripts/gdt_vlm_harvest.py`` and ``scripts/gdt_vlm_data.py``.

``reference_vlm.py`` (reference tables, its own switch
``OCR_VLM_REFERENCE_ENABLED``) reads with this module's endpoint settings and
``_ask``; it is not part of the experiment and must be moved onto its own
client before this file goes.

To remove the experiment: delete this file, ``test_vlm_reader.py``,
``scripts/run_vlm_eval.py``, ``scripts/vlm_eval_report.py``,
``scripts/serve_qwen.sh``, ``scripts/colab_qwen_server.ipynb`` and the
``scripts/gdt_vlm_*`` and ``scripts/gdt_finetune_server.sh`` files, and the
lines marked "VLM experiment" in ``yolo_scan.py``.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from PIL import Image

import gcp_vlm
import gdt_registry as reg

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "qwen/qwen3.8-27b"

# A model reports no confidence. A read it gives plainly is taken as sure; one
# it marked with "?" for a character it could not make out goes to review.
SURE_READ = 0.9
UNSURE_READ = 0.4

# Callout crops are tens of pixels tall, far below what a vision model's image
# patches resolve. The short side is scaled up to this, the long side capped.
MIN_SHORT_SIDE = 96
# A frame's symbols are a few dozen pixels across; at 96 px the model sees a
# whole ◎ or ⌖ as about two image tokens. Frames are few per page, so they
# are shown larger.
FRAME_MIN_SHORT_SIDE = 256
MAX_LONG_SIDE = 1280
PAD = 12

ATTEMPTS = 4
TIMEOUT_SECONDS = 60

VALUE_PROMPT = """\
The image is one callout cropped from an engineering drawing. Transcribe \
exactly what is printed in it, as one line of plain text.

- Reply with the transcription only: no explanation, no quotes.
- Keep the symbols as printed: Ø, R, M, °, ±, ×, ※, brackets and parentheses. \
Keep the decimal mark as printed, comma or point.
- Two deviations stacked beside a value are written upper/lower after it: \
"Ø5.27 +0.01/0", "39 +0.5/-0.2". Two stacked limits are written "66.16/65.41".
- Text on several lines is joined top to bottom with single spaces.
- Leave out dimension lines, arrowheads, leader lines, and pieces of \
neighbouring callouts cut off by the image's edge.
- A character you cannot make out is written "?".
- If nothing is printed (blank paper, or only drawn lines), reply NONE."""

TWO_WAYS_PROMPT = (
    "The two images are the same callout; one of them is upside down. "
    "Read the one that is the right way up.\n\n" + VALUE_PROMPT
)

_CHARACTERISTICS = ", ".join(s.id for s in reg.FRAME_CHARACTERISTICS)

FRAME_PROMPT = f"""\
The image is a GD&T feature control frame from an engineering drawing: a row \
of ruled cells, or two rows stacked (a composite frame). Read each row left \
to right and reply with JSON only, in this shape:

{{"rows": [{{"characteristic": "position", "diameter": true, "tolerance": "0.05", \
"modifiers": ["M"], "datums": ["A", "B(M)", "C"]}}]}}

- characteristic: the symbol in the first cell, one of: {_CHARACTERISTICS}. \
(position is a circle with a cross through it; concentricity two circles; \
flatness a parallelogram; cylindricity a circle between two slanted lines; \
circular_runout one arrow; total_runout two arrows; profile_of_a_line an open \
arc; profile_of_a_surface a closed half circle; symmetry three stacked bars.)
- diameter: whether a Ø stands before the tolerance value.
- tolerance: the number exactly as printed, trailing zeros kept.
- modifiers: the circled letters after the tolerance value, as plain letters \
(M, L, P, F, T, U, S), in order. Empty if none.
- datums: one entry per datum cell, in order; a circled letter after a datum \
goes in parentheses. Empty if none.
- A field you cannot make out is null.
- If the image is not a feature control frame, reply {{"rows": []}}."""

# The circled letters a frame carries, by the letter in the ring.
_RING = {"M": "Ⓜ", "L": "Ⓛ", "P": "Ⓟ", "F": "Ⓕ", "T": "Ⓣ", "U": "Ⓤ", "S": "Ⓢ"}


@dataclass(frozen=True)
class VlmConfig:
    """One model on one OpenAI-compatible endpoint."""

    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    concurrency: int = 8
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    @property
    def engine(self) -> str:
        return f"vlm:{self.model}"


class VlmError(RuntimeError):
    """The endpoint gave no usable reply."""


# Set by the evaluation script to run one model after another; the app reads
# the environment.
_override: VlmConfig | None = None
_calls: list[dict[str, Any]] = []
_calls_lock = threading.Lock()


def use(config: VlmConfig | None) -> None:
    """Read with ``config`` from now on; ``None`` goes back to the environment."""

    global _override
    _override = config


def current() -> VlmConfig | None:
    """The model to read with, or ``None`` when the experiment is off."""

    if _override is not None:
        return _override
    if os.environ.get("OCR_VLM_READ_ENABLED", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    key = os.environ.get("OCR_VLM_API_KEY", "").strip() or os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        logger.warning("OCR_VLM_READ_ENABLED is set but no OCR_VLM_API_KEY; reading with PaddleOCR")
        return None
    return configured_endpoint(key)


def configured_endpoint(key: str) -> VlmConfig | None:
    """The endpoint the environment names, or ``None`` when it is the Google
    Cloud server and that could not be started."""

    model = os.environ.get("OCR_VLM_MODEL", "").strip() or DEFAULT_MODEL
    base_url = (os.environ.get("OCR_VLM_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")
    if gcp_vlm.enabled():
        started = gcp_vlm.endpoint()
        if started is None:
            return None
        base_url, model = started
    return VlmConfig(
        api_key=key,
        model=model,
        base_url=base_url,
        concurrency=int(os.environ.get("OCR_VLM_CONCURRENCY", "").strip() or 8),
        extra_body=json.loads(os.environ.get("OCR_VLM_EXTRA_BODY", "").strip() or "{}"),
    )


def enabled() -> bool:
    return current() is not None


def is_vlm_read(read: Mapping[str, Any]) -> bool:
    """Whether the model, not the fallback recogniser, produced ``read``."""

    return str(read.get("engine") or "").startswith("vlm:")


def take_calls() -> list[dict[str, Any]]:
    """Every request since the last call here: seconds, tokens, whether it
    succeeded. For the evaluation's speed numbers."""

    with _calls_lock:
        taken = list(_calls)
        _calls.clear()
    return taken


def model_image(image: Image.Image, min_short_side: int = MIN_SHORT_SIDE) -> Image.Image:
    """``image`` as the model sees it: scaled up to a legible size, with a
    white border so glyphs at the crop's edge are not at the image's edge.
    Fine-tuning (``scripts/gdt_vlm_finetune.py``) trains on this too."""

    image = image.convert("RGB")
    scale = max(min_short_side / max(min(image.size), 1), 1.0)
    scale = min(scale, MAX_LONG_SIDE / max(image.size))
    if abs(scale - 1.0) > 0.05:
        image = image.resize(
            (max(round(image.width * scale), 1), max(round(image.height * scale), 1)), Image.LANCZOS
        )
    padded = Image.new("RGB", (image.width + 2 * PAD, image.height + 2 * PAD), "white")
    padded.paste(image, (PAD, PAD))
    return padded


def _data_url(image: Image.Image, min_short_side: int = MIN_SHORT_SIDE) -> str:
    buffer = io.BytesIO()
    model_image(image, min_short_side).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _ask(
    config: VlmConfig,
    prompt: str,
    images: Sequence[Image.Image],
    *,
    max_tokens: int,
    min_short_side: int = MIN_SHORT_SIDE,
) -> str:
    """The model's reply to ``prompt`` about ``images``."""

    body = {
        "model": config.model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *({"type": "image_url", "image_url": {"url": _data_url(i, min_short_side)}} for i in images),
                ],
            }
        ],
        **config.extra_body,
    }
    request = urllib.request.Request(
        f"{config.base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            # Some gateways turn away urllib's default agent.
            "User-Agent": "ocr-vlm-reader/1",
        },
    )
    started = time.perf_counter()
    record: dict[str, Any] = {"ok": False, "attempts": 0}
    try:
        for attempt in range(ATTEMPTS):
            record["attempts"] = attempt + 1
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                    payload = json.loads(response.read())
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                # Rate limits and server faults pass; anything else will not.
                if error.code not in (429, 500, 502, 503, 504) or attempt == ATTEMPTS - 1:
                    raise VlmError(f"{config.model}: HTTP {error.code}: {detail}") from error
                wait = float(error.headers.get("retry-after") or 0) or 2.0**attempt
                time.sleep(min(wait, 30.0))
            # URLError, a timeout, or a connection the server dropped.
            except OSError as error:
                if attempt == ATTEMPTS - 1:
                    raise VlmError(f"{config.model}: {error}") from error
                time.sleep(2.0**attempt)
        usage = payload.get("usage") or {}
        record.update(
            ok=True,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        text = str(payload["choices"][0]["message"].get("content") or "")
        # A reasoning model may print its thinking ahead of the answer.
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    finally:
        record["seconds"] = time.perf_counter() - started
        with _calls_lock:
            _calls.append(record)


def _value_text(reply: str) -> str:
    """The transcription in a reply: its first line, without wrapping quotes."""

    line = next((part.strip() for part in reply.splitlines() if part.strip()), "")
    line = line.strip("`\"' ")
    return "" if line.upper() in {"NONE", "NONE."} else line


def read_values(
    pipeline: Any, crops: Sequence[Image.Image], settled: Sequence[bool]
) -> list[dict[str, Any]]:
    """One read per crop, shaped like ``OcrPipeline._recognize_page_batch``'s.

    ``settled`` says whether each crop is known to be the right way up; one
    that is not is shown to the model both ways. A crop the endpoint failed
    on is read by ``pipeline``'s own recogniser, so a rate limit costs
    accuracy on that crop and not the scan.
    """
    from dimension_compose import compose_engineering_dimension
    from page_scan import PAGE_SCAN_RECOGNITION_BATCH_SIZE
    from symbol_vision import detect_prefix_from_ocr_text, symbols_to_dict

    config = current()
    assert config is not None

    def read(item: tuple[Image.Image, bool]) -> dict[str, Any] | None:
        crop, is_settled = item
        try:
            if is_settled:
                reply = _ask(config, VALUE_PROMPT, [crop], max_tokens=120)
            else:
                reply = _ask(config, TWO_WAYS_PROMPT, [crop, crop.rotate(180)], max_tokens=120)
        except VlmError as error:
            logger.warning("VLM value read failed: %s", error)
            return None
        text = _value_text(reply)
        hints = detect_prefix_from_ocr_text(text)
        return {
            "text": text,
            "raw_ocr": reply,
            "confidence": UNSURE_READ if "?" in text else SURE_READ,
            "agreement": 1.0 if text else 0.0,
            # Only the kind of value is taken from the composer; the text
            # stays as the model read it.
            "type": compose_engineering_dimension(text, crop, hints).kind,
            "engine": config.engine,
            "symbols_detected": symbols_to_dict(hints),
        }

    with ThreadPoolExecutor(max_workers=max(1, min(config.concurrency, len(crops) or 1))) as pool:
        reads = list(pool.map(read, zip(crops, settled)))
    failed = [index for index, result in enumerate(reads) if result is None]
    if failed:
        fallback = pipeline._recognize_page_batch(
            [crops[index] for index in failed], batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE
        )
        for index, result in zip(failed, fallback):
            reads[index] = result
    return reads  # type: ignore[return-value]


def _json_object(reply: str) -> dict[str, Any]:
    """The JSON object in a reply, whatever prose or fence surrounds it."""

    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        parsed = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def read_frame(image: Image.Image) -> list[dict[str, Any]]:
    """The rows of the feature control frame in ``image``, as the model's
    fields, or ``[]`` when it read none. Raises ``VlmError`` on a failed call."""

    config = current()
    assert config is not None
    reply = _ask(config, FRAME_PROMPT, [image], max_tokens=400, min_short_side=FRAME_MIN_SHORT_SIDE)
    rows = _json_object(reply).get("rows")
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict)]


def _circled(letters: str) -> str:
    return "".join(_RING.get(letter, letter) for letter in letters.upper())


def row_text(row: Mapping[str, Any]) -> str:
    """One row as a balloon shows a frame: ``⌖ Ø0.3 Ⓜ A B``. A field the
    model could not read is ``?``, as in ``gdt_pipeline.frame_text``."""

    symbol = reg.find(str(row.get("characteristic") or ""))
    parts = [symbol.unicode if symbol is not None and symbol.unicode else "?"]
    tolerance = str(row.get("tolerance") or "").strip() or "?"
    parts.append(("Ø" if row.get("diameter") else "") + tolerance)
    parts.extend(_circled(str(m)) for m in row.get("modifiers") or [] if m)
    for datum in row.get("datums") or []:
        match = re.fullmatch(r"\s*([A-Za-z-]+)\s*(?:\(\s*([A-Za-z])\s*\))?\s*", str(datum or ""))
        if match is not None:
            parts.append(match.group(1).upper() + _circled(match.group(2) or ""))
    return " ".join(parts)


def _row_read(row: Mapping[str, Any]) -> bool:
    """Whether the model read both things a frame cannot do without."""

    return reg.find(str(row.get("characteristic") or "")) is not None and bool(
        re.fullmatch(r"\d*[.,]?\d+", str(row.get("tolerance") or "").strip())
    )


# The page shown around a frame's box, in frame heights: its outer rule is on
# the box's edge and the model reads it better with paper around it.
FRAME_MARGIN = 0.25


def frame_crop(image: Image.Image, region: Mapping[str, Any], scale: float = 1.0) -> Image.Image:
    """The part of ``image`` the model is shown for one frame region, turned
    to read left to right. ``scripts/gdt_vlm_harvest.py`` saves these crops
    for fine-tuning, so training sees exactly what a scan sends."""

    box = region["bbox"]
    vertical = region.get("orientation") == "vertical"
    margin = FRAME_MARGIN * float(box["width"] if vertical else box["height"])
    crop = image.crop(
        (
            max(int((box["x"] - margin) * scale), 0),
            max(int((box["y"] - margin) * scale), 0),
            min(int((box["x"] + box["width"] + margin) * scale) + 1, image.width),
            min(int((box["y"] + box["height"] + margin) * scale) + 1, image.height),
        )
    )
    # Turned to read left to right: -90 reads up the page, 90 down it.
    if region.get("rotation"):
        crop = crop.rotate(int(region["rotation"]), expand=True)
    return crop


def read_frames(image: Image.Image, frames: Sequence[dict[str, Any]], scale: float = 1.0) -> None:
    """Re-read each frame region in place. ``frames`` are the finder's scan
    regions; their boxes times ``scale`` are in ``image`` pixels.

    A frame the model does not read as one (no rows, an unreadable symbol or
    tolerance, a failed call) keeps the template matcher's read.
    """
    config = current()
    assert config is not None

    def read(region: dict[str, Any]) -> None:
        try:
            rows = read_frame(frame_crop(image, region, scale))
        except VlmError as error:
            logger.warning("VLM frame read failed: %s", error)
            return
        if not rows or not all(_row_read(row) for row in rows):
            return
        name = reg.get(str(rows[0]["characteristic"])).name
        region.update(
            text=" / ".join(row_text(row) for row in rows),
            subtype=name,
            label=f"GD&T {name}" if len(rows) == 1 else "GD&T Composite",
            confidence=SURE_READ,
            needs_review=False,
            review_reason="",
            engine=f"gdt+{config.engine}",
        )
        region.setdefault("gdt", {})["vlm_rows"] = rows

    with ThreadPoolExecutor(max_workers=max(1, min(config.concurrency, len(frames) or 1))) as pool:
        list(pool.map(read, frames))
