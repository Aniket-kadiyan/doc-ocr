"""Every stage of a detector scan, written to disk when ``DEBUG_DUMP=1``.

One folder per scan, ``backend/debug_output/scan-<time>-<id>/``, through the
same :class:`debug_dump.StepDumper` as the single-crop dumps: numbered files
in pipeline order and a ``steps.json`` index. Each stage is an overlay of its
boxes on the image it ran on (``NN_<stage>.png``) and the boxes themselves
(``NN_<stage>.json``). Off, every call is a no-op.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

from PIL import Image, ImageDraw

from debug_dump import StepDumper, dump_enabled

# Outline colour per state; anything else is drawn blue.
COLOURS = {
    "eligible": (0, 160, 0),
    "review": (230, 120, 0),
    "excluded": (150, 150, 150),
    "frame": (200, 0, 200),
    "dropped": (220, 0, 0),
}
DEFAULT_COLOUR = (0, 90, 230)


def _xywh(box: Any) -> tuple[float, float, float, float]:
    if isinstance(box, Mapping):
        return float(box["x"]), float(box["y"]), float(box["width"]), float(box["height"])
    x, y, w, h = box
    return float(x), float(y), float(w), float(h)


class ScanDump:
    """The stages of one scan; inactive unless ``DEBUG_DUMP`` is on."""

    def __init__(self, label: str = "scan", root: Path | None = None) -> None:
        key = f"{label}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self._dumper = StepDumper(key, root=root, enabled=dump_enabled(), force=True)

    @property
    def active(self) -> bool:
        return self._dumper.active

    @property
    def directory(self) -> str | None:
        return str(self._dumper.dir) if self.active else None

    def image(self, name: str, image: Image.Image) -> None:
        if self.active:
            self._dumper.image(name, image)

    def boxes(
        self,
        name: str,
        image: Image.Image,
        items: Iterable[Mapping[str, Any]],
        *,
        data: Any = None,
    ) -> None:
        """``items`` drawn on ``image``: each has a ``bbox`` (dict or
        x, y, w, h), and optionally ``state`` (its colour) and ``text``."""
        if not self.active:
            return
        items = list(items)
        overlay = image.convert("RGB").copy()
        draw = ImageDraw.Draw(overlay)
        width = max(2, round(max(overlay.size) / 1500))
        for item in items:
            x, y, w, h = _xywh(item["bbox"])
            colour = COLOURS.get(str(item.get("state", "")), DEFAULT_COLOUR)
            draw.rectangle([x, y, x + w, y + h], outline=colour, width=width)
            label = str(item.get("label") or item.get("text") or "")[:40]
            if label:
                draw.text((x, max(0.0, y - 12)), label, fill=colour)
        self._dumper.image(name, overlay, summary={"boxes": len(items)})
        self._dumper.stage(name, data if data is not None else items)

    def stage(self, name: str, data: Any) -> None:
        if self.active:
            self._dumper.stage(name, data)

    def finalize(self, result: Mapping[str, Any] | None = None) -> str | None:
        if not self.active:
            return None
        return self._dumper.finalize(dict(result) if result is not None else None)


def detections(found: Iterable[Any], state: str = "") -> list[dict[str, Any]]:
    """Detector boxes as dump items, in the pixels of the boxes given."""
    return [
        {
            "bbox": d.bbox(),
            "state": state,
            "label": f"{d.class_name} {d.score:.2f}",
            "class": d.class_name,
            "score": round(float(d.score), 4),
            "angle": round(float(d.angle), 2),
        }
        for d in found
    ]


def outcomes(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Read candidates as dump items, coloured by eligible/review/excluded."""
    return [
        {
            **row,
            "label": f"{row.get('candidate_id', '')} {row.get('text', '')}",
        }
        for row in rows
    ]
