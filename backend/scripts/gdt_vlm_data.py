#!/usr/bin/env python3
"""
EXPERIMENT: training data for fine-tuning the VLM on feature control frames.

Builds a dataset folder of frame crops and the JSON reply ``vlm_reader``'s
FRAME_PROMPT asks for:

    python scripts/gdt_vlm_data.py build --out DATA --synthetic 20000 \\
        --real "Model file runs/gdt_frames_real"

    DATA/images/*.png
    DATA/train.jsonl          synthetic frames + checked real frames (repeated)
    DATA/val.jsonl            held-out synthetic frames, for the training loss
    DATA/test_synthetic.jsonl synthetic frames drawn with another seed
    DATA/test_real.jsonl      checked real frames from drawings never trained on

Each line is {"image": "images/....png", "target": {"rows": [...]}, "source": ...}.

Two sources:

* Synthetic frames: every characteristic drawn from the project's own
  templates (``gdt_templates``), text in several fonts, circled modifiers,
  datum modifiers, composite frames, leader lines and cut-off neighbouring
  text in the margin, scan damage, coloured ink, and boxes that look like
  frames but are not (basic dimensions, datum feature letters, table rows).
  Cropped with the same margin ``vlm_reader.frame_crop`` uses.
* Real frames that ``scripts/gdt_vlm_harvest.py`` cut from drawings and a
  person checked in ``labels.csv``. Split by drawing, so the test set holds
  drawings the model never saw.

``preview`` writes a sheet of synthetic samples to look at:

    python scripts/gdt_vlm_data.py preview --out /tmp/gdt_preview --count 60

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

import gdt_registry as reg  # noqa: E402
import gdt_templates as tpl  # noqa: E402
from benchmarks.gdt_synthetic import degrade  # noqa: E402
from vlm_reader import FRAME_MARGIN  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

CHARACTERISTICS = [s.id for s in reg.FRAME_CHARACTERISTICS]
FORM = {"straightness", "flatness", "circularity", "cylindricity"}
PROFILE = {"profile_of_a_line", "profile_of_a_surface"}
# How often a Ø opens the tolerance, by characteristic.
DIAMETER_RATE = {
    "position": 0.65,
    "concentricity": 0.7,
    "perpendicularity": 0.15,
    "parallelism": 0.15,
    "angularity": 0.1,
    "straightness": 0.15,
}
TOLERANCE_MODIFIERS = [
    ([], 55), (["M"], 20), (["L"], 5), (["P"], 4), (["F"], 3), (["T"], 2),
    (["U"], 3), (["S"], 2), (["M", "T"], 1), (["U", "M"], 1),
]
TOLERANCES = [
    0.002, 0.003, 0.005, 0.008, 0.01, 0.012, 0.015, 0.02, 0.025, 0.03, 0.04,
    0.05, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2,
]
DATUM_LETTERS = "ABCDEFGHJK"
INKS = [((0, 0, 0), 80), ((60, 60, 60), 6), ((0, 0, 170), 6), ((170, 0, 0), 5), ((0, 120, 0), 3)]
NEIGHBOUR_TEXT = ["4X Ø6.6", "2X", "Ø12 H7", "6X M8", "R5", "THRU", "25", "Ø8.5 ±0.1", "CF", "SEE NOTE 3"]


def _weighted(rng: random.Random, table: list[tuple[Any, int]]) -> Any:
    return rng.choices([v for v, _ in table], weights=[w for _, w in table])[0]


# frame_crop turns a frame by the finder's rotation, which for a vertical
# frame can be the wrong way round (90 for 270): the crop reaches the model
# upside down, and now and then still on its side.
TURNS = [(0, 90), (180, 6), (90, 2), (270, 2)]


def turned(image: Image.Image, rng: random.Random, table: list[tuple[int, int]] = TURNS) -> Image.Image:
    turn = _weighted(rng, table)
    return image.rotate(turn, expand=True, fillcolor="white") if turn else image


# ── Fonts ────────────────────────────────────────────────────────────────────


def find_fonts(extra: Path | None = None) -> list[str]:
    """TrueType fonts on this machine that print digits and capitals, plus
    any in ``extra``. Hershey (OpenCV's stroke font) is always used too."""
    roots = [Path("/usr/share/fonts"), Path("/System/Library/Fonts"), Path("/Library/Fonts")]
    try:
        import matplotlib

        roots.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except ImportError:
        pass
    if extra:
        roots.insert(0, extra)
    wanted = re.compile(
        r"(dejavu|liberation|arial|helvetica|osifont|isocp|iso|gost|romans|simplex|courier|"
        r"mono|sans|noto ?sans|ubuntu|roboto|verdana|tahoma|stix)",
        re.I,
    )
    unwanted = re.compile(r"(comic|emoji|symbol|math|braille|bold ?oblique|cjk|arabic|hebrew|thai|devanagari)", re.I)
    found = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc"} and wanted.search(path.name) and not unwanted.search(path.name):
                if _prints_labels(path):
                    found.append(str(path))
    return sorted(set(found))


def _prints_labels(path: Path) -> bool:
    """Whether the font has every character a frame prints: one missing them
    draws its empty-box glyph, which would teach the model boxes for digits."""
    try:
        font = ImageFont.truetype(str(path), 32)
    except Exception:  # noqa: BLE001 - a font PIL cannot open is skipped
        return False

    def ink(text: str) -> bytes:
        image = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(image).text((8, 8), text, font=font, fill=0)
        return image.tobytes()

    missing = ink("\U0010FFFD")
    drawn = {ink(c) for c in "0123456789.,ABCDEFGHJKMØ"}
    return missing not in drawn and len(drawn) == 24


class Pen:
    """One frame's lettering: a TrueType font or OpenCV's Hershey stroke font."""

    def __init__(self, rng: random.Random, fonts: list[str], height: int) -> None:
        self.height = height  # cap height in pixels
        self.font = None
        if fonts and rng.random() < 0.75:
            path = rng.choice(fonts)
            probe = ImageFont.truetype(path, 100)
            box = probe.getbbox("0")
            size = max(6, round(100 * height / max(box[3] - box[1], 1)))
            self.font = ImageFont.truetype(path, size)
        else:
            self.hershey = rng.choice(
                [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]
            )
            self.thickness = max(1, round(height / rng.uniform(7, 12)))
            (_, th), _ = cv2.getTextSize("0", self.hershey, 1.0, self.thickness)
            self.scale = height / max(th, 1)

    def width(self, text: str) -> int:
        if self.font is not None:
            box = self.font.getbbox(text)
            return box[2] - box[0]
        (tw, _), _ = cv2.getTextSize(text, self.hershey, self.scale, self.thickness)
        return tw

    def draw(self, canvas: np.ndarray, text: str, x: int, centre_y: int) -> None:
        """``text`` with its cap height centred on ``centre_y``, from ``x``."""
        if self.font is not None:
            image = Image.fromarray(canvas)
            box = self.font.getbbox(text)
            cap = self.font.getbbox("0")
            top = centre_y - (cap[3] - cap[1]) // 2 - cap[1]
            ImageDraw.Draw(image).text((x - box[0], top), text, font=self.font, fill=0)
            canvas[:] = np.asarray(image)
        else:
            cv2.putText(canvas, text, (x, centre_y + self.height // 2), self.hershey, self.scale, 0, self.thickness, cv2.LINE_AA)


def _stamp(canvas: np.ndarray, name: str, x: int, y: int, size: int, stroke: int | None) -> None:
    glyph = tpl.render(name, size, stroke=stroke)
    h, w = glyph.shape
    if x < 0 or y < 0 or y + h > canvas.shape[0] or x + w > canvas.shape[1]:
        return
    canvas[y : y + h, x : x + w] = np.minimum(canvas[y : y + h, x : x + w], 255 - glyph)


# ── What a frame says ────────────────────────────────────────────────────────


def _tolerance(rng: random.Random, smaller_than: float | None = None) -> str:
    if rng.random() < 0.1:
        # Inch drawings: ".005", ".010".
        return "." + rng.choice(["001", "002", "003", "005", "010", "015", "02", "03", "05", "1"])
    choices = [t for t in TOLERANCES if smaller_than is None or t < smaller_than] or [0.002]
    value = rng.choice(choices)
    least = len(f"{value:g}".split(".")[1]) if "." in f"{value:g}" else 0
    text = f"{value:.{rng.randint(least, max(least, 3))}f}" if rng.random() < 0.35 else f"{value:g}"
    if rng.random() < 0.06:
        text = text.replace(".", ",")
    return text


def _datums(rng: random.Random, characteristic: str) -> list[str]:
    if characteristic in FORM:
        return []
    if characteristic in PROFILE and rng.random() < 0.4:
        return []
    count = _weighted(rng, [(1, 40), (2, 30), (3, 30)])
    if count == 1 and rng.random() < 0.08:
        first, second = rng.sample(DATUM_LETTERS[:5], 2)
        return [f"{first}-{second}"]
    letters = list("ABC"[:count]) if rng.random() < 0.5 else rng.sample(DATUM_LETTERS, count)
    out = []
    for letter in letters:
        modifier = _weighted(rng, [("", 85), ("M", 12), ("L", 3)])
        out.append(f"{letter}({modifier})" if modifier else letter)
    return out


def random_rows(rng: random.Random) -> list[dict[str, Any]]:
    """One or two frame rows, as FRAME_PROMPT's JSON."""
    characteristic = rng.choice(CHARACTERISTICS)
    row = {
        "characteristic": characteristic,
        "diameter": rng.random() < DIAMETER_RATE.get(characteristic, 0.0),
        "tolerance": _tolerance(rng),
        "modifiers": list(_weighted(rng, TOLERANCE_MODIFIERS)),
        "datums": _datums(rng, characteristic),
    }
    if characteristic not in PROFILE and "U" in row["modifiers"]:
        row["modifiers"].remove("U")
    rows = [row]
    if rng.random() < 0.15:
        if characteristic in {"position", "profile_of_a_surface", "profile_of_a_line"} and rng.random() < 0.6:
            # Composite: one symbol, a tighter lower row with fewer datums.
            lower = dict(row, tolerance=_tolerance(rng, _as_float(row["tolerance"])), datums=row["datums"][: rng.randint(0, len(row["datums"]))])
            rows.append(lower)
        else:
            other = rng.choice(CHARACTERISTICS)
            rows.append(
                {
                    "characteristic": other,
                    "diameter": rng.random() < DIAMETER_RATE.get(other, 0.0),
                    "tolerance": _tolerance(rng),
                    "modifiers": [],
                    "datums": _datums(rng, other),
                }
            )
    return rows


def _as_float(text: str) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return 1.0


# ── Drawing a frame ──────────────────────────────────────────────────────────


def _draw_rows(
    canvas: np.ndarray, rng: random.Random, rows: list[dict[str, Any]], x: int, y: int, h: int, pen: Pen
) -> tuple[int, int, int, int]:
    """Draw the rows stacked from (x, y); returns the frame's box."""
    line = max(1, round(h * rng.uniform(0.015, 0.06)))
    glyph = max(10, round(h * rng.uniform(0.45, 0.78)))
    stroke = rng.choice([None, None, max(1, glyph // 12), max(1, glyph // 7)])
    pad = max(2, round(h * rng.uniform(0.12, 0.22)))
    symbol_cell = round(h * rng.uniform(0.95, 2.0))
    composite = len(rows) == 2 and rows[0]["characteristic"] == rows[1]["characteristic"]
    right = x
    for index, row in enumerate(rows):
        top = y + index * h
        widths = [symbol_cell]
        tol = pad + (glyph + pad // 2 if row["diameter"] else 0) + pen.width(row["tolerance"])
        tol += sum(glyph + pad // 2 for _ in row["modifiers"]) + pad
        widths.append(max(tol, round(h * rng.uniform(1.3, 3.0))))
        for datum in row["datums"]:
            letters = re.sub(r"\(.\)", "", datum)
            extra = glyph + pad // 2 if "(" in datum else 0
            widths.append(max(round(h * rng.uniform(0.85, 1.5)), pen.width(letters) + extra + 2 * pad))
        total = sum(widths)
        # The outer rectangle, without the symbol cell's own left edge drawn twice.
        cv2.rectangle(canvas, (x, top), (x + total, top + h), 0, line)
        cursor = x + widths[0]
        if not (composite and index == 1):
            # A composite's symbol is centred on both rows.
            cy = y + h if composite else top + h // 2
            _stamp(canvas, _template_for(rng, row["characteristic"]), x + (widths[0] - glyph) // 2, cy - glyph // 2, glyph, stroke)
        else:
            # The lower row of a composite shares the symbol cell: erase the rule between.
            cv2.line(canvas, (x + line, top), (x + widths[0] - line, top), 255, line)
        cv2.line(canvas, (cursor, top), (cursor, top + h), 0, line)
        tx = cursor + pad
        if row["diameter"]:
            if pen.font is not None and rng.random() < 0.4:
                pen.draw(canvas, "Ø", tx, top + h // 2)
                tx += pen.width("Ø") + pad // 3
            else:
                _stamp(canvas, "diameter", tx, top + (h - glyph) // 2, glyph, stroke)
                tx += glyph + pad // 3
        pen.draw(canvas, row["tolerance"], tx, top + h // 2)
        tx += pen.width(row["tolerance"]) + pad // 2
        for modifier in row["modifiers"]:
            _stamp(canvas, f"circled_{modifier}", tx, top + (h - glyph) // 2, glyph, None)
            tx += glyph + pad // 2
        cursor += widths[1]
        for datum, width in zip(row["datums"], widths[2:]):
            cv2.line(canvas, (cursor, top), (cursor, top + h), 0, line)
            letters = re.sub(r"\(.\)", "", datum)
            dx = cursor + pad
            pen.draw(canvas, letters, dx, top + h // 2)
            match = re.search(r"\((.)\)", datum)
            if match:
                _stamp(canvas, f"circled_{match.group(1)}", dx + pen.width(letters) + pad // 2, top + (h - glyph) // 2, glyph, None)
            cursor += width
        right = max(right, x + total)
    return x, y, right - x, h * len(rows)


MAX_FRAME_WIDTH = 16  # frame heights; a font whose glyphs are wider is redrawn


def _template_for(rng: random.Random, characteristic: str) -> str:
    if characteristic == "concentricity" and rng.random() < 0.4:
        return "concentricity_thin"
    return reg.get(characteristic).template or characteristic


def _not_a_frame(canvas: np.ndarray, rng: random.Random, x: int, y: int, h: int, pen: Pen) -> tuple[int, int, int, int]:
    """Something a frame finder mistakes for a frame."""
    line = max(1, round(h * rng.uniform(0.025, 0.06)))
    kind = rng.choice(["basic", "datum", "table"])
    if kind == "basic":
        text = rng.choice(["25", "12.5", "Ø40", "R8", "30°", "100", "7.62", "2X 45°"])
        w = pen.width(text) + 2 * max(3, h // 5)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), 0, line)
        pen.draw(canvas, text, x + max(3, h // 5), y + h // 2)
        return x, y, w, h
    if kind == "datum":
        cv2.rectangle(canvas, (x, y), (x + h, y + h), 0, line)
        letter = rng.choice(DATUM_LETTERS)
        pen.draw(canvas, letter, x + (h - pen.width(letter)) // 2, y + h // 2)
        cv2.line(canvas, (x + h // 2, y + h), (x + h // 2, y + 2 * h), 0, line)
        return x, y, h, h
    cells = rng.sample(["REV", "A", "DATE", "12.05.21", "SCALE", "1:1", "SHEET", "1/2", "MATL", "EN8"], rng.randint(2, 3))
    cursor = x
    for text in cells:
        w = pen.width(text) + 2 * max(3, h // 5)
        cv2.rectangle(canvas, (cursor, y), (cursor + w, y + h), 0, line)
        pen.draw(canvas, text, cursor + max(3, h // 5), y + h // 2)
        cursor += w
    return x, y, cursor - x, h


def _clutter(canvas: np.ndarray, rng: random.Random, box: tuple[int, int, int, int], pen: Pen) -> None:
    """What sits around a frame on a sheet: leaders, geometry, neighbours' text."""
    x, y, w, h = box
    line = max(1, round(pen.height * 0.08))
    if rng.random() < 0.6:
        # A leader leaving one side of the frame.
        side = rng.choice(["left", "right", "top", "bottom"])
        if side == "left":
            start = (x, y + h // 2)
            end = (max(0, x - rng.randint(h, 3 * h)), start[1] + rng.randint(-h, h))
        elif side == "right":
            start = (x + w, y + h // 2)
            end = (min(canvas.shape[1] - 1, x + w + rng.randint(h, 3 * h)), start[1] + rng.randint(-h, h))
        elif side == "top":
            start = (x + rng.randint(0, w), y)
            end = (start[0] + rng.randint(-h, h), max(0, y - rng.randint(h, 3 * h)))
        else:
            start = (x + rng.randint(0, w), y + h)
            end = (start[0] + rng.randint(-h, h), min(canvas.shape[0] - 1, y + h + rng.randint(h, 3 * h)))
        cv2.line(canvas, start, end, 0, line)
    for _ in range(rng.randint(0, 3)):
        # Part geometry passing nearby.
        p = (rng.randint(0, canvas.shape[1]), rng.randint(0, canvas.shape[0]))
        q = (rng.randint(0, canvas.shape[1]), rng.randint(0, canvas.shape[0]))
        # Drawings route geometry around a frame, not through it.
        through = any(
            x - 2 < p[0] + (q[0] - p[0]) * t / 40 < x + w + 2 and y - 2 < p[1] + (q[1] - p[1]) * t / 40 < y + h + 2
            for t in range(41)
        )
        if not through:
            cv2.line(canvas, p, q, 0, line)
    if rng.random() < 0.35:
        # A note above or below, of which the crop keeps a sliver.
        text = rng.choice(NEIGHBOUR_TEXT)
        gap = round(pen.height * rng.uniform(0.3, 0.9))
        ty = y - gap - pen.height // 2 if rng.random() < 0.6 else y + h + gap + pen.height // 2
        pen.draw(canvas, text, x + rng.randint(0, max(1, w // 3)), ty)


def synth_example(rng: random.Random, fonts: list[str]) -> tuple[Image.Image, dict[str, Any]]:
    """One crop, as ``vlm_reader.frame_crop`` would cut it, and its reply."""
    h = rng.randint(22, 96)
    pen = Pen(rng, fonts, max(7, round(h * rng.uniform(0.28, 0.65))))
    negative = rng.random() < 0.06
    rows = [] if negative else random_rows(rng)
    border = 3 * h
    canvas = np.full((len(rows or [0]) * h + 2 * border, 40 * h + 2 * border), 255, np.uint8)
    if negative:
        box = _not_a_frame(canvas, rng, border, border, h, pen)
    else:
        box = _draw_rows(canvas, rng, rows, border, border, h, pen)
        if box[2] > MAX_FRAME_WIDTH * h:
            return synth_example(rng, fonts)
    _clutter(canvas, rng, box, pen)
    x, y, w, bh = box
    # The finder's box is a few pixels off the frame's rules, each side its own way.
    margin = [FRAME_MARGIN * h + rng.uniform(-0.12, 0.15) * h for _ in range(4)]
    crop = canvas[
        max(0, round(y - margin[1])) : round(y + bh + margin[3]) + 1,
        max(0, round(x - margin[0])) : round(x + w + margin[2]) + 1,
    ]
    image = Image.fromarray(crop)
    if rng.random() < 0.7:
        image = degrade(
            image,
            blur=rng.choice([0, 0, 0, 3]),
            noise=rng.choice([0.0, 0.0, 6.0, 12.0, 22.0]),
            skew_deg=rng.uniform(-1.2, 1.2) if rng.random() < 0.25 else 0.0,
            scale=rng.uniform(0.45, 1.0) if rng.random() < 0.5 else 1.0,
            jpeg_quality=rng.choice([None, None, 40, 60, 85]),
            seed=rng.randint(0, 2**31),
        )
    gray = np.asarray(image.convert("L"), np.float32)[..., None] / 255.0
    ink = np.array(_weighted(rng, INKS), np.float32)
    rgb = gray * 255.0 + (1.0 - gray) * ink
    return turned(Image.fromarray(rgb.clip(0, 255).astype(np.uint8)), rng), {"rows": rows}


# A real frame's copies: upright mostly, the rest turned the ways frame_crop
# can get it wrong.
REAL_TURNS = [(0, 60), (180, 24), (90, 8), (270, 8)]


def real_variant(image: Image.Image, rng: random.Random) -> Image.Image:
    """Another look at a checked real crop: the finder's box off by a little,
    a poorer scan of it, and maybe turned. The label is unchanged."""
    image = image.convert("RGB")
    w, h = image.size
    # The crop's margin, a few percent of the frame height in or out on each side.
    edges = [round(rng.uniform(-0.06, 0.1) * h) for _ in range(4)]
    pad = round(0.1 * h) + 1
    image = ImageOps.expand(image, border=pad, fill="white").crop(
        (pad - edges[0], pad - edges[1], pad + w + edges[2], pad + h + edges[3])
    )
    if rng.random() < 0.7:
        colour = rng.random() < 0.3
        damaged = degrade(
            image,
            blur=rng.choice([0, 0, 3]),
            noise=rng.choice([0.0, 4.0, 10.0, 18.0]),
            skew_deg=rng.uniform(-2.0, 2.0) if rng.random() < 0.4 else 0.0,
            scale=rng.uniform(0.4, 1.0) if rng.random() < 0.5 else rng.uniform(1.0, 1.6),
            jpeg_quality=rng.choice([None, 35, 60, 85]),
            seed=rng.randint(0, 2**31),
        )
        # degrade works in gray; a coloured drawing keeps its look the rest of the time.
        image = image.resize(damaged.size) if colour else damaged.convert("RGB")
    if rng.random() < 0.25:
        # A grey scan background, as the photographed drawings have.
        gray = np.asarray(image, np.float32)
        image = Image.fromarray((gray * rng.uniform(0.7, 0.9)).clip(0, 255).astype(np.uint8))
    return turned(image, rng, REAL_TURNS)


# ── Labels a person writes for real frames ───────────────────────────────────

_RING_LETTER = {"Ⓜ": "M", "Ⓛ": "L", "Ⓟ": "P", "Ⓕ": "F", "Ⓣ": "T", "Ⓤ": "U", "Ⓢ": "S"}
_SYMBOLS: dict[str, str] = {}
for _s in reg.FRAME_CHARACTERISTICS:
    _SYMBOLS[_s.id] = _s.id
    if _s.unicode:
        _SYMBOLS[_s.unicode] = _s.id
_SYMBOLS.update({"⊥": "perpendicularity", "//": "parallelism"})


def parse_label(text: str) -> dict[str, Any]:
    """A label in the balloon's own form, ``⌖ Ø0.05 Ⓜ A BⓂ C``, as the JSON
    reply. Rows of a composite are joined with " / ". The symbol may be its
    glyph or its registry id (``position``); a circled letter may be written
    ``(M)``. Raises ValueError on anything it cannot place."""
    text = text.strip()
    if text.upper() in {"", "NONE", "NOT A FRAME", "X"}:
        return {"rows": []}
    rows = []
    for part in text.split(" / "):
        for glyph, letter in _RING_LETTER.items():
            part = part.replace(glyph, f"({letter})")
        tokens = re.findall(r"\([A-Z]\)|[^\s()]+", part)
        if not tokens or tokens[0] not in _SYMBOLS:
            raise ValueError(f"unknown characteristic in {part!r}")
        row: dict[str, Any] = {"characteristic": _SYMBOLS[tokens[0]], "diameter": False, "tolerance": None, "modifiers": [], "datums": []}
        rest = tokens[1:]
        if not rest:
            raise ValueError(f"no tolerance in {part!r}")
        match = re.fullmatch(r"(Ø|⌀)?(\d*[.,]?\d+)", rest[0])
        if not match:
            raise ValueError(f"tolerance {rest[0]!r} in {part!r}")
        row["diameter"] = bool(match.group(1))
        row["tolerance"] = match.group(2)
        for token in rest[1:]:
            ring = re.fullmatch(r"\(([A-Z])\)", token)
            if ring and not row["datums"]:
                row["modifiers"].append(ring.group(1))
            elif ring:
                row["datums"][-1] += f"({ring.group(1)})"
            elif re.fullmatch(r"[A-Z](-[A-Z])?", token):
                row["datums"].append(token)
            else:
                raise ValueError(f"cannot place {token!r} in {part!r}")
        rows.append(row)
    return {"rows": rows}


def target_json(target: dict[str, Any]) -> str:
    """The reply the model is trained to give."""
    return json.dumps(target, ensure_ascii=False)


# ── Building the dataset ─────────────────────────────────────────────────────


def _held_out(drawing: str, fraction: float) -> bool:
    return int(hashlib.md5(drawing.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def _real_examples(real: Path, images: Path, fraction: float) -> tuple[list[dict], list[dict], int]:
    train, test, skipped = [], [], 0
    for labels in sorted(real.rglob("labels.csv")):
        with labels.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                verdict = (row.get("checked") or "").strip().lower()
                if verdict in {"x", "no", "n", "not a frame"}:
                    target = {"rows": []}
                elif verdict in {"1", "y", "yes", "ok"}:
                    try:
                        target = parse_label(row["truth"])
                    except ValueError as error:
                        print(f"  skipped {labels.parent.name}/{row['image']}: {error}")
                        skipped += 1
                        continue
                else:
                    continue
                source = labels.parent / row["image"]
                name = f"real_{labels.parent.name}_{Path(row['image']).stem}.png".replace(" ", "_")
                shutil.copyfile(source, images / name)
                example = {"image": f"images/{name}", "target": target, "source": f"real:{row['drawing']}"}
                (test if _held_out(row["drawing"], fraction) else train).append(example)
    return train, test, skipped


def _write(path: Path, examples: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def build(args: argparse.Namespace) -> None:
    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    fonts = find_fonts(Path(args.fonts) if args.fonts else None)
    print(f"{len(fonts)} fonts: {', '.join(Path(f).stem for f in fonts[:12])}{' ...' if len(fonts) > 12 else ''}")

    def synthetic(count: int, seed: int, prefix: str) -> list[dict]:
        rng = random.Random(seed)
        examples = []
        for index in range(count):
            image, target = synth_example(rng, fonts)
            name = f"{prefix}_{index:06d}.png"
            image.save(images / name)
            examples.append({"image": f"images/{name}", "target": target, "source": "synthetic"})
            if (index + 1) % 2000 == 0:
                print(f"  {prefix}: {index + 1}/{count}", flush=True)
        return examples

    train = synthetic(args.synthetic, args.seed, "syn")
    val_count = max(50, round(args.synthetic * 0.02))
    val, train = train[:val_count], train[val_count:]
    test_synthetic = synthetic(args.test_synthetic, args.seed + 1_000_003, "syntest")

    real_train, real_test, skipped = [], [], 0
    for real in args.real or []:
        got_train, got_test, got_skipped = _real_examples(Path(real), images, args.test_drawings)
        real_train += got_train
        real_test += got_test
        skipped += got_skipped
    # Few real frames against thousands drawn: each is seen several times, as
    # itself once and then as differently damaged and turned copies.
    rng = random.Random(args.seed + 7)
    for example in real_train:
        train.append(example)
        source = Image.open(out / example["image"])
        stem = Path(example["image"]).stem
        for copy in range(args.real_repeat - 1):
            name = f"{stem}_v{copy:02d}.png"
            real_variant(source, rng).save(images / name)
            train.append({**example, "image": f"images/{name}"})
    random.Random(args.seed).shuffle(train)

    _write(out / "train.jsonl", train)
    _write(out / "val.jsonl", val)
    _write(out / "test_synthetic.jsonl", test_synthetic)
    _write(out / "test_real.jsonl", real_test)
    held = sorted({e["source"] for e in real_test})
    print(
        f"train {len(train)} ({len(real_train)} real x{args.real_repeat}), val {len(val)}, "
        f"test_synthetic {len(test_synthetic)}, test_real {len(real_test)} from {len(held)} drawings"
        + (f", {skipped} labels skipped" if skipped else "")
    )
    if not real_test:
        print("  no real test frames: check frames in labels.csv, or the model is only measured on drawn ones")


def preview(args: argparse.Namespace) -> None:
    """A page of synthetic crops with their replies, to look at by eye."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    fonts = find_fonts(Path(args.fonts) if args.fonts else None)
    cells = []
    for index in range(args.count):
        image, target = synth_example(rng, fonts)
        image.save(out / f"{index:03d}.png")
        cells.append(f'<figure><img src="{index:03d}.png"><figcaption>{target_json(target)}</figcaption></figure>')
    (out / "index.html").write_text(
        "<meta charset=utf-8><style>body{font:12px sans-serif}figure{display:inline-block;margin:8px;"
        "vertical-align:top;max-width:480px}img{max-width:480px;border:1px solid #ccc}</style>" + "".join(cells),
        encoding="utf-8",
    )
    print(f"open {out / 'index.html'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the dataset folder")
    b.add_argument("--out", required=True)
    b.add_argument("--synthetic", type=int, default=20000, help="drawn training frames")
    b.add_argument("--test-synthetic", type=int, default=500)
    b.add_argument("--real", action="append", help="folder of harvested drawings with labels.csv (repeatable)")
    b.add_argument("--real-repeat", type=int, default=20, help="times each checked real frame is trained on (all but the first as varied copies)")
    b.add_argument("--test-drawings", type=float, default=0.25, help="share of real drawings held out for test")
    b.add_argument("--fonts", help="extra folder of .ttf/.otf fonts (e.g. osifont, ISOCPEUR)")
    b.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("preview", help="a page of synthetic samples")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--fonts")
    p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"build": build, "preview": preview}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
