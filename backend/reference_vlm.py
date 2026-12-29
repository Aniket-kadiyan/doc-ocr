"""Reference tables found, classified and read with a vision language model.

Behind ``OCR_VLM_REFERENCE_ENABLED``. Off (the default), ``/ocr/reference-points``
runs the PaddleOCR coordinate-table pass in :mod:`ocr_pipeline` exactly as before
and nothing here runs. On, a page goes through

    detect → classify → extract → validate

and the client links its own detections to the result (``src/lib/referenceLinks.ts``).

The division of labour was measured on 430011664806, a crimp-contact sheet whose
views print ``K±0.5``, ``A±0.3`` … and whose table gives K, A … per part number:

* The page-level question "which tables are here and of what kind" the model
  answered correctly; asked to transcribe the page, it invented columns A–Z and
  repeated one row until it ran out of tokens.
* Asked for a strip of rows by column name, it dropped column C and shifted
  every later value one column left (K read 7.5 where the sheet prints 21.0).
* Asked for one small region at a time it was exact: the header strip, all 18
  order numbers, every value group.
* It could not tell how many part rows a merged value cell spans. The ruled
  lines can.

So geometry owns the structure — rows, columns, merged spans, which value
belongs to which part — and the model reads one cell at a time and classifies
whole tables from a crop. No value is ever placed by the model's sense of
column order, so a value the model fails to read leaves exactly that cell
empty and shifts nothing.

The ruled-grid finder in :mod:`reference_table` caps a lattice at 16 columns,
which is the shape of a coordinate table; the crimp table has 22 ruled
columns and was dropped by that cap alone. Candidates here use the same cell
geometry without the cap, plus any large closed frame whose inside the cell
finder could not divide (a partially ruled table). A borderless table has no
geometry to place values with: the inspector draws it, and it is classified
and reported, never guessed at.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import vlm_reader
from page_layout import (
    TABLE_SPARSE_MAX_ARROW_EDGE_RATIO,
    TABLE_VIEW_MIN_ARROW_EDGES,
    LayoutBox,
    _arrowed_edge_count,
    _detect_grid_cells,
    _extract_axis_lines,
    _group_is_a_dimensioned_view,
    _group_looks_like_a_table,
    _ink_map,
)
from reference_table import (
    GridCell,
    GridTable,
    ReferenceTable,
    _cluster_coordinates,
    _group_connected_cells,
    identify_reference_table,
)

logger = logging.getLogger(__name__)

FLAG = "OCR_VLM_REFERENCE_ENABLED"

TABLE_KINDS = (
    "coordinate_table",
    "dimension_table",
    "parts_list",
    "revision_table",
    "title_block",
    "other",
)
# What the inspector may name a drawn region; the rest are only ever detected.
INSPECTOR_KINDS = ("coordinate_table", "dimension_table", "parts_list", "other")
EXTRACTABLE_KINDS = ("coordinate_table", "dimension_table")

# A classification below this is not trusted to pick a table on its own; the
# inspector is asked instead.
MIN_CLASSIFICATION_CONFIDENCE = 0.5

# A lattice needs at least two rows and two columns of cells to be a table.
MIN_LATTICE_LINES = 3
# A candidate that covers most of the sheet is the drawing frame, not a table.
MAX_PAGE_FRACTION = 0.6
# A closed frame the cell finder could not divide is offered as a partially
# ruled table only when it is this large on both sides, relative to the page.
MIN_FRAME_FRACTION = 0.04
# Two bands are separated where rules run along this much of their shared edge.
RULE_COVERAGE = 0.7

# A cell with fewer dark pixels than this inside its rules is empty and never
# sent to the model. A count, not a fraction: a lone thin letter in a header
# cell four rows tall is a tiny fraction of it.
MIN_CELL_INK_PIXELS = 12
# Rules are a few pixels thick at reference-pass resolution; this much of the
# cell's edge is never part of its text.
CELL_INSET = 6
# How a cell is shown to the model, set on 430011664806's hairline CAD font:
# cropped to its printing with this much white around it, the short side
# scaled to CELL_MIN_SHORT_SIDE, and strokes thickened by a minimum filter of
# CELL_THICKEN pixels. At the reader's defaults (10 px, 96 px, none) 4.0 read
# "4.○", 7.6 "7.₆", 0.8 ".8" and the header C nothing; with these, all of them
# read as printed.
CELL_INK_PAD = 24
CELL_MIN_SHORT_SIDE = 160
CELL_THICKEN = 3

# Images go to the model no larger than this: the served Qwen has a 2048-token
# context, about 1000 of which a 1 Mpx image takes.
THUMBNAIL_LONG_SIDE = 448
CLASSIFY_CROP_LONG_SIDE = 896

CELL_PROMPT = """\
The image is one cell cropped from a table on an engineering drawing. \
Transcribe exactly what is printed in it, as one line of plain text. \
Write a subscript after an underscore: X with the subscript AB is X_AB. \
Keep signs, decimal points and dashes as printed. \
Leave out a number printed inside a small triangle: it is a note reference, \
not part of the text. If the cell is empty, reply NONE. Reply with the text only."""

# Asked once more of a cell that has printing in it but drew NONE: a lone thin
# capital (the crimp sheet's J) is answered NONE by the first prompt and read
# by this one.
CELL_RETRY_PROMPT = """\
The image shows printing from a table cell on an engineering drawing; it is \
not empty. It is a short text, often a single capital letter or a number. \
Reply with exactly what is printed, nothing else."""

CLASSIFY_PROMPT = """\
The first image is a whole engineering drawing sheet with candidate tables \
outlined and numbered. The second image is candidate {number} cropped from it.

Classify candidate {number}. Reply with JSON only, in this shape:
{{"kind": "dimension_table", "confidence": 0.9, "headers": ["A", "B", "C"], \
"observations": "one short sentence"}}

kind is one of:
- "dimension_table": columns headed by letters (A, B, C, D_DR …) that label \
dimensions in the drawing's views, with one row per part or variant number
- "coordinate_table": point names (a, b, c …) with X/Y/Z coordinate columns
- "parts_list": a bill of materials or item list
- "revision_table": revision letters, dates and change descriptions
- "title_block": drawing number, scale, material, approvals
- "other": anything else, or not a table
confidence is between 0 and 1. headers are the column headings you can read, \
left to right, at most 30."""


# A table's cells mostly hold text; a part view's are mostly empty.
MIN_FILLED_SHARE = 0.5


# --------------------------------------------------------------------------
# Configuration


def enabled() -> bool:
    """Whether the model-backed reference pass is switched on."""

    return os.environ.get(FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def connection() -> vlm_reader.VlmConfig | None:
    """The model endpoint, or ``None`` when no key is configured
    or the Google Cloud server could not be started.

    The endpoint settings are the ones :mod:`vlm_reader` documents
    (``OCR_VLM_API_KEY``, ``OCR_VLM_MODEL``, ``OCR_VLM_BASE_URL`` …), but this
    pass has its own switch: turning the value reader on or off never changes
    what reads reference tables, and the reverse.
    """

    key = os.environ.get("OCR_VLM_API_KEY", "").strip()
    if not key:
        return None
    return vlm_reader.configured_endpoint(key)


# Replaced in tests; the app calls the model through this:
# ask(config, prompt, images, max_tokens, min_short_side) -> reply text.
Ask = Callable[[vlm_reader.VlmConfig, str, Sequence[Image.Image], int, int], str]


def _default_ask(
    config: vlm_reader.VlmConfig,
    prompt: str,
    images: Sequence[Image.Image],
    max_tokens: int,
    min_short_side: int = vlm_reader.MIN_SHORT_SIDE,
) -> str:
    return vlm_reader._ask(config, prompt, images, max_tokens=max_tokens, min_short_side=min_short_side)


# --------------------------------------------------------------------------
# Geometry


@dataclass(frozen=True)
class LatticeCell:
    """One cell of a table, with the lattice rows and columns it spans.

    ``row``/``column`` are the first lattice band it covers, ``row_end`` and
    ``column_end`` one past the last: a value merged over three part rows has
    ``row_end - row == 3``.
    """

    id: str
    box: LayoutBox
    row: int
    row_end: int
    column: int
    column_end: int

    def covers(self, row: int, column: int) -> bool:
        return self.row <= row < self.row_end and self.column <= column < self.column_end


@dataclass(frozen=True)
class TableLattice:
    """A table's rule positions and its cells, merged cells kept whole."""

    bbox: LayoutBox
    row_lines: tuple[int, ...]
    column_lines: tuple[int, ...]
    cells: tuple[LatticeCell, ...]

    @property
    def row_count(self) -> int:
        return len(self.row_lines) - 1

    @property
    def column_count(self) -> int:
        return len(self.column_lines) - 1

    def cell_at(self, row: int, column: int) -> LatticeCell | None:
        for cell in self.cells:
            if cell.covers(row, column):
                return cell
        return None

    def as_grid_table(self) -> GridTable:
        """The lattice as :mod:`reference_table` indexes one: each cell at its
        top-left band, which is how that module already treats a merged cell."""

        return GridTable(
            bbox=self.bbox,
            cells=tuple(GridCell(cell.box, cell.row, cell.column) for cell in self.cells),
            row_count=self.row_count,
            column_count=self.column_count,
        )


@dataclass
class TableCandidate:
    id: str
    bbox: LayoutBox
    source: str  # "ruled_grid" | "outer_frame" | "manual"
    geometric_confidence: float
    lattice: TableLattice | None
    kind: str = "other"
    confidence: float = 0.0
    classified_by: str = "none"  # "vlm" | "geometry" | "inspector" | "none"
    headers: list[str] = field(default_factory=list)
    observations: str = ""
    classification_error: str = ""


def _nearest(lines: Sequence[int], value: int) -> int:
    return min(range(len(lines)), key=lambda index: abs(lines[index] - value))


def lattice_from_rules(region: LayoutBox, horizontal, vertical, *, tolerance: int) -> TableLattice | None:
    """Divide a region into cells by the ruled lines inside it.

    Every rule inside the region places a row or column line; two
    neighbouring bands are one merged cell wherever no rule separates them
    along most of their shared edge. That is what keeps a value merged over
    three part rows as one cell, and a header row of single letters as cells
    of their own under a caption that spans them.

    Built from the rule segments rather than from closed rectangles on
    purpose: the rectangle finder keeps one bottom rule per top rule, and on
    the crimp sheet that lost the whole letter-header row (A, B, D_DR …)
    under the taller header cells beside it.
    """

    def overlap(start: int, end: int, lo: int, hi: int) -> int:
        return max(0, min(end, hi) - max(start, lo))

    minimum = max(4 * tolerance, 8)
    h = [
        l
        for l in horizontal
        if region.y - tolerance <= l.coordinate <= region.y1 + tolerance
        and overlap(l.start, l.end, region.x, region.x1) >= minimum
    ]
    v = [
        l
        for l in vertical
        if region.x - tolerance <= l.coordinate <= region.x1 + tolerance
        and overlap(l.start, l.end, region.y, region.y1) >= minimum
    ]
    rows = _cluster_coordinates([region.y, region.y1, *(l.coordinate for l in h)], tolerance)
    columns = _cluster_coordinates([region.x, region.x1, *(l.coordinate for l in v)], tolerance)
    # The cluster keeps the first of near-equal positions; the region's own far
    # edge must stay the last line.
    rows[-1] = max(rows[-1], region.y1)
    columns[-1] = max(columns[-1], region.x1)
    if len(rows) < 2 or len(columns) < 2:
        return None

    def covered(lines, position: int, lo: int, hi: int) -> bool:
        # A printed rule can come back in pieces; their overlaps add up.
        total = sum(overlap(l.start, l.end, lo, hi) for l in lines if abs(l.coordinate - position) <= tolerance)
        return total >= RULE_COVERAGE * (hi - lo)

    def h_rule_between(y: int, x0: int, x1: int) -> bool:
        return covered(h, y, x0, x1)

    def v_rule_between(x: int, y0: int, y1: int) -> bool:
        return covered(v, x, y0, y1)

    # Union-find over the bands: two neighbours join where no rule parts them.
    slots = [(r, c) for r in range(len(rows) - 1) for c in range(len(columns) - 1)]
    parent = {slot: slot for slot in slots}

    def find(slot):
        while parent[slot] != slot:
            parent[slot] = parent[parent[slot]]
            slot = parent[slot]
        return slot

    for r, c in slots:
        if c + 1 < len(columns) - 1 and not v_rule_between(columns[c + 1], rows[r], rows[r + 1]):
            parent[find((r, c + 1))] = find((r, c))
        if r + 1 < len(rows) - 1 and not h_rule_between(rows[r + 1], columns[c], columns[c + 1]):
            parent[find((r + 1, c))] = find((r, c))
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for slot in slots:
        groups.setdefault(find(slot), []).append(slot)
    cells = []
    for members in groups.values():
        r0 = min(r for r, _ in members)
        r1 = max(r for r, _ in members) + 1
        c0 = min(c for _, c in members)
        c1 = max(c for _, c in members) + 1
        # A merge that is not a rectangle (an L of bands) is not a cell.
        if len(members) != (r1 - r0) * (c1 - c0):
            for r, c in members:
                cells.append(
                    LatticeCell(
                        f"c{r}_{c}",
                        LayoutBox(columns[c], rows[r], columns[c + 1] - columns[c], rows[r + 1] - rows[r]),
                        r, r + 1, c, c + 1,
                    )
                )
            continue
        cells.append(
            LatticeCell(
                f"c{r0}_{c0}",
                LayoutBox(columns[c0], rows[r0], columns[c1] - columns[c0], rows[r1] - rows[r0]),
                r0, r1, c0, c1,
            )
        )
    cells.sort(key=lambda cell: (cell.row, cell.column))
    return TableLattice(
        LayoutBox(columns[0], rows[0], columns[-1] - columns[0], rows[-1] - rows[0]),
        tuple(rows),
        tuple(columns),
        tuple(cells),
    )


@dataclass(frozen=True)
class PageLines:
    horizontal: tuple
    vertical: tuple
    tolerance: int
    width: int
    height: int


def page_lines(page: Image.Image) -> PageLines:
    ink = _ink_map(page)
    width, height = page.size
    return PageLines(
        tuple(_extract_axis_lines(ink, horizontal=True)),
        tuple(_extract_axis_lines(ink, horizontal=False)),
        max(2, int(round(min(width, height) / 500))),
        width,
        height,
    )


def _contains(outer: LayoutBox, inner: LayoutBox, slack: int) -> bool:
    return (
        inner.x >= outer.x - slack
        and inner.y >= outer.y - slack
        and inner.x1 <= outer.x1 + slack
        and inner.y1 <= outer.y1 + slack
    )


def closed_frames(lines: PageLines) -> list[LayoutBox]:
    """Rectangles closed by four long rules, whatever is (not) ruled inside.

    The cell finder caps a row at 18 % of the page, so the body of a table
    ruled only under its header — one tall empty-looking rectangle — never
    becomes a cell. A frame is two long horizontal rules of matching extent
    with a vertical rule down each end.
    """

    slack = lines.tolerance * 3
    min_w = MIN_FRAME_FRACTION * lines.width
    min_h = MIN_FRAME_FRACTION * lines.height
    horizontal = sorted((l for l in lines.horizontal if l.end - l.start >= min_w), key=lambda l: l.coordinate)
    vertical = [l for l in lines.vertical if l.end - l.start >= min_h]

    def side(x: int, top: int, bottom: int) -> bool:
        return any(
            abs(v.coordinate - x) <= slack and v.start <= top + slack and v.end >= bottom - slack for v in vertical
        )

    frames = []
    for index, top in enumerate(horizontal):
        for bottom in horizontal[index + 1 :]:
            if bottom.coordinate - top.coordinate < min_h:
                continue
            if abs(top.start - bottom.start) > slack or abs(top.end - bottom.end) > slack:
                continue
            x0, x1 = max(top.start, bottom.start), min(top.end, bottom.end)
            if side(x0, top.coordinate, bottom.coordinate) and side(x1, top.coordinate, bottom.coordinate):
                frames.append(LayoutBox(x0, top.coordinate, x1 - x0, bottom.coordinate - top.coordinate))
    return frames


def _intersects(a: LayoutBox, b: LayoutBox, slack: int) -> bool:
    return a.x < b.x1 - slack and b.x < a.x1 - slack and a.y < b.y1 - slack and b.y < a.y1 - slack


def _shared_edges(a: LayoutBox, b: LayoutBox, slack: int) -> int:
    return sum(
        abs(p - q) <= slack for p, q in ((a.x, b.x), (a.y, b.y), (a.x1, b.x1), (a.y1, b.y1))
    )


def _is_part_view(group: Sequence[LayoutBox], ink: np.ndarray, *, page_height: int, tolerance: int) -> bool:
    """Whether crossing outline and dimension lines, not rules, made ``group``.

    Dimension lines end in arrowheads and a table's rules do not. Many arrowed
    edges settle it; fewer do only where the cells do not look like a table's
    either (81810200044 turned: its main view has 12% and 9%).
    """

    arrowed = sum(_arrowed_edge_count(ink, cell, page_height=page_height) for cell in group)
    if arrowed < TABLE_VIEW_MIN_ARROW_EDGES:
        return False
    return _group_is_a_dimensioned_view(group, ink, page_height=page_height) or (
        arrowed / (4 * len(group)) >= TABLE_SPARSE_MAX_ARROW_EDGE_RATIO
        and not _group_looks_like_a_table(group, ink, page_height=page_height, tolerance=tolerance)
    )


def find_candidates(page: Image.Image, lines: PageLines | None = None) -> list[TableCandidate]:
    """Every region of the page that could be a table, largest first.

    Connected ruled cells are one candidate each, over the extent of their
    cells and without the coordinate finder's 16-column cap. Where a closed
    frame continues such a group's own edges and holds no other table's
    cells — a body the cell finder could not divide under a ruled header —
    the candidate is the whole frame.
    """

    lines = lines or page_lines(page)
    width, height = lines.width, lines.height
    page_area = float(width * height)
    slack = lines.tolerance * 3
    cells = _detect_grid_cells(
        lines.horizontal, lines.vertical, page_width=width, page_height=height, tolerance=lines.tolerance
    )
    ink = _ink_map(page)
    frames = [f for f in closed_frames(lines) if f.width * f.height <= MAX_PAGE_FRACTION * page_area]

    found: list[TableCandidate] = []
    for group in _group_connected_cells(cells, tolerance=lines.tolerance * 2):
        if len(group) < 2:
            continue
        x0, y0 = min(c.x for c in group), min(c.y for c in group)
        x1, y1 = max(c.x1 for c in group), max(c.y1 for c in group)
        extent = LayoutBox(x0, y0, x1 - x0, y1 - y0)
        if extent.width * extent.height > MAX_PAGE_FRACTION * page_area:
            continue
        if _is_part_view(group, ink, page_height=height, tolerance=lines.tolerance):
            continue
        source = "ruled_grid"
        members = {id(c) for c in group}
        widenings = [
            frame
            for frame in frames
            if _contains(frame, extent, slack)
            and frame.width * frame.height > extent.width * extent.height * 1.05
            and _shared_edges(frame, extent, slack) >= 2
            and not any(_intersects(frame, c, slack) for c in cells if id(c) not in members)
        ]
        if widenings:
            extent = max(widenings, key=lambda f: f.width * f.height)
            source = "outer_frame"
        lattice = lattice_from_rules(extent, lines.horizontal, lines.vertical, tolerance=lines.tolerance * 2)
        if lattice is None or len(lattice.cells) < 2:
            continue
        # More cells is a surer table; a 2×2 lattice may be a boxed note.
        confidence = min(1.0, 0.5 + 0.02 * len(lattice.cells)) * (0.8 if source == "outer_frame" else 1.0)
        found.append(TableCandidate("", lattice.bbox, source, round(confidence, 2), lattice))

    # Two groups can widen to the same frame; keep it once.
    unique: list[TableCandidate] = []
    for candidate in sorted(found, key=lambda c: c.bbox.width * c.bbox.height, reverse=True):
        if any(_shared_edges(candidate.bbox, kept.bbox, slack) == 4 for kept in unique):
            continue
        unique.append(candidate)
    for index, candidate in enumerate(unique, start=1):
        candidate.id = f"T{index}"
    return unique


def manual_candidate(page: Image.Image, region: LayoutBox, lines: PageLines | None = None) -> TableCandidate:
    """The region the inspector drew, divided by whatever rules cross it."""

    lines = lines or page_lines(page)
    region = LayoutBox(
        max(0, region.x),
        max(0, region.y),
        max(1, min(region.width, lines.width - max(0, region.x))),
        max(1, min(region.height, lines.height - max(0, region.y))),
    )
    lattice = lattice_from_rules(region, lines.horizontal, lines.vertical, tolerance=lines.tolerance * 2)
    if lattice is not None and len(lattice.cells) < 2:
        lattice = None
    return TableCandidate("M1", region, "manual", 1.0, lattice)


# --------------------------------------------------------------------------
# Reading


# Part of every cache key: a change to how cells are cropped or shown to the
# model is a different reading, even with the same prompt and model.
CACHE_VERSION = "v1"


def _settings_tag() -> str:
    return f"{CACHE_VERSION}:ink{CELL_INSET}/{CELL_INK_PAD}:min{CELL_MIN_SHORT_SIDE}:thick{CELL_THICKEN}"


class CellReadCache:
    """Model replies by content, model, prompt and crop settings.

    The automatic pass reruns after every scan and a restarted server rereads
    the same sheet, so a reply is kept in memory and, given a ``path``, in a
    SQLite file: an unchanged cell or table is never sent to the model twice.
    A reply that failed is never cached.
    """

    def __init__(self, capacity: int = 8192, path: str | None = None) -> None:
        self._items: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self.capacity = capacity
        self.path = path
        self.hits = 0
        self.misses = 0
        if path:
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                with self._connect() as connection:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL, at REAL NOT NULL)"
                    )
            except Exception as error:  # an unwritable cache must not stop reading
                logger.warning("reference read cache at %s unavailable: %s", path, error)
                self.path = None

    def _connect(self):
        import sqlite3

        return sqlite3.connect(self.path, timeout=5)

    @staticmethod
    def key(images: Image.Image | Sequence[Image.Image], model: str, prompt: str) -> str:
        digest = hashlib.sha1()
        digest.update(_settings_tag().encode())
        digest.update(model.encode())
        digest.update(prompt.encode())
        for image in [images] if isinstance(images, Image.Image) else images:
            digest.update(f"{image.size}".encode())
            digest.update(image.convert("L").tobytes())
        return digest.hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
        if self.path:
            try:
                with self._connect() as connection:
                    row = connection.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
            except Exception as error:
                logger.warning("reference read cache lookup failed: %s", error)
                row = None
            if row is not None:
                with self._lock:
                    self._remember(key, row[0])
                    self.hits += 1
                return row[0]
        with self._lock:
            self.misses += 1
        return None

    def _remember(self, key: str, value: str) -> None:
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._remember(key, value)
        if self.path:
            try:
                with self._connect() as connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO replies (key, reply, at) VALUES (?, ?, ?)", (key, value, time.time())
                    )
            except Exception as error:
                logger.warning("reference read cache write failed: %s", error)


def _default_cache_path() -> str:
    configured = os.environ.get("OCR_VLM_REFERENCE_CACHE", "").strip()
    if configured:
        return configured
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "reference_vlm_cache.sqlite")


CACHE = CellReadCache(path=_default_cache_path())


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    failed: int = 0
    seconds: dict[str, float] = field(default_factory=dict)

    def time(self, stage: str, started: float) -> None:
        self.seconds[stage] = round(self.seconds.get(stage, 0.0) + time.perf_counter() - started, 2)


def _inset(box: LayoutBox, amount: int) -> LayoutBox:
    if box.width <= 2 * amount or box.height <= 2 * amount:
        return box
    return LayoutBox(box.x + amount, box.y + amount, box.width - 2 * amount, box.height - 2 * amount)


def _ink_box(page: Image.Image, box: LayoutBox) -> LayoutBox | None:
    """Where the cell's printing is, inside its rules; ``None`` when blank.

    The model reads a glyph far better cropped to itself than lost in a tall
    merged cell: the crimp sheet's F, J and K headers, each alone in a cell
    four rows tall, came back empty until they were cropped this way.
    """

    inner = _inset(box, CELL_INSET)
    gray = np.asarray(page.crop(inner.box).convert("L"))
    if gray.size == 0:
        return None
    ink = gray < 160
    if int(ink.sum()) < MIN_CELL_INK_PIXELS:
        return None
    ys = np.flatnonzero(ink.any(axis=1))
    xs = np.flatnonzero(ink.any(axis=0))
    pad = CELL_INK_PAD
    x0 = max(inner.x, inner.x + int(xs[0]) - pad)
    y0 = max(inner.y, inner.y + int(ys[0]) - pad)
    x1 = min(inner.x1, inner.x + int(xs[-1]) + 1 + pad)
    y1 = min(inner.y1, inner.y + int(ys[-1]) + 1 + pad)
    return LayoutBox(x0, y0, x1 - x0, y1 - y0)


def _clean_cell_text(reply: str) -> str:
    text = vlm_reader._value_text(reply)
    return "" if text.upper() in {"NONE", "EMPTY", "N/A"} else text


def read_cells_vlm(
    page: Image.Image,
    lattice: TableLattice,
    config: vlm_reader.VlmConfig,
    usage: Usage,
    *,
    ask: Ask = _default_ask,
    cache: CellReadCache = CACHE,
) -> tuple[dict[str, str], set[str]]:
    """Each cell's text, read one cell at a time.

    Returns the texts and the ids of cells the model failed to answer for, so
    a failure is reported as unread rather than as an empty cell.
    """

    texts: dict[str, str] = {}
    failed: set[str] = set()
    jobs = []
    for cell in lattice.cells:
        printed = _ink_box(page, cell.box)
        if printed is None:
            texts[cell.id] = ""
            continue
        jobs.append((cell, printed))

    def ask_cached(crop: Image.Image, prompt: str) -> str | None:
        key = cache.key(crop, config.model, prompt)
        hit = cache.get(key)
        if hit is not None:
            usage.cached += 1
            return hit
        try:
            reply = ask(config, prompt, [crop], 64, CELL_MIN_SHORT_SIDE)
        except vlm_reader.VlmError as error:
            logger.warning("reference cell unread: %s", error)
            return None
        usage.calls += 1
        text = _clean_cell_text(reply)
        cache.put(key, text)
        return text

    def read(job: tuple[LatticeCell, LayoutBox]) -> tuple[str, str | None]:
        cell, printed = job
        crop = page.crop(printed.box).convert("L")
        text = ask_cached(crop.filter(ImageFilter.MinFilter(CELL_THICKEN)), CELL_PROMPT)
        if text == "":
            text = ask_cached(crop, CELL_RETRY_PROMPT)
        return cell.id, text

    with ThreadPoolExecutor(max_workers=max(1, config.concurrency)) as pool:
        for cell_id, text in pool.map(read, jobs):
            if text is None:
                failed.add(cell_id)
                usage.failed += 1
                texts[cell_id] = ""
            else:
                texts[cell_id] = text
    return texts, failed


PaddleCells = Callable[[Image.Image, GridTable], Mapping[tuple[int, int], str]]


def read_cells_paddle(page: Image.Image, lattice: TableLattice, paddle: PaddleCells) -> dict[str, str]:
    """Each cell's text from the app's own recogniser, keyed like the model's."""

    by_position = paddle(page, lattice.as_grid_table())
    return {cell.id: str(by_position.get((cell.row, cell.column), "")).strip() for cell in lattice.cells}


# --------------------------------------------------------------------------
# Classification


def _scaled(image: Image.Image, long_side: int) -> Image.Image:
    scale = long_side / max(image.size)
    if scale >= 1:
        return image
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


def candidate_thumbnail(page: Image.Image, candidates: Sequence[TableCandidate]) -> Image.Image:
    """The page small, with each candidate outlined and numbered."""

    thumb = _scaled(page.convert("RGB"), THUMBNAIL_LONG_SIDE).copy()
    scale = thumb.width / page.width
    draw = ImageDraw.Draw(thumb)
    for index, candidate in enumerate(candidates, start=1):
        b = candidate.bbox
        box = (b.x * scale, b.y * scale, b.x1 * scale, b.y1 * scale)
        draw.rectangle(box, outline=(220, 0, 0), width=2)
        draw.rectangle((box[0], box[1], box[0] + 12, box[1] + 11), fill=(220, 0, 0))
        draw.text((box[0] + 2, box[1]), str(index), fill=(255, 255, 255))
    return thumb


def parse_classification(reply: str) -> dict[str, Any]:
    """The model's classification, held to the schema; raises ValueError."""

    data = vlm_reader._json_object(reply)
    if not isinstance(data, dict) or not data:
        raise ValueError("no JSON object in the reply")
    kind = data.get("kind")
    if kind not in TABLE_KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    confidence = data.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence is not a number")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence is outside 0–1")
    headers = data.get("headers", [])
    if not isinstance(headers, list) or not all(isinstance(h, str) for h in headers):
        raise ValueError("headers is not a list of strings")
    observations = data.get("observations", "")
    if not isinstance(observations, str):
        raise ValueError("observations is not a string")
    return {
        "kind": kind,
        "confidence": float(confidence),
        "headers": [h.strip() for h in headers[:30] if h.strip()],
        "observations": observations.strip()[:300],
    }


def classify_candidates(
    page: Image.Image,
    candidates: Sequence[TableCandidate],
    config: vlm_reader.VlmConfig,
    usage: Usage,
    *,
    ask: Ask = _default_ask,
    cache: "CellReadCache | None" = None,
) -> bool:
    """Classify each candidate in place. False when the model could not be
    reached at all, so the caller falls back to geometry. A reply that
    parsed is cached by its images, so an unchanged page is classified once."""

    if not candidates:
        return True
    thumb = candidate_thumbnail(page, candidates)
    reached = False

    def classify(item: tuple[int, TableCandidate]) -> tuple[TableCandidate, dict | None, str]:
        number, candidate = item
        crop = _scaled(page.crop(candidate.bbox.box).convert("RGB"), CLASSIFY_CROP_LONG_SIDE)
        prompt = CLASSIFY_PROMPT.format(number=number)
        key = cache.key([thumb, crop], config.model, prompt) if cache else None
        reply = cache.get(key) if cache and key else None
        if reply is not None:
            usage.cached += 1
        else:
            try:
                reply = ask(config, prompt, [thumb, crop], 400, vlm_reader.MIN_SHORT_SIDE)
            except vlm_reader.VlmError as error:
                return candidate, None, f"unreachable: {error}"
            usage.calls += 1
        try:
            parsed = parse_classification(reply)
        except ValueError as error:
            return candidate, None, f"invalid response: {error}"
        if cache and key:
            cache.put(key, reply)
        return candidate, parsed, ""

    with ThreadPoolExecutor(max_workers=max(1, min(config.concurrency, 4))) as pool:
        for candidate, parsed, error in pool.map(classify, enumerate(candidates, start=1)):
            if parsed is not None:
                reached = True
                candidate.kind = parsed["kind"]
                candidate.confidence = parsed["confidence"]
                candidate.headers = parsed["headers"]
                candidate.observations = parsed["observations"]
                candidate.classified_by = "vlm"
            else:
                if not error.startswith("unreachable"):
                    reached = True
                    usage.failed += 1
                candidate.kind = "other"
                candidate.confidence = 0.0
                candidate.classified_by = "none"
                candidate.classification_error = error
    return reached


# --------------------------------------------------------------------------
# Dimension tables

# A dimension label as a header prints it: one capital, optionally a
# subscript the reader writes after an underscore (D_DR, D_ISO).
DIMENSION_LABEL = re.compile(r"^[A-Z](?:_[A-Z0-9]{1,4})?$")
# A part or order number: digits with dashes, dots or letters, at least four
# characters. Triangle notes printed before it ("8 2-968859-3") are dropped.
PART_NUMBER = re.compile(r"[A-Z0-9][A-Z0-9.\-/]{3,}")
NUMBER = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
BLANK_MARKS = {"-", "–", "—", "/", "x", "X"}
# A compound heading ("DDR") is a dimension label only over a column whose
# part rows are at least this much numbers.
MIN_NUMERIC_SHARE = 0.6


def _part_number(text: str) -> str | None:
    tokens = [t for t in PART_NUMBER.findall(text.upper()) if any(ch.isdigit() for ch in t)]
    if not tokens:
        return None
    best = max(tokens, key=len)
    return best if ("-" in best or len(best) >= 6) else None


def _label(text: str) -> str | None:
    compact = text.strip().upper().replace(" ", "_")
    return compact if DIMENSION_LABEL.match(compact) else None


def _compound_label(text: str) -> str | None:
    compact = re.sub(r"\s+", "", text.strip().upper()).replace("|", "I")
    if re.fullmatch(r"[A-Z][A-Z0-9]{1,4}", compact):
        return f"{compact[0]}_{compact[1:]}"
    return None


def _number(text: str) -> str | None:
    compact = text.strip().replace(" ", "").replace(",", ".")
    return compact if NUMBER.match(compact) else None


@dataclass
class Issue:
    code: str
    severity: str  # "error" | "warning"
    message: str
    cell_id: str | None = None
    column_id: str | None = None
    row_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "cellId": self.cell_id,
            "columnId": self.column_id,
            "rowId": self.row_id,
        }


@dataclass
class DimensionTable:
    candidate_id: str
    lattice: TableLattice
    key_column: int
    key_header: str
    columns: list[dict[str, Any]]  # id, label, column, headerCellId
    rows: list[dict[str, Any]]  # id, partNumber, rawText, cellId, row
    values: list[dict[str, Any]]  # rowId, columnId, cellId, text, value, status
    texts: dict[str, str]
    issues: list[Issue]

    @property
    def status(self) -> str:
        return "needs_review" if any(i.severity == "error" for i in self.issues) else "valid"


def extract_dimension_table(
    candidate_id: str,
    lattice: TableLattice,
    texts: Mapping[str, str],
    unread: set[str] = frozenset(),
    expected_headers: Sequence[str] = (),
) -> DimensionTable | None:
    """Rebuild a dimension table from its geometry and its cells' text.

    The key column is the one whose single-row cells read as distinct part
    numbers; its rows are the body. Header cells lie wholly outside the body,
    above or below it (the crimp sheet prints its header at the bottom), and
    a dimension column is one whose header reads as a dimension label. Every
    value is the cell that covers (part row, label column) in the lattice, so
    a merged value is shared by exactly the parts its rules enclose and a
    cell that was not read leaves only itself empty.

    ``None`` when the table has no part-number column or fewer than two
    labelled columns: it is not a dimension table.
    """

    best_column, best_cells = -1, []
    for column in range(lattice.column_count):
        keyed = []
        for cell in lattice.cells:
            if cell.column != column or cell.column_end != column + 1 or cell.row_end - cell.row != 1:
                continue
            number = _part_number(texts.get(cell.id, ""))
            if number:
                keyed.append((cell, number))
        if len({n for _, n in keyed}) > len({n for _, n in best_cells}):
            best_column, best_cells = column, keyed
    if len(best_cells) < 2:
        return None

    body_rows = sorted({cell.row for cell, _ in best_cells})
    first, last = body_rows[0], body_rows[-1]

    def outside_body(cell: LatticeCell) -> bool:
        return cell.row_end <= first or cell.row > last

    def numeric_share(column: int) -> float:
        """How much of a column's body reads as numbers, over its part rows."""

        reads = []
        for row in body_rows:
            cell = lattice.cell_at(row, column)
            if cell is not None:
                reads.append(_number(texts.get(cell.id, "")) is not None)
        return sum(reads) / len(reads) if reads else 0.0

    columns: list[dict[str, Any]] = []
    issues: list[Issue] = []
    seen_labels: dict[str, str] = {}
    for cell in lattice.cells:
        if not outside_body(cell) or cell.column_end != cell.column + 1 or cell.column == best_column:
            continue
        if any(c["column"] == cell.column for c in columns):
            continue
        text = texts.get(cell.id, "")
        label = _label(text)
        if label is None:
            # "DDR", "D|SO": a subscript the reader ran into its letter. Taken
            # only over a column of numbers, so a word heading a column of
            # words ("REV", "BODY") never becomes a dimension label.
            label = _compound_label(text)
            if label is None or numeric_share(cell.column) < MIN_NUMERIC_SHARE:
                continue
        column_id = f"col{cell.column}"
        if label in seen_labels:
            issues.append(
                Issue("duplicate_header", "error", f"Column {label} appears twice in the header", cell.id, column_id)
            )
        seen_labels.setdefault(label, column_id)
        columns.append({"id": column_id, "label": label, "column": cell.column, "headerCellId": cell.id})
    if len(columns) < 2:
        return None

    # A column of numbers under the labelled ones whose own heading could not
    # be read is a dimension the table would otherwise lose without a trace.
    labelled = {c["column"] for c in columns}
    span = (min(labelled), max(labelled))
    for column in range(span[0], span[1] + 1):
        if column in labelled or numeric_share(column) < MIN_NUMERIC_SHARE:
            continue
        heads = [cell for cell in lattice.cells if outside_body(cell) and cell.column == column and cell.column_end == column + 1]
        read = " ".join(texts.get(cell.id, "") for cell in heads).strip()
        issues.append(
            Issue(
                "unread_header",
                "error",
                f"A column of values between the labelled columns has a heading that reads {read!r}, not a dimension label"
                if read
                else "A column of values between the labelled columns has no readable heading",
                heads[0].id if heads else None,
                f"col{column}",
            )
        )
    columns.sort(key=lambda c: c["column"])

    header_texts = [texts.get(cell.id, "") for cell in lattice.cells if outside_body(cell) and cell.column == best_column]
    key_header = " ".join(t for t in header_texts if t).strip()

    rows = []
    seen_parts: dict[str, str] = {}
    for cell, number in sorted(best_cells, key=lambda item: item[0].row):
        row_id = f"row{cell.row}"
        if number in seen_parts:
            issues.append(
                Issue("duplicate_part_number", "error", f"Part number {number} is listed twice", cell.id, None, row_id)
            )
        seen_parts.setdefault(number, row_id)
        rows.append({"id": row_id, "partNumber": number, "rawText": texts.get(cell.id, ""), "cellId": cell.id, "row": cell.row})

    # A body row whose key cell did not read as a part number still has
    # values; it is reported rather than silently dropped.
    keyed_rows = {row["row"] for row in rows}
    for cell in lattice.cells:
        if cell.column == best_column and first <= cell.row <= last and cell.row not in keyed_rows:
            if cell.row_end - cell.row == 1:
                issues.append(
                    Issue(
                        "unread_part_number",
                        "error",
                        f"Row {cell.row} has no readable part number ({texts.get(cell.id, '') or 'empty'})",
                        cell.id,
                    )
                )

    values = []
    for row in rows:
        for column in columns:
            cell = lattice.cell_at(row["row"], column["column"])
            entry = {"rowId": row["id"], "columnId": column["id"], "cellId": cell.id if cell else None}
            if cell is None:
                entry.update(text="", value=None, status="missing")
                issues.append(
                    Issue(
                        "missing_cell",
                        "error",
                        f"No {column['label']} cell for {row['partNumber']}",
                        None, column["id"], row["id"],
                    )
                )
            elif cell.id in unread:
                entry.update(text="", value=None, status="unread")
                issues.append(
                    Issue(
                        "unread_value",
                        "error",
                        f"{column['label']} for {row['partNumber']} could not be read",
                        cell.id, column["id"], row["id"],
                    )
                )
            else:
                text = texts.get(cell.id, "").strip()
                number = _number(text)
                if number is not None:
                    entry.update(text=text, value=number, status="ok")
                elif text in BLANK_MARKS or not text:
                    entry.update(text=text, value=None, status="blank")
                else:
                    entry.update(text=text, value=None, status="non_numeric")
                    issues.append(
                        Issue(
                            "non_numeric_value",
                            "error",
                            f"{column['label']} for {row['partNumber']} reads {text!r}, not a number",
                            cell.id, column["id"], row["id"],
                        )
                    )
            values.append(entry)

    # Every labelled column must have values somewhere in the body; a column
    # with none is a header the geometry attached to the wrong band.
    for column in columns:
        if not any(v["columnId"] == column["id"] and v["status"] == "ok" for v in values):
            issues.append(
                Issue("empty_column", "error", f"Column {column['label']} has no numeric values", None, column["id"])
            )

    if expected_headers:
        read = [c["label"] for c in columns]
        expected = [_label(h) for h in expected_headers if _label(h)]
        common = [label for label in expected if label in read]
        if [label for label in read if label in common] != common:
            issues.append(
                Issue(
                    "header_order",
                    "warning",
                    "Column order differs from the classification's reading: " + ", ".join(read),
                )
            )
        missing = [label for label in expected if label not in read]
        if missing:
            issues.append(
                Issue(
                    "header_not_located",
                    "warning",
                    "Headers seen in the table but not located as columns: " + ", ".join(missing),
                )
            )

    return DimensionTable(
        candidate_id=candidate_id,
        lattice=lattice,
        key_column=best_column,
        key_header=key_header,
        columns=columns,
        rows=rows,
        values=values,
        texts=dict(texts),
        issues=issues,
    )


# --------------------------------------------------------------------------
# Parameter tables

# A forging or turning sheet names its dimensions down a column instead:
# "D1 (outer Dia.) | 218.90 | ± 0.25", one part, one row per dimension. The
# label is the leading letter-and-number; the bracket only describes it. A
# lone letter is not taken: on the cone sheet's PDF.js render the model read
# "A" off line fragments all over the view that shares the table's frame.
PARAMETER_LABEL = re.compile(r"^([A-Z]{1,2}\d{1,2})\s*(?:[(\[].*)?$|^([A-Z]{1,2})\s*[(\[].*$")
TABLE_TOLERANCE = re.compile(r"^(?:±(\d*\.?\d+)|\+(\d*\.?\d+)/?-(\d*\.?\d+))(?:MM)?$")
MIN_PARAMETERS = 3
# A parameter table sharing its frame with the views is cut out of it when
# it fills less than this much of the candidate.
PARAMETER_TABLE_SHARE = 0.7


def _table_tolerance(text: str) -> str | None:
    compact = re.sub(r"\s+", "", text).upper().replace(",", ".").replace("+/-", "±").replace("+-", "±")
    match = TABLE_TOLERANCE.match(compact)
    if not match:
        return None
    return f"±{match.group(1)}" if match.group(1) else f"+{match.group(2)}/-{match.group(3)}"


def extract_parameter_table(
    candidate_id: str,
    lattice: TableLattice,
    texts: Mapping[str, str],
    unread: set[str] = frozenset(),
) -> DimensionTable | None:
    """A table that lists one dimension per row, as a one-part dimension table.

    The label column is the one with the most cells that start with a label
    (D1, L2) and have a number in the cell to their right; that neighbour
    column is the value, and the one after it the tolerance when its cells
    read as tolerances. Each labelled row becomes a column of the returned
    table and the value column its single part row, so the views' labels link
    exactly as they do to a table with a part-number column. Rows that name
    no label ("Eccentricity", "Slug weight") are not dimensions of a view and
    are left out.

    ``None`` unless at least three distinct labels and two numeric values
    are found.
    """

    by_column: dict[tuple[int, int], list[tuple[LatticeCell, str]]] = {}
    for cell in lattice.cells:
        match = PARAMETER_LABEL.match(texts.get(cell.id, "").strip().upper())
        if match:
            by_column.setdefault((cell.column, cell.column_end), []).append((cell, match.group(1) or match.group(2)))

    best: list[tuple[LatticeCell, str, LatticeCell]] = []
    most = 0
    for (_start, end), labelled in by_column.items():
        rows = []
        for cell, label in labelled:
            value = lattice.cell_at(cell.row, end)
            if value is not None and value.column == end and value.row == cell.row:
                rows.append((cell, label, value))
        numeric = sum(_number(texts.get(value.id, "")) is not None for _, _, value in rows)
        if len({label for _, label, _ in rows}) >= MIN_PARAMETERS and numeric >= 2 and numeric > most:
            best, most = rows, numeric
    if not best:
        return None
    best.sort(key=lambda item: item[0].row)

    def tolerance_cell(value: LatticeCell) -> LatticeCell | None:
        cell = lattice.cell_at(value.row, value.column_end)
        return cell if cell is not None and cell.column == value.column_end else None

    toleranced = [
        _table_tolerance(texts.get(cell.id, "")) is not None
        for cell in (tolerance_cell(value) for _, _, value in best)
        if cell is not None
    ]
    has_tolerance = bool(toleranced) and sum(toleranced) * 2 >= len(best)

    # The heading over the value column names the single part row.
    value_column = best[0][2].column
    heads = [
        cell
        for cell in lattice.cells
        if cell.row_end <= best[0][0].row
        and cell.column == value_column
        and cell.column_end == value_column + 1
        and re.search(r"[A-Za-z]{3}", texts.get(cell.id, ""))
    ]
    head = max(heads, key=lambda cell: cell.row) if heads else None
    row = {
        "id": "row0",
        "partNumber": (texts.get(head.id, "").strip() if head else "") or "Value",
        "rawText": texts.get(head.id, "") if head else "",
        "cellId": head.id if head else best[0][2].id,
        "row": head.row if head else best[0][0].row,
    }

    columns: list[dict[str, Any]] = []
    values: list[dict[str, Any]] = []
    issues: list[Issue] = []
    seen: set[str] = set()
    for cell, label, value in best:
        column_id = f"col{cell.row}"
        if label in seen:
            issues.append(Issue("duplicate_header", "error", f"{label} is listed twice", cell.id, column_id))
        seen.add(label)
        columns.append({"id": column_id, "label": label, "column": cell.column, "headerCellId": cell.id})
        entry: dict[str, Any] = {"rowId": row["id"], "columnId": column_id, "cellId": value.id, "tolerance": None}
        text = texts.get(value.id, "").strip()
        number = _number(text)
        if value.id in unread:
            entry.update(text="", value=None, status="unread")
            issues.append(Issue("unread_value", "error", f"{label} could not be read", value.id, column_id, row["id"]))
        elif number is not None:
            entry.update(text=text, value=number, status="ok")
        elif text in BLANK_MARKS or not text:
            entry.update(text=text, value=None, status="blank")
        else:
            entry.update(text=text, value=None, status="non_numeric")
            issues.append(
                Issue("non_numeric_value", "error", f"{label} reads {text!r}, not a number", value.id, column_id, row["id"])
            )
        beside = tolerance_cell(value) if has_tolerance else None
        if beside is not None:
            printed = texts.get(beside.id, "").strip()
            entry["tolerance"] = _table_tolerance(printed)
            entry["toleranceCellId"] = beside.id
            if printed and entry["tolerance"] is None:
                issues.append(
                    Issue(
                        "unread_tolerance",
                        "warning",
                        f"The tolerance for {label} reads {printed!r}",
                        beside.id, column_id, row["id"],
                    )
                )
        values.append(entry)

    key_heads = [
        texts.get(cell.id, "")
        for cell in lattice.cells
        if cell.row_end <= best[0][0].row and cell.column == best[0][0].column
    ]
    return DimensionTable(
        candidate_id=candidate_id,
        lattice=lattice,
        key_column=best[0][0].column,
        key_header=" ".join(t for t in key_heads if t).strip(),
        columns=columns,
        rows=[row],
        values=values,
        texts=dict(texts),
        issues=issues,
    )


def parameter_table_region(table: DimensionTable, texts: Mapping[str, str]) -> LayoutBox:
    """The part of a candidate its parameter table occupies.

    From the label column to the last column beside the values, and up and
    down from the labelled rows for as long as those columns hold their own
    cells with something printed in the row: the headings above, the rows
    without a label below ("Bar Dia.", the weights).
    """

    lattice = table.lattice
    labels = {c["headerCellId"] for c in table.columns}
    label_cells = [cell for cell in lattice.cells if cell.id in labels]
    first_column = min(cell.column for cell in label_cells)
    value_ids = {v["cellId"] for v in table.values} | {v.get("toleranceCellId") for v in table.values}
    last_column = max(cell.column_end for cell in lattice.cells if cell.id in value_ids)

    def row_belongs(row: int) -> bool:
        cells = {id(c): c for c in (lattice.cell_at(row, column) for column in range(first_column, last_column)) if c}
        if not cells or any(c.column < first_column or c.column_end > last_column for c in cells.values()):
            return False
        return any(texts.get(c.id, "").strip() for c in cells.values())

    top = min(cell.row for cell in label_cells)
    bottom = max(cell.row_end for cell in label_cells)
    while top > 0 and row_belongs(top - 1):
        top -= 1
    while bottom < lattice.row_count and row_belongs(bottom):
        bottom += 1
    x0, x1 = lattice.column_lines[first_column], lattice.column_lines[last_column]
    y0, y1 = lattice.row_lines[top], lattice.row_lines[bottom]
    return LayoutBox(x0, y0, x1 - x0, y1 - y0)


# --------------------------------------------------------------------------
# Coordinate tables


def extract_coordinate_table(lattice: TableLattice, texts: Mapping[str, str]) -> ReferenceTable | None:
    """The existing coordinate-table rules, on this lattice's reads."""

    grid = lattice.as_grid_table()
    by_position = {(cell.row, cell.column): texts.get(cell.id, "") for cell in lattice.cells}
    return identify_reference_table([grid], [by_position])


# --------------------------------------------------------------------------
# The page


@dataclass
class PageAnalysis:
    status: str  # "found" | "ambiguous" | "needs_selection" | "no_structure" | "classified_only"
    message: str
    engine: str
    candidates: list[TableCandidate]
    selected_candidate_id: str | None
    dimension_tables: list[DimensionTable]
    coordinate_table: ReferenceTable | None
    coordinate_candidate_id: str | None
    usage: Usage
    fallback_reason: str = ""
    # "paddleocr" when the coordinate table came from the existing pass.
    coordinate_source: str = ""
    letter_evidence: list[dict[str, Any]] = field(default_factory=list)
    found_labels: list[dict[str, Any]] = field(default_factory=list)


NEEDS_SELECTION_MESSAGE = (
    "We couldn't confidently identify a suitable reference table. Please select an "
    "existing candidate or draw a rectangle around the reference table on the drawing."
)


def _kinds_to_try(candidate: TableCandidate, *, use_model: bool, picked: bool) -> tuple[str, ...]:
    """Which readings to attempt on a candidate.

    The inspector's word is final; the model's class decides an automatic
    pass; without either (no model, an unusable reply, or a candidate the
    inspector picked without saying what it is) the structure decides.
    """

    if candidate.classified_by == "inspector":
        return (candidate.kind,) if candidate.kind in EXTRACTABLE_KINDS else ()
    if use_model and candidate.classified_by == "vlm" and not picked:
        return (candidate.kind,) if candidate.kind in EXTRACTABLE_KINDS else ()
    return EXTRACTABLE_KINDS


def _settle_kind(candidate: TableCandidate, kind: str) -> None:
    """Record what the structure proved a candidate to be, unless a person or
    the model already said so."""

    if candidate.classified_by in ("inspector",):
        return
    if candidate.classified_by == "vlm" and candidate.kind == kind:
        return
    if candidate.classified_by == "vlm":
        candidate.observations = (
            f"Model classified it as {candidate.kind}; its structure reads as {kind}. " + candidate.observations
        ).strip()
    candidate.kind = kind
    candidate.classified_by = "geometry"
    candidate.confidence = 0.7


def analyze_page(
    page: Image.Image,
    *,
    paddle_cells: PaddleCells,
    config: vlm_reader.VlmConfig | None,
    region: LayoutBox | None = None,
    kind_hint: str | None = None,
    candidate_id: str | None = None,
    ask: Ask = _default_ask,
    cache: CellReadCache = CACHE,
) -> PageAnalysis:
    """Detect, classify, extract and validate the page's reference table.

    ``region`` reads only what the inspector drew, as ``kind_hint`` when they
    said what it is. ``candidate_id`` reads one detected candidate the
    inspector picked, whatever it was classified as.
    """

    usage = Usage()
    page = page.convert("RGB")
    started = time.perf_counter()
    lines = page_lines(page)
    if region is not None:
        candidates = [manual_candidate(page, region, lines)]
    else:
        candidates = find_candidates(page, lines)
    usage.time("detect", started)

    engine = config.engine if config else "paddleocr"
    fallback_reason = "" if config else "no model endpoint is configured"

    # ---- classify
    started = time.perf_counter()
    reached = False
    if config is not None and candidates:
        reached = classify_candidates(page, candidates, config, usage, ask=ask, cache=cache)
        if not reached:
            fallback_reason = "the model endpoint could not be reached"
            engine = "paddleocr"
    usage.time("classify", started)
    if region is not None and kind_hint in INSPECTOR_KINDS:
        candidate = candidates[0]
        if candidate.classified_by == "vlm" and candidate.kind != kind_hint:
            candidate.observations = (
                f"Model classified it as {candidate.kind}; the inspector said {kind_hint}. "
                + candidate.observations
            ).strip()
        candidate.kind = kind_hint
        candidate.confidence = 1.0
        candidate.classified_by = "inspector"

    use_model = config is not None and reached

    # ---- which candidates to read
    if region is not None:
        to_read = [c for c in candidates if c.lattice is not None]
    elif candidate_id is not None:
        to_read = [c for c in candidates if c.id == candidate_id and c.lattice is not None]
    elif use_model:
        # A candidate the model gave no usable answer for is read too; its
        # structure then decides what it is.
        to_read = [
            c
            for c in candidates
            if c.lattice is not None
            and (
                c.classified_by == "none"
                or (c.kind in EXTRACTABLE_KINDS and c.confidence >= MIN_CLASSIFICATION_CONFIDENCE)
            )
        ]
    else:
        # Without a model there is no classification to choose by: every
        # ruled candidate is read and its structure decides what it is.
        to_read = [c for c in candidates if c.lattice is not None]

    # ---- extract and validate
    dimension_tables: list[DimensionTable] = []
    coordinate: ReferenceTable | None = None
    coordinate_id: str | None = None
    filled: set[str] = set()

    def read(lattice: TableLattice) -> tuple[dict[str, str], set[str]]:
        if use_model:
            return read_cells_vlm(page, lattice, config, usage, ask=ask, cache=cache)
        return read_cells_paddle(page, lattice, paddle_cells), set()

    for candidate in to_read:
        lattice = candidate.lattice
        assert lattice is not None
        started = time.perf_counter()
        texts, unread = read(lattice)
        if sum(bool(text.strip()) for text in texts.values()) >= MIN_FILLED_SHARE * len(lattice.cells):
            filled.add(candidate.id)
        usage.time("extract", started)
        started = time.perf_counter()
        kinds = _kinds_to_try(candidate, use_model=use_model, picked=candidate_id is not None)
        if "coordinate_table" in kinds and coordinate is None:
            table = extract_coordinate_table(lattice, texts)
            if table is not None:
                coordinate, coordinate_id = table, candidate.id
                _settle_kind(candidate, "coordinate_table")
                usage.time("validate", started)
                continue
        if "dimension_table" in kinds:
            table = extract_parameter_table(candidate.id, lattice, texts, unread)
            if table is not None:
                # The cone forging sheet rules its table into the same frame
                # as the view: the candidate is then the whole frame, and
                # every label in the view would count as a table cell.
                area = parameter_table_region(table, texts)
                if area.width * area.height < PARAMETER_TABLE_SHARE * lattice.bbox.width * lattice.bbox.height:
                    cut = lattice_from_rules(area, lines.horizontal, lines.vertical, tolerance=lines.tolerance * 2)
                    recut = extract_parameter_table(candidate.id, cut, *read(cut)) if cut is not None else None
                    if recut is not None:
                        table, candidate.lattice, candidate.bbox = recut, cut, cut.bbox
            else:
                table = extract_dimension_table(candidate.id, lattice, texts, unread, candidate.headers)
            if table is not None:
                dimension_tables.append(table)
                _settle_kind(candidate, "dimension_table")
        usage.time("validate", started)

    # Only proper tables are shown: not one of no known kind, one unsurely
    # classified, or a "reference table" that did not read as one and is mostly
    # empty cells. A full one that did not read (444111000006: mm and inch
    # columns under one heading) is a table the inspector should see.
    if region is None:
        proven = {t.candidate_id for t in dimension_tables} | {coordinate_id, candidate_id}
        candidates = [
            c
            for c in candidates
            if c.id in proven
            or (
                c.kind != "other"
                and (c.kind not in EXTRACTABLE_KINDS or c.id in filled)
                and c.confidence >= MIN_CLASSIFICATION_CONFIDENCE
            )
        ]

    # ---- outcome
    valid_dimension = [t for t in dimension_tables if t.status == "valid"]
    if region is not None and candidates[0].lattice is None:
        status = "no_structure"
        message = (
            "The drawn region has no ruled rows and columns to place values with. "
            "Draw the rectangle along the table's outer rules, or pick a detected candidate."
        )
    elif region is not None and candidates[0].classified_by == "inspector" and candidates[0].kind not in EXTRACTABLE_KINDS:
        status = "classified_only"
        message = f"Recorded as {candidates[0].kind.replace('_', ' ')}; it is not used for dimension references."
    elif coordinate is None and not dimension_tables:
        status, message = "needs_selection", NEEDS_SELECTION_MESSAGE
    elif len(valid_dimension) > 1:
        status = "ambiguous"
        message = "Several dimension tables were found. Choose the one the drawing's labels refer to."
    else:
        status = "found"
        message = ""

    selected = None
    if status == "found":
        if valid_dimension:
            selected = valid_dimension[0].candidate_id
        elif dimension_tables:
            selected = dimension_tables[0].candidate_id
        else:
            selected = coordinate_id

    if fallback_reason and config is not None:
        logger.warning("reference tables read with PaddleOCR: %s", fallback_reason)
    logger.info(
        "reference analysis: status=%s candidates=%d dimension_tables=%d coordinate=%s calls=%d cached=%d failed=%d seconds=%s",
        status, len(candidates), len(dimension_tables), coordinate is not None,
        usage.calls, usage.cached, usage.failed, usage.seconds,
    )
    return PageAnalysis(
        status=status,
        message=message,
        engine=engine,
        candidates=list(candidates),
        selected_candidate_id=selected,
        dimension_tables=dimension_tables,
        coordinate_table=coordinate,
        coordinate_candidate_id=coordinate_id,
        usage=usage,
        fallback_reason=fallback_reason,
    )


# --------------------------------------------------------------------------
# Bare letters in the views

# A dimension label printed without a tolerance is one capital; so is a
# section-cut letter, a view letter, and half the fragments a detector reads
# out of geometry. Nothing about the glyph tells them apart. Its company
# does: a dimension label sits on its dimension line, which runs well past it
# on both sides; a section letter has a short one-sided arrow shaft; a
# fragment is not the size or shape of the sheet's lettering.
#
# Measured on 430011664806's scan (250 dpi): the four bare labels the scanner
# read (H, G and two F) each sit 8 px above a line spanning both sides; the
# section-cut B has none; eight geometry fragments read as D, S, A, C, E are
# 2–4× the label text height or nothing like a letter's proportions.
LETTER_ASPECT = (0.25, 1.2)
# Relative to the sheet's label lettering, measured off its toleranced labels.
LETTER_HEIGHT = (0.6, 1.6)
# How far from the glyph, in glyph heights, its dimension line may run.
LINE_NEAR = 0.6
# How far past the glyph's centre the line must continue on each side: the
# larger of 1.5 glyph widths and one glyph height.
LINE_REACH = (1.5, 1.0)

LETTER_TEXT = re.compile(r"^[A-Z]$")
TOLERANCED_LABEL = re.compile(r"^[A-Z](?:_?[A-Za-z0-9]{1,4})?\s*(?:±|\+)")
SECTION_TITLE = re.compile(r"^([A-Z])\s*[-–]\s*([A-Z])$")


@dataclass(frozen=True)
class Detection:
    """A drawing detection, in page pixels, as the client sends it."""

    id: str
    text: str
    box: LayoutBox


def _glyphs(ink: np.ndarray, box: LayoutBox) -> list[tuple[int, int, int, int]]:
    """Character-like ink components inside a detection box, page pixels."""

    import cv2

    crop = ink[max(0, box.y) : box.y1, max(0, box.x) : box.x1].astype(np.uint8)
    if crop.size == 0:
        return []
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(crop, 8)
    found = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < 8:
            continue
        # Long thin strokes are rules, leaders or arrow shafts.
        if w > 4 * h or h > 4 * w:
            continue
        found.append((box.x + x, box.y + y, box.x + x + w, box.y + y + h))
    return found


def _continuous(line: np.ndarray, start: int, end: int, gap: int) -> bool:
    if start < 0 or end > line.size or end <= start:
        return False
    missing = np.flatnonzero(~line[start:end])
    if missing.size == 0:
        return True
    runs = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1)
    return max(len(run) for run in runs) <= gap


def _on_dimension_line(ink: np.ndarray, glyph: tuple[int, int, int, int]) -> str | None:
    """Where the glyph's dimension line runs, or None."""

    x0, y0, x1, y1 = glyph
    width, height = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    gap = max(2, height // 8)
    reach = int(max(LINE_REACH[0] * width, LINE_REACH[1] * height))
    near = int(LINE_NEAR * height)
    for y in [*range(y1 + 1, y1 + near), *range(y0 - near, y0)]:
        if 0 <= y < ink.shape[0] and _continuous(ink[y], cx - reach, cx + reach, gap):
            return f"horizontal line {y - y1:+d} px below" if y > y1 else f"horizontal line {y0 - y} px above"
    # A label set sideways reads along a vertical line.
    reach = int(max(LINE_REACH[0] * height, LINE_REACH[1] * width))
    near = int(LINE_NEAR * width) + 2
    for x in [*range(x1 + 1, x1 + near), *range(x0 - near, x0)]:
        if 0 <= x < ink.shape[1] and _continuous(ink[:, x], cy - reach, cy + reach, gap):
            return f"vertical line {x - x1:+d} px beside"
    return None


def _label_height(ink: np.ndarray, detections: Sequence[Detection]) -> float | None:
    """The sheet's label lettering height, off its toleranced labels' letters."""

    heights = []
    for detection in detections:
        if TOLERANCED_LABEL.match(detection.text.strip()):
            glyphs = _glyphs(ink, detection.box)
            if glyphs:
                first = min(glyphs, key=lambda g: g[0])
                heights.append(max(first[2] - first[0], first[3] - first[1]))
    return float(np.median(heights)) if heights else None


def letter_evidence(page: Image.Image, detections: Sequence[Detection]) -> list[dict[str, Any]]:
    """What each bare-letter detection is, from the geometry around it.

    ``verdict`` is ``dimension_line`` (a label on its dimension line),
    ``several_characters`` (the box holds more lettering than the one
    letter read: the reading is incomplete, the inspector decides),
    ``section_marker`` (no dimension line, and the sheet titles a section
    view with that letter), ``not_a_letter`` (not the size or shape of the
    sheet's lettering) or ``no_dimension_line`` (a letter nothing settles:
    the inspector decides). Only bare letters are judged; toleranced labels
    and section titles are what the judgement is measured against.
    """

    if not detections:
        return []
    ink = np.asarray(page.convert("L")) < 160
    sections: set[str] = set()
    for detection in detections:
        title = SECTION_TITLE.match(detection.text.strip())
        if title and title.group(1) == title.group(2):
            sections.add(title.group(1))
    reference = _label_height(ink, detections)

    results = []
    for detection in detections:
        text = detection.text.strip()
        if not LETTER_TEXT.match(text):
            continue
        glyphs = _glyphs(ink, detection.box)
        entry: dict[str, Any] = {"id": detection.id, "letter": text, "glyphBox": None}
        if not glyphs:
            entry.update(verdict="not_a_letter", evidence="No character-shaped ink in the box")
            results.append(entry)
            continue
        cx, cy = detection.box.x + detection.box.width / 2, detection.box.y + detection.box.height / 2
        glyph = min(glyphs, key=lambda g: abs((g[0] + g[2]) / 2 - cx) + abs((g[1] + g[3]) / 2 - cy))
        width, height = glyph[2] - glyph[0], glyph[3] - glyph[1]
        entry["glyphBox"] = LayoutBox(glyph[0], glyph[1], width, height)
        # Characters of lettering height in the box besides this one: the box
        # holds a longer text the reader returned only part of. On the app's
        # scan of 430011664806, "C±0.3" came back as "F" — on C's own
        # dimension line, so without this it linked as F.
        lettering = reference or height
        others = [
            g
            for g in glyphs
            if g is not glyph and LETTER_HEIGHT[0] * lettering <= (g[3] - g[1]) <= LETTER_HEIGHT[1] * lettering
        ]
        if others and LETTER_ASPECT[0] <= width / height <= LETTER_ASPECT[1]:
            entry.update(
                verdict="several_characters",
                evidence=f"The box holds {len(others) + 1} characters; the reading may be incomplete",
            )
        elif not LETTER_ASPECT[0] <= width / height <= LETTER_ASPECT[1]:
            entry.update(verdict="not_a_letter", evidence=f"Shaped {width}×{height} px, not like a letter")
        elif reference and not LETTER_HEIGHT[0] * reference <= height <= LETTER_HEIGHT[1] * reference:
            entry.update(
                verdict="not_a_letter",
                evidence=f"{height} px tall; the sheet's labels are {reference:.0f} px",
            )
        else:
            line = _on_dimension_line(ink, glyph)
            if line:
                entry.update(verdict="dimension_line", evidence=f"On a dimension line ({line})")
            elif text in sections:
                entry.update(
                    verdict="section_marker",
                    evidence=f"No dimension line, and the sheet has section {text}-{text}",
                )
            else:
                entry.update(verdict="no_dimension_line", evidence="No dimension line runs past it on both sides")
        results.append(entry)
    return results


# --------------------------------------------------------------------------
# Labels the scan did not read
#
# On 430011664806 at 250 dpi the app scan boxes about half of the 23 letter
# labels intact: "C±0.3" comes back as "±0.3" with its letter lost, bare H, G
# and F are often never boxed. The table says which labels to look for; every
# glyph of label height sitting on its dimension line is grown into its word
# and the word is read by the model (40 words, ~2 s on that sheet).

# Naming the sheet's labels steadies the reads (without it the crimp sheet's
# D_ISO came back "D_ISI" and lone F/G flipped between runs) but invites
# them on crops that hold none: see the leader rules in find_labels. The
# subscript example is neutral: "D_DR" as the example made the model read
# slanted strips on unrelated sheets as D_DR.
LABEL_PROMPT = """\
The image is a short text cropped from an engineering drawing: a dimension \
label or a dimension value. The sheet's dimension labels are {labels}. \
Transcribe exactly what is printed, as one line of plain text. Write a \
subscript after an underscore: X with the subscript AB is X_AB. Keep ± signs \
and decimal points as printed. If there is no text, reply NONE. Reply with the \
text only."""

NEUTRAL_LABEL_PROMPT = LABEL_PROMPT.replace(" The sheet's dimension labels are {labels}.", "")

FOUND_LABEL = re.compile(
    r"^([A-Za-z])(?:_([A-Za-z0-9]{1,4})|(\d{1,2}))?\s*"
    r"(?:±\s*(\d*[.,]?\d+)|\+\s*(\d*[.,]?\d+)\s*/?\s*-\s*(\d*[.,]?\d+))?$"
)
# A word: pieces no longer than this many label heights, this close together.
WORD_PIECE = 1.4
WORD_GAP = 0.7
WORD_PAD = 0.4
# Lettering this close along the row (label heights) makes the word a note's.
RUNNING_TEXT_GAP = 1.6
# Slanted leaders: 20–70° off level, letter pieces at least 0.4 label heights,
# 0.2–1.3 heights to one side of the line, runs split at 1.8 heights' gap.
LEADER_ANGLE = (20, 70)
LEADER_PIECE = 0.4
LEADER_NEAR = (0.2, 1.3)
LEADER_RUN_GAP = 1.8
LEADER_PAD = 0.6
LEADER_LINE_GAP = 0.25
# Numbered labels (D1, L2) are words the model either reads as a row of the
# table or does not, so their geometry can be looser than a lone letter's:
# the forging sheets print them a full text height off the line (L1: 2.2),
# or in a break in it with the line ends up to 3 heights away.
NUMBERED_LINE_NEAR = 2.5
BROKEN_LINE_GAP = 3.0


# This lettering draws C with square corners; the model reads it "[" about
# half the time on the crimp sheet. Mapped only where a column is named so.
LABEL_READ_ALIKE = {"[": "C", "(": "C"}


def label_key(label: str) -> str:
    """How a label is compared with a column heading: D_DR, DDR and d_dr agree."""

    return re.sub(r"[_\s]", "", label).upper()


def parse_found_label(reply: str) -> dict[str, Any] | None:
    """The label and tolerance a word's reading names, or None."""

    compact = re.sub(r"\+\s*/\s*-|\+\s*-(?=\s*\d)", "±", reply.strip())
    if compact[:1] in LABEL_READ_ALIKE:
        compact = LABEL_READ_ALIKE[compact[0]] + compact[1:]
    match = FOUND_LABEL.match(re.sub(r"\s+", " ", compact))
    if not match:
        return None
    letter, subscript, number, plus_minus, upper, lower = match.groups()
    label = f"{letter}_{subscript}" if subscript else letter + (number or "")
    tolerance = None
    if plus_minus:
        tolerance = f"±{plus_minus.replace(',', '.')}"
    elif upper and lower:
        tolerance = f"+{upper.replace(',', '.')}/-{lower.replace(',', '.')}"
    return {"label": label, "tolerance": tolerance}


# Tried from every letter: "L_Disc" holds the D_ISO reading "Disc".
SUBSCRIPT_TOKEN = re.compile(r"(?=([A-Za-z][_ ]?[A-Za-z0-9|]{1,4}))")
SUBSCRIPT_READ_ALIKE = str.maketrans({"1": "I", "|": "I", "5": "S", "0": "O"})


def _one_edit(left: str, right: str) -> bool:
    """At most one character substituted, inserted or deleted."""

    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) <= 1
    short, long_ = sorted((left, right), key=len)
    return any(long_[:i] + long_[i + 1 :] == short for i in range(len(long_)))


def _subscripted_column(reading: str, columns: Mapping[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The one subscripted column a slanted strip's reading names, anywhere
    in it, with one character past the first letter misread, missing or extra.

    Strips pick up neighbouring figures and read subscripts loosely: the
    crimp sheet's D_ISO came back "D_151", "1.1_D1sr", ".150_D151",
    "L_Disc", its D_DR as "D_nr" and "D_r".
    """

    named = set()
    for token in SUBSCRIPT_TOKEN.findall(reading):
        for end in range(2, len(token) + 1):
            got = re.sub(r"[_ ]", "", token[:end]).upper().translate(SUBSCRIPT_READ_ALIKE)
            for key, column in columns.items():
                if len(key) > 2 and len(got) >= 2 and got[0] == key[0] and _one_edit(got[1:], key[1:]):
                    named.add(column["label"])
    return next((c for c in columns.values() if c["label"] in named), None) if len(named) == 1 else None


def _label_line(
    ink: np.ndarray, glyph: tuple[int, int, int, int], turned: bool, near: float = LINE_NEAR, broken: bool = False
) -> str | None:
    """The dimension line a label glyph sits on, or None.

    Stricter than :func:`_on_dimension_line`: a label is printed on its line,
    so upright text needs the line below it and text turned to read upward
    the line on its right. The crimp sheet's section-cut B hangs under F's
    dimension line and is ruled out by this alone.

    ``near`` is how far the line may be, in text heights. ``broken`` also
    takes a line interrupted for the label ("◄── D3 ──►"): a run of line on
    both sides of it, level with the text or under it.
    """

    if turned:
        # The same question with the axes swapped.
        x0, y0, x1, y1 = glyph
        found = _label_line(ink.T, (y0, x0, y1, x1), False, near, broken)
        return found.replace("horizontal", "vertical").replace("below", "beside") if found else None
    x0, y0, x1, y1 = glyph
    width, height = x1 - x0, y1 - y0
    gap = max(2, height // 8)
    reach = int(max(LINE_REACH[0] * width, LINE_REACH[1] * height))
    cx = (x0 + x1) // 2
    for y in range(y1 + 1, y1 + int(near * height) + 2):
        if 0 <= y < ink.shape[0] and _continuous(ink[y], cx - reach, cx + reach, gap):
            return f"horizontal line {y - y1} px below"
    if broken:
        import cv2

        run, away = int(LINE_REACH[0] * height), int(BROKEN_LINE_GAP * height)
        top, bottom = max(0, y0 - height // 2), min(ink.shape[0], y1 + int(near * height))

        def runs(start: int, end: int) -> np.ndarray:
            """Per row: whether a stretch of line ``run`` long lies in it."""

            block = np.pad(ink[top:bottom, max(0, start) : max(0, end)].astype(np.uint8), ((0, 0), (run, run)))
            closed = cv2.morphologyEx(block, cv2.MORPH_CLOSE, np.ones((1, gap + 1), np.uint8))
            return cv2.erode(closed, np.ones((1, run), np.uint8)).any(axis=1)

        if (runs(x0 - away - run, x0 - 2) & runs(x1 + 2, x1 + away + run)).any():
            return "horizontal line broken for it"
    return None


def _grow_word(
    seed: tuple[int, int, int, int], pieces: Sequence[tuple[int, int, int, int]], turned: bool, height: float
) -> tuple[int, int, int, int]:
    """The seed glyph's whole word: pieces in line with it and close by."""

    across = (0, 2) if turned else (1, 3)
    along = (1, 3) if turned else (0, 2)
    box = list(seed)
    grown = True
    while grown:
        grown = False
        for piece in pieces:
            overlap = min(piece[across[1]], box[across[1]]) - max(piece[across[0]], box[across[0]])
            if overlap < 0.4 * min(piece[across[1]] - piece[across[0]], box[across[1]] - box[across[0]]):
                continue
            if max(piece[along[0]] - box[along[1]], box[along[0]] - piece[along[1]]) > WORD_GAP * height:
                continue
            merged = [min(box[0], piece[0]), min(box[1], piece[1]), max(box[2], piece[2]), max(box[3], piece[3])]
            if merged != box:
                box, grown = merged, True
    return box[0], box[1], box[2], box[3]


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _leader_strips(
    ink: np.ndarray, pieces: Sequence[tuple[int, int, int, int]], height: float
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Lettering set along slanted leaders, with the angle that levels it.

    The crimp sheet writes D_DR and D_ISO along 45° diameter leaders: the
    subscript sits more than half a letter from its D and its R touches the
    leader, so no grouping of pieces among themselves finds them. Each
    straight slanted line gathers the letter-size pieces running beside it.
    """

    import cv2

    segments = cv2.HoughLinesP(
        ink.astype(np.uint8) * 255,
        1,
        np.pi / 180,
        threshold=int(2 * height),
        minLineLength=int(3 * height),
        # PDF.js draws leaders thin and antialiased: they break up at the ink
        # threshold, and a 3 px gap lost two of the crimp sheet's four.
        maxLineGap=max(3, int(LEADER_LINE_GAP * height)),
    )
    letters = np.array(
        [p for p in pieces if LEADER_PIECE * height <= max(p[2] - p[0], p[3] - p[1])], dtype=float
    ).reshape(-1, 4)
    if segments is None or not len(letters):
        return []
    centres = np.c_[(letters[:, 0] + letters[:, 2]) / 2, (letters[:, 1] + letters[:, 3]) / 2]
    strips: dict[tuple[int, ...], tuple[tuple[int, int, int, int], float]] = {}
    for x1, y1, x2, y2 in (segment[0] for segment in segments):
        angle = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90
        if not LEADER_ANGLE[0] <= abs(angle) <= LEADER_ANGLE[1]:
            continue
        direction = np.array([x2 - x1, y2 - y1], dtype=float)
        length = float(np.hypot(*direction))
        direction /= length
        along = (centres - (x1, y1)) @ direction
        across = (centres - (x1, y1)) @ np.array([-direction[1], direction[0]])
        beside = (
            (np.abs(across) <= LEADER_NEAR[1] * height)
            & (np.abs(across) >= LEADER_NEAR[0] * height)
            & (along >= -2 * height)
            & (along <= length + 6 * height)
        )
        for side in (1, -1):
            chosen = sorted(np.flatnonzero(beside & (np.sign(across) == side)), key=lambda i: along[i])
            runs: list[list[int]] = []
            for index in chosen:
                if runs and along[index] - along[runs[-1][-1]] <= LEADER_RUN_GAP * height:
                    runs[-1].append(index)
                else:
                    runs.append([index])
            for run in runs:
                box = letters[run]
                strips[tuple(sorted(run))] = (
                    (int(box[:, 0].min()), int(box[:, 1].min()), int(box[:, 2].max()), int(box[:, 3].max())),
                    float(angle),
                )
    return list(strips.values())


def _in_running_text(
    word: tuple[int, int, int, int], pieces: Sequence[tuple[int, int, int, int]], turned: bool, height: float
) -> bool:
    """Whether lettering continues along the word's row past a space: the
    word is part of a note ("JIS B 0405", "DETAIL AREA C"), not a label on
    its own dimension line. Arrowheads are too flat to count."""

    across = (0, 2) if turned else (1, 3)
    along = (1, 3) if turned else (0, 2)
    for piece in pieces:
        if _overlaps(piece, word):
            continue
        if not LETTER_HEIGHT[0] * height <= piece[across[1]] - piece[across[0]] <= LETTER_HEIGHT[1] * height:
            continue
        overlap = min(piece[across[1]], word[across[1]]) - max(piece[across[0]], word[across[0]])
        if overlap < 0.5 * (piece[across[1]] - piece[across[0]]):
            continue
        if max(piece[along[0]] - word[along[1]], word[along[0]] - piece[along[1]]) <= RUNNING_TEXT_GAP * height:
            return True
    return False


def _boxed(ink: np.ndarray, word: tuple[int, int, int, int], turned: bool, height: float) -> bool:
    """Whether the word sits in a ruled cell — a rule over it and walls on
    both sides: a feature control frame's datum letter or a boxed datum,
    not a dimension label. Stacked dimension lines (the crimp sheet's
    serration view runs H, G and F 21 px apart) have the rule over the
    label but no walls."""

    x0, y0, x1, y1 = word
    near = int(LINE_NEAR * height)
    gap = max(2, int(height) // 8)

    def row(y: int, start: int, end: int) -> bool:
        return 0 <= y < ink.shape[0] and _continuous(ink[y], start, end, gap)

    def column(x: int, start: int, end: int) -> bool:
        return 0 <= x < ink.shape[1] and _continuous(ink[:, x], start, end, gap)

    if turned:
        lid = any(column(x, y0, y1) for x in range(x0 - near, x0))
        return lid and any(row(y, x0, x1) for y in range(y0 - near, y0)) and any(
            row(y, x0, x1) for y in range(y1 + 1, y1 + near)
        )
    lid = any(row(y, x0, x1) for y in range(y0 - near, y0))
    return lid and any(column(x, y0, y1) for x in range(x0 - near, x0)) and any(
        column(x, y0, y1) for x in range(x1 + 1, x1 + near)
    )


def _encloses(word: tuple[int, int, int, int], pieces: Sequence[tuple[int, int, int, int]]) -> bool:
    """Whether a piece of the word sits inside another: a circled or boxed
    mark (©, a note number in its triangle), not lettering."""

    inside = [p for p in pieces if p[0] >= word[0] and p[1] >= word[1] and p[2] <= word[2] and p[3] <= word[3]]
    return any(
        outer[0] < inner[0] and outer[1] < inner[1] and outer[2] > inner[2] and outer[3] > inner[3]
        for outer in inside
        for inner in inside
    )


def find_labels(
    page: Image.Image,
    table: DimensionTable,
    tables: Sequence[LayoutBox],
    detections: Sequence[Detection],
    config: vlm_reader.VlmConfig,
    usage: Usage,
    *,
    ask: Ask = _default_ask,
    cache: CellReadCache = CACHE,
) -> list[dict[str, Any]]:
    """Every printed label naming one of ``table``'s columns, in page pixels.

    Found from the page, not from the scan: the scan's detections only set
    the lettering height (the table's own header letters when the scan read
    no toleranced label). Words inside ``tables`` are table cells, not labels.
    """

    import cv2

    columns = {label_key(c["label"]): c for c in table.columns}
    if not columns:
        return []
    ink = np.asarray(page.convert("L")) < 160
    height = _label_height(ink, detections)
    if height is None:
        cells = {cell.id: cell for cell in table.lattice.cells}
        heights = [
            max(g[3] - g[1], g[2] - g[0])
            for c in table.columns
            if c["headerCellId"] in cells
            # Inset: on PDF.js renders the cell's own rules join the box.
            for g in _glyphs(ink, _inset(cells[c["headerCellId"]].box, CELL_INSET))[:1]
        ]
        if not heights:
            return []
        height = float(np.median(heights))

    numbered = all(len(key) >= 2 and key[-1].isdigit() for key in columns)
    near = NUMBERED_LINE_NEAR if numbered else LINE_NEAR
    # Bold raster lettering joins its characters: a seed may be the whole label.
    longest = max(len(key) for key in columns) if numbered else 1

    outside = ink.copy()
    for box in tables:
        outside[max(0, box.y) : box.y1, max(0, box.x) : box.x1] = False
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), 8)
    pieces = []
    seeds = []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < 3 or max(w, h) > WORD_PIECE * height * longest:
            continue
        piece = (x, y, x + w, y + h)
        pieces.append(piece)
        if area < 8:
            continue
        for turned, long_side, short_side in ((False, h, w), (True, w, h)):
            if (
                LETTER_HEIGHT[0] * height <= long_side <= LETTER_HEIGHT[1] * height
                and LETTER_ASPECT[0] <= short_side / long_side <= LETTER_ASPECT[1] * longest
            ):
                line = _label_line(ink, piece, turned, near, numbered)
                if line:
                    seeds.append((piece, turned, line))
                    break

    # (box, rotation that sets the text level, pad, evidence)
    words: list[tuple[tuple[int, int, int, int], float, float, str]] = []
    for seed, turned, line in seeds:
        word = _grow_word(seed, pieces, turned, height)
        if (
            _encloses(word, pieces)
            or _in_running_text(word, pieces, turned, height)
            or _boxed(ink, word, turned, height)
            or any(_overlaps(word, w[0]) for w in words)
        ):
            continue
        words.append((word, -90.0 if turned else 0.0, WORD_PAD, f"On a dimension line ({line})"))
    for strip, angle in _leader_strips(outside, pieces, height):
        if not _encloses(strip, pieces) and not any(_overlaps(strip, w[0]) for w in words):
            words.append((strip, angle, LEADER_PAD, f"Along a leader at {abs(angle):.0f}°"))

    prompt = LABEL_PROMPT.format(labels=", ".join(c["label"] for c in table.columns))
    slanted = [w for w in words if w[1] not in (0.0, -90.0)]

    def read(job: tuple[tuple[tuple[int, int, int, int], float, float, str], str]) -> str | None:
        ((x0, y0, x1, y1), angle, pad_share, _), asked = job
        pad = int(pad_share * height)
        crop = page.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad)).convert("L")
        if angle:
            crop = crop.rotate(angle, expand=True, fillcolor=255)
        crop = crop.filter(ImageFilter.MinFilter(CELL_THICKEN))
        key = cache.key(crop, config.model, asked)
        hit = cache.get(key)
        if hit is not None:
            usage.cached += 1
            return hit
        try:
            reply = ask(config, asked, [crop], 32, CELL_MIN_SHORT_SIDE)
        except vlm_reader.VlmError as error:
            logger.warning("label word unread: %s", error)
            usage.failed += 1
            return None
        usage.calls += 1
        text = _clean_cell_text(reply)
        cache.put(key, text)
        return text

    with ThreadPoolExecutor(max_workers=max(1, config.concurrency)) as pool:
        jobs = [(w, prompt) for w in words] + [(w, NEUTRAL_LABEL_PROMPT) for w in slanted]
        replies = list(pool.map(read, jobs))
    readings = replies[: len(words)]
    unprompted = dict(zip((id(w) for w in slanted), replies[len(words) :]))

    found = []
    for word, reading in zip(words, readings):
        box, angle, _pad, evidence = word
        if id(word) in unprompted:
            # Slanted strips are arbitrary crops: told the labels, the model
            # read "11" as J and a balloon beside "6.5" as D_DR or D_ISO on
            # sheets with none. Only subscripted labels are taken, and only
            # when the reading without the labels names the same one.
            column = _subscripted_column(reading or "", columns)
            plain = unprompted[id(word)] or ""
            if column is None or not (
                _subscripted_column(plain, columns) is column
                # Its letter alone, the subscript unread: still the model's own.
                or re.fullmatch(r"\W*([A-Za-z])\W*", plain) and plain.strip(" .,_-").upper() == column["label"][0].upper()
            ):
                continue
            parsed = {"label": column["label"], "tolerance": None}
        else:
            parsed = parse_found_label(reading or "")
            column = columns.get(label_key(parsed["label"])) if parsed else None
            if column is None:
                continue
        found.append(
            {
                "id": f"found:{len(found)}",
                "text": f"{column['label']}{parsed['tolerance'] or ''}",
                "reading": reading,
                "label": column["label"],
                "tolerance": parsed["tolerance"],
                "box": LayoutBox(box[0], box[1], box[2] - box[0], box[3] - box[1]),
                "angle": round(angle, 1),
                "evidence": evidence,
            }
        )
    return found


# --------------------------------------------------------------------------
# Serialisation for the API


def serialize_analysis(analysis: PageAnalysis, box: Callable[[LayoutBox], dict[str, float]]) -> dict[str, Any]:
    """The analysis in the client's coordinates and field names."""

    def candidate_dict(candidate: TableCandidate) -> dict[str, Any]:
        extraction = "not_read"
        if candidate.id == analysis.coordinate_candidate_id:
            extraction = "valid"
        for table in analysis.dimension_tables:
            if table.candidate_id == candidate.id:
                extraction = table.status
        if candidate.lattice is None:
            extraction = "no_structure"
        return {
            "id": candidate.id,
            "bbox": box(candidate.bbox),
            "source": candidate.source,
            "geometricConfidence": candidate.geometric_confidence,
            "kind": candidate.kind,
            "confidence": round(candidate.confidence, 2),
            "classifiedBy": candidate.classified_by,
            "headers": candidate.headers,
            "observations": candidate.observations,
            "classificationError": candidate.classification_error,
            "extraction": extraction,
        }

    def table_dict(table: DimensionTable) -> dict[str, Any]:
        used = {c["headerCellId"] for c in table.columns}
        used |= {r["cellId"] for r in table.rows}
        used |= {v["cellId"] for v in table.values if v["cellId"]}
        cells = [
            {
                "id": cell.id,
                "bbox": box(cell.box),
                "row": cell.row,
                "rowEnd": cell.row_end,
                "column": cell.column,
                "columnEnd": cell.column_end,
                "text": table.texts.get(cell.id, ""),
            }
            for cell in table.lattice.cells
            if cell.id in used
        ]
        return {
            "candidateId": table.candidate_id,
            "bbox": box(table.lattice.bbox),
            "keyHeader": table.key_header,
            "columns": [{"id": c["id"], "label": c["label"], "headerCellId": c["headerCellId"]} for c in table.columns],
            "rows": [
                {"id": r["id"], "partNumber": r["partNumber"], "rawText": r["rawText"], "cellId": r["cellId"]}
                for r in table.rows
            ],
            "values": table.values,
            "cells": cells,
            "validation": {"status": table.status, "issues": [i.to_dict() for i in table.issues]},
        }

    return {
        "enabled": True,
        "status": analysis.status,
        "message": analysis.message,
        "engine": analysis.engine,
        "fallbackReason": analysis.fallback_reason,
        "candidates": [candidate_dict(c) for c in analysis.candidates],
        "selectedCandidateId": analysis.selected_candidate_id,
        "coordinateCandidateId": analysis.coordinate_candidate_id,
        "coordinateSource": analysis.coordinate_source or (analysis.engine if analysis.coordinate_table is not None else ""),
        "dimensionTables": [table_dict(t) for t in analysis.dimension_tables],
        "letterEvidence": [
            {**entry, "glyphBox": box(entry["glyphBox"]) if entry.get("glyphBox") else None}
            for entry in analysis.letter_evidence
        ],
        "foundLabels": [{**entry, "box": box(entry["box"])} for entry in analysis.found_labels],
        "usage": {
            "modelCalls": analysis.usage.calls,
            "cachedReads": analysis.usage.cached,
            "failedCalls": analysis.usage.failed,
            "seconds": analysis.usage.seconds,
        },
    }


__all__ = [
    "FLAG",
    "CACHE",
    "CellReadCache",
    "DimensionTable",
    "PageAnalysis",
    "TableCandidate",
    "TableLattice",
    "analyze_page",
    "classify_candidates",
    "connection",
    "enabled",
    "extract_coordinate_table",
    "extract_dimension_table",
    "find_candidates",
    "find_labels",
    "lattice_from_rules",
    "letter_evidence",
    "Detection",
    "manual_candidate",
    "parse_classification",
    "read_cells_paddle",
    "read_cells_vlm",
    "serialize_analysis",
]
