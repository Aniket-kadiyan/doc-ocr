"""Model-backed reference tables (OCR_VLM_REFERENCE_ENABLED); no model is loaded.

Tables are drawn here as ruled images, so detection and geometry run for
real. What a reader would say of each cell is supplied by position: the
model is replaced by a stub that answers for the cell under a crop, which is
exactly the contract — the model reads one cell, the geometry decides where
that reading belongs.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import reference_vlm as rv
import vlm_reader
from page_layout import LayoutBox
from reference_table import extract_grid_tables

CONFIG = vlm_reader.VlmConfig(api_key="test", model="stub-model", base_url="http://stub.invalid/v1", concurrency=4)


# ---------------------------------------------------------------------------
# Drawing tables


class Sheet:
    """A white page with ruled tables drawn on it, and what each cell says."""

    def __init__(self, width: int = 2600, height: int = 1800) -> None:
        self.image = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.texts: list[tuple[tuple[int, int, int, int], str]] = []

    def table(
        self,
        *,
        left: int,
        top: int,
        column_width: int,
        row_height: int,
        cells: list[tuple[int, int, int, int, str]],
    ) -> LayoutBox:
        """``cells`` are (row, row_end, column, column_end, text) in bands.

        Each cell is boxed on its own, so a merged cell simply has no rule
        through it. A non-empty cell gets a block of ink, so it is not
        skipped as blank.
        """

        right = bottom = 0
        for r0, r1, c0, c1, text in cells:
            x0, y0 = left + c0 * column_width, top + r0 * row_height
            x1, y1 = left + c1 * column_width, top + r1 * row_height
            self.draw.rectangle((x0, y0, x1, y1), outline="black", width=3)
            if text:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                self.draw.rectangle((cx - 9, cy - 6, cx + 9, cy + 6), fill="black")
            self.texts.append(((x0, y0, x1, y1), text))
            right, bottom = max(right, x1), max(bottom, y1)
        return LayoutBox(left, top, right - left, bottom - top)

    def text_at(self, box: LayoutBox) -> str:
        """What the cell holding the centre of ``box`` says."""

        cx, cy = box.x + box.width / 2, box.y + box.height / 2
        best = None
        for (x0, y0, x1, y1), text in self.texts:
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                area = (x1 - x0) * (y1 - y0)
                if best is None or area < best[0]:
                    best = (area, text)
        return best[1] if best else ""

    def reader(self, overrides: dict[str, str] | None = None, unread: set[str] = frozenset()):
        """A stand-in for :func:`reference_vlm.read_cells_vlm`."""

        def read(page, lattice, config, usage, **_kwargs):
            texts = {}
            for cell in lattice.cells:
                texts[cell.id] = self.text_at(cell.box)
            for label, text in (overrides or {}).items():
                for cell in lattice.cells:
                    if texts.get(cell.id) == label:
                        texts[cell.id] = text
            usage.calls += len(lattice.cells)
            return texts, {cell.id for cell in lattice.cells if self.text_at(cell.box) in unread}

        return read

    def paddle(self):
        """A stand-in for the pipeline's table recogniser: text by (row, column)."""

        def read(page, grid):
            return {(cell.row, cell.column): self.text_at(cell.box) for cell in grid.cells}

        return read


LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "R", "S", "T", "U"]


def dimension_table(
    sheet: Sheet,
    *,
    left: int = 100,
    top: int = 100,
    labels: list[str] = LABELS,
    parts: list[str] = ("1-100-1", "1-100-2", "1-200-1", "1-200-2"),
    groups: list[int] = (2, 2),
    header_at_bottom: bool = True,
    values: dict[str, list[str]] | None = None,
) -> LayoutBox:
    """A crimp-style table: ORDER-NO column, then one column per label whose
    values are merged across each group of part rows; the header under (or
    over) the body."""

    cells: list[tuple[int, int, int, int, str]] = []
    body = 0 if header_at_bottom else 1
    for index, part in enumerate(parts):
        cells.append((body + index, body + index + 1, 0, 1, part))
    row = body
    for group_index, size in enumerate(groups):
        for column, label in enumerate(labels, start=1):
            value = (values or {}).get(label, [f"{group_index + 1}.{column}"] * len(groups))[group_index]
            cells.append((row, row + size, column, column + 1, value))
        row += size
    header = row if header_at_bottom else 0
    cells.append((header, header + 1, 0, 1, "ORDER-NO."))
    for column, label in enumerate(labels, start=1):
        cells.append((header, header + 1, column, column + 1, label))
    return sheet.table(left=left, top=top, column_width=110, row_height=56, cells=cells)


def coordinate_table(sheet: Sheet, *, left: int, top: int) -> LayoutBox:
    rows = [("POINT", "X", "Y", "Z"), ("a", "0.0", "0.0", "0.0"), ("b", "0.0", "35.6", "6.9"), ("c", "12.5", "40.0", "6.9"), ("d", "20.0", "40.0", "0.0")]
    cells = [(r, r + 1, c, c + 1, text) for r, row in enumerate(rows) for c, text in enumerate(row)]
    return sheet.table(left=left, top=top, column_width=120, row_height=56, cells=cells)


def no_model(*_args, **_kwargs):
    raise AssertionError("the model must not be called")


def run(sheet: Sheet, monkeypatch, *, config=CONFIG, classify=None, reader=None, **kwargs) -> rv.PageAnalysis:
    """analyze_page with the model's two calls replaced."""

    if config is not None:
        monkeypatch.setattr(rv, "read_cells_vlm", reader or sheet.reader())

        def ask(cfg, prompt, images, max_tokens, min_short_side):
            if classify is None:
                raise AssertionError("classification was not expected")
            return classify(prompt)

        kwargs.setdefault("ask", ask)
    return rv.analyze_page(sheet.image, paddle_cells=sheet.paddle(), config=config, cache=rv.CellReadCache(), **kwargs)


def classify_as(*kinds: str):
    """A classifier answering for candidate 1, 2 … in turn."""

    def reply(prompt: str) -> str:
        number = int(re.search(r"Classify candidate (\d+)", prompt).group(1))
        kind = kinds[number - 1] if number - 1 < len(kinds) else "other"
        return json.dumps({"kind": kind, "confidence": 0.9, "headers": [], "observations": ""})

    return reply


def row_values(table: rv.DimensionTable) -> dict[str, dict[str, str | None]]:
    labels = {column["id"]: column["label"] for column in table.columns}
    out: dict[str, dict[str, str | None]] = {}
    for row in table.rows:
        out[row["partNumber"]] = {
            labels[value["columnId"]]: value["value"] for value in table.values if value["rowId"] == row["id"]
        }
    return out


# ---------------------------------------------------------------------------
# Detection


def test_a_table_wider_than_the_coordinate_cap_is_still_a_candidate():
    sheet = Sheet()
    box = dimension_table(sheet)
    # 19 ruled columns: the coordinate-table finder drops it on its cap.
    assert all(table.column_count <= 16 for table in extract_grid_tables(sheet.image))
    assert not any(abs(t.bbox.x - box.x) < 10 and t.column_count >= 19 for t in extract_grid_tables(sheet.image))

    candidates = rv.find_candidates(sheet.image)
    assert len(candidates) == 1
    lattice = candidates[0].lattice
    assert lattice is not None
    assert lattice.column_count == len(LABELS) + 1
    assert candidates[0].source == "ruled_grid"
    assert candidates[0].id == "T1"


def test_merged_cells_keep_their_span():
    sheet = Sheet()
    dimension_table(sheet, groups=(3, 1), parts=("P-1001", "P-1002", "P-1003", "P-2001"))
    lattice = rv.find_candidates(sheet.image)[0].lattice
    a_column = 1
    merged = lattice.cell_at(0, a_column)
    assert (merged.row, merged.row_end) == (0, 3)
    assert lattice.cell_at(2, a_column) is merged
    assert lattice.cell_at(3, a_column) is not merged


def test_several_tables_are_separate_candidates_largest_first():
    sheet = Sheet()
    dimension_table(sheet)
    coordinate_table(sheet, left=1700, top=1100)
    candidates = rv.find_candidates(sheet.image)
    assert [c.id for c in candidates] == ["T1", "T2"]
    assert candidates[0].bbox.width > candidates[1].bbox.width


def part_view(sheet: Sheet, *, left: int = 300, top: int = 300) -> LayoutBox:
    """An outline crossed by extension lines, dimensioned with arrowheads."""

    box = sheet.table(
        left=left, top=top, column_width=400, row_height=300,
        cells=[(r, r + 1, c, c + 1, "") for r in range(2) for c in range(2)],
    )
    for y in (top, top + 300, top + 600):
        for x in (left, left + 400):
            for tip, back in ((x, 1), (x + 400, -1)):
                sheet.draw.polygon([(tip, y), (tip + back * 30, y - 7), (tip + back * 30, y + 7)], fill="black")
    return box


def test_a_dimensioned_part_view_is_not_a_table():
    sheet = Sheet()
    view = part_view(sheet)
    assert [c for c in rv.find_candidates(sheet.image) if c.bbox.width > view.width // 2] == []
    # What the inspector draws is never second-guessed.
    assert rv.manual_candidate(sheet.image, view).lattice is not None


def test_only_proper_tables_are_returned(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet)
    coordinate_table(sheet, left=1700, top=1100)
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table", "other"))
    assert [c.id for c in analysis.candidates] == ["T1"]

    # Called a dimension table, but its cells do not read as one.
    empty = lambda page, lattice, config, usage, **_: ({c.id: "" for c in lattice.cells}, set())  # noqa: E731
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table", "revision_table"), reader=empty)
    assert [c.kind for c in analysis.candidates] == ["revision_table"]

    # Full of text the app cannot place: still a table to show.
    words = lambda page, lattice, config, usage, **_: ({c.id: "mm" for c in lattice.cells}, set())  # noqa: E731
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table", "revision_table"), reader=words)
    assert [c.kind for c in analysis.candidates] == ["dimension_table", "revision_table"]


def test_a_drawn_region_without_rules_has_no_structure(monkeypatch):
    sheet = Sheet()
    # Borderless "table": text blocks, no rules.
    for row in range(4):
        for column in range(4):
            sheet.draw.rectangle((300 + column * 120, 300 + row * 60, 318 + column * 120, 312 + row * 60), fill="black")
    analysis = run(sheet, monkeypatch, classify=classify_as("other"), region=LayoutBox(280, 280, 520, 280), kind_hint="dimension_table")
    assert analysis.status == "no_structure"
    assert analysis.candidates[0].source == "manual"
    assert analysis.candidates[0].lattice is None
    assert analysis.dimension_tables == []


def test_a_partially_ruled_frame_is_offered_as_a_candidate():
    sheet = Sheet()
    # One closed frame, ruled only under its header.
    sheet.draw.rectangle((400, 400, 1600, 1000), outline="black", width=3)
    sheet.draw.line((400, 470, 1600, 470), fill="black", width=3)
    for x in (700, 1000, 1300):
        sheet.draw.line((x, 400, x, 470), fill="black", width=3)
    candidates = rv.find_candidates(sheet.image)
    assert len(candidates) == 1
    frame = candidates[0]
    # The whole frame, not only its ruled header strip.
    assert frame.source == "outer_frame"
    assert frame.bbox.height > 500
    # Header cells kept; the unruled body is one cell per column band.
    assert frame.lattice.row_count == 2 and frame.lattice.column_count == 4


def test_a_table_stacked_on_another_is_not_widened_into_it():
    sheet = Sheet()
    # Two ruled tables of the same width, one on the other, inside one frame.
    for top in (300, 600):
        sheet.table(left=400, top=top, column_width=200, row_height=60, cells=[(r, r + 1, c, c + 1, "x") for r in range(3) for c in range(4)])
    sheet.draw.rectangle((400, 300, 1200, 780), outline="black", width=3)
    candidates = rv.find_candidates(sheet.image)
    assert all(c.source == "ruled_grid" for c in candidates)


# ---------------------------------------------------------------------------
# Extraction


def test_dimension_values_belong_to_every_part_their_cell_spans(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B", "K"], values={"A": ["4.0", "4.5"], "B": ["4.2", "4.7"], "K": ["21.0", "22.6"]})
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table"))
    assert analysis.status == "found"
    table = analysis.dimension_tables[0]
    assert table.status == "valid"
    assert table.key_header == "ORDER-NO."
    assert [c["label"] for c in table.columns] == ["A", "B", "K"]
    assert row_values(table) == {
        "1-100-1": {"A": "4.0", "B": "4.2", "K": "21.0"},
        "1-100-2": {"A": "4.0", "B": "4.2", "K": "21.0"},
        "1-200-1": {"A": "4.5", "B": "4.7", "K": "22.6"},
        "1-200-2": {"A": "4.5", "B": "4.7", "K": "22.6"},
    }
    # Both parts of a group point at the one merged cell.
    k = next(c["id"] for c in table.columns if c["label"] == "K")
    cells = {v["rowId"]: v["cellId"] for v in table.values if v["columnId"] == k}
    assert cells["row0"] == cells["row1"] != cells["row2"]


def test_header_above_the_body_is_read_the_same_way(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], header_at_bottom=False, values={"A": ["1.0", "2.0"], "B": ["3.0", "4.0"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert row_values(table)["1-200-2"] == {"A": "2.0", "B": "4.0"}


def test_an_unread_column_leaves_only_itself_empty(monkeypatch):
    """Column C's cells fail to read: nothing after C moves left."""

    sheet = Sheet()
    values = {"A": ["1.1", "2.1"], "B": ["1.2", "2.2"], "C": ["1.3", "2.3"], "D": ["1.4", "2.4"], "E": ["1.5", "2.5"]}
    dimension_table(sheet, labels=list(values), values=values)
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table"), reader=sheet.reader(unread={"1.3", "2.3"}))
    table = analysis.dimension_tables[0]
    assert table.status == "needs_review"
    got = row_values(table)["1-100-1"]
    assert got == {"A": "1.1", "B": "1.2", "C": None, "D": "1.4", "E": "1.5"}
    assert {i.code for i in table.issues} >= {"unread_value"}


def test_an_unreadable_header_is_an_error_not_a_lost_column(monkeypatch):
    sheet = Sheet()
    values = {"A": ["1.1", "2.1"], "B": ["1.2", "2.2"], "C": ["1.3", "2.3"]}
    dimension_table(sheet, labels=list(values), values=values)
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table"), reader=sheet.reader({"B": "["})).dimension_tables[0]
    assert [c["label"] for c in table.columns] == ["A", "C"]
    assert row_values(table)["1-100-1"] == {"A": "1.1", "C": "1.3"}
    assert "unread_header" in {i.code for i in table.issues}
    assert table.status == "needs_review"


def test_a_misread_value_is_reported_not_used(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], values={"A": ["4.0", "4.5"], "B": ["4.2", "4.7"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table"), reader=sheet.reader({"4.0": "4.○"})).dimension_tables[0]
    assert row_values(table)["1-100-1"]["A"] is None
    statuses = {v["status"] for v in table.values if v["value"] is None}
    assert statuses == {"non_numeric"}
    assert table.status == "needs_review"


def test_a_dash_is_a_blank_value_not_an_error(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], values={"A": ["4.0", "-"], "B": ["4.2", "4.7"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert row_values(table)["1-200-1"]["A"] is None
    assert {v["status"] for v in table.values if v["value"] is None} == {"blank"}
    assert table.status == "valid"


def test_part_numbers_follow_their_own_rows(monkeypatch):
    sheet = Sheet()
    parts = ("2-968859-3", "1-968859-3", "1-968859-1", "1-968857-3", "1-968857-2")
    dimension_table(sheet, labels=["A", "K"], parts=parts, groups=(3, 2), values={"A": ["4.5", "3.6"], "K": ["22.6", "21.0"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert [r["partNumber"] for r in table.rows] == list(parts)
    assert row_values(table)["1-968857-2"] == {"A": "3.6", "K": "21.0"}


def test_a_note_marker_before_a_part_number_is_dropped():
    assert rv._part_number("8 2-968859-3") == "2-968859-3"
    assert rv._part_number("1-968880-1") == "1-968880-1"
    assert rv._part_number("REV") is None
    assert rv._part_number("12") is None


def test_subscripted_labels_and_their_guard():
    assert rv._label("D_DR") == "D_DR"
    assert rv._label("D DR") == "D_DR"
    assert rv._label("K") == "K"
    assert rv._label("REV") is None
    assert rv._compound_label("DDR") == "D_DR"
    assert rv._compound_label("D|SO") == "D_ISO"
    assert rv._compound_label("WEIGHT") is None


def test_a_word_heading_a_column_of_words_is_not_a_dimension(monkeypatch):
    sheet = Sheet()
    labels = ["REV", "A", "B"]
    dimension_table(sheet, labels=labels, values={"REV": ["F", "E"], "A": ["1.0", "2.0"], "B": ["3.0", "4.0"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert [c["label"] for c in table.columns] == ["A", "B"]


def test_a_compound_heading_over_numbers_is_a_dimension(monkeypatch):
    sheet = Sheet()
    labels = ["A", "DDR", "B"]
    dimension_table(sheet, labels=labels, values={"A": ["1.0", "2.0"], "DDR": ["0.8", "0.9"], "B": ["3.0", "4.0"]})
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert [c["label"] for c in table.columns] == ["A", "D_DR", "B"]


def parameter_table(sheet: Sheet, *, view_columns: int = 0) -> LayoutBox:
    """A forging-sheet table: one dimension per row, value and tolerance
    beside it. ``view_columns`` rules that many columns' width of empty view
    into the same grid, as the cone sheet does."""

    rows = [
        ("Eccentricity", "-", "0.50 Max"),
        ("D1 (outer Dia.)", "218.90", "± 0.25"),
        ("D2 (Large bore)", "200.50", "± 0.25"),
        ("D4 (Flash OD)", "", "± 0.25"),
        ("L1 (Width)", "53.60", "+0.3/-0.1"),
    ]
    c = view_columns
    cells = [(0, 2, c, c + 1, "Parameters"), (0, 1, c + 1, c + 3, "Forged Dimension")]
    cells += [(1, 2, c + 1, c + 2, "Value"), (1, 2, c + 2, c + 3, "Tolerance")]
    for index, row in enumerate(rows, start=2):
        cells += [(index, index + 1, c + column, c + column + 1, text) for column, text in enumerate(row)]
    cells += [(7, 8, c, c + 1, "Bar Dia."), (7, 8, c + 1, c + 3, "80")]
    if view_columns:
        cells.append((0, 8, 0, c, ""))
    return sheet.table(left=100, top=100, column_width=130, row_height=56, cells=cells)


def test_a_table_with_one_dimension_per_row_is_read_with_its_tolerances(monkeypatch):
    sheet = Sheet()
    parameter_table(sheet)
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table"))
    assert analysis.status == "found"
    table = analysis.dimension_tables[0]
    assert table.status == "valid"
    assert [r["partNumber"] for r in table.rows] == ["Value"]
    # Rows that name no label are not dimensions of a view.
    assert [c["label"] for c in table.columns] == ["D1", "D2", "D4", "L1"]
    assert row_values(table) == {"Value": {"D1": "218.90", "D2": "200.50", "D4": None, "L1": "53.60"}}
    assert [v["tolerance"] for v in table.values] == ["±0.25", "±0.25", "±0.25", "+0.3/-0.1"]
    assert [v["status"] for v in table.values] == ["ok", "ok", "blank", "ok"]


def test_a_parameter_table_ruled_into_the_views_frame_is_cut_out_of_it(monkeypatch):
    sheet = Sheet()
    whole = parameter_table(sheet, view_columns=6)
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table"))
    table = analysis.dimension_tables[0]
    assert row_values(table)["Value"]["L1"] == "53.60"
    # The candidate is the table alone: the view beside it stays searchable.
    box = analysis.candidates[0].bbox
    assert abs(box.x - (whole.x + 6 * 130)) <= 4 and abs(box.width - 3 * 130) <= 8
    assert table.lattice.bbox == box


def test_lone_letters_beside_numbers_are_not_a_parameter_table():
    """The cone sheet's PDF.js render: the model read "A" off line fragments
    in the view, in one lattice column, with stray figures beside them."""

    sheet = Sheet()
    rows = [("A", "1"), ("A", "1"), ("Y", "2"), ("T", "3"), ("A", "4")]
    region = sheet.table(
        left=100, top=100, column_width=130, row_height=56,
        cells=[(r, r + 1, c, c + 1, text) for r, row in enumerate(rows) for c, text in enumerate(row)],
    )
    lattice = rv.manual_candidate(sheet.image, region).lattice
    texts = {cell.id: sheet.text_at(cell.box) for cell in lattice.cells}
    assert rv.extract_parameter_table("T1", lattice, texts) is None


def test_a_table_with_a_part_number_column_is_not_a_parameter_table(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B", "K"])
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert len(table.rows) == 4


def test_duplicate_part_numbers_are_flagged(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], parts=("1-100-1", "1-100-1", "1-200-1", "1-200-2"))
    table = run(sheet, monkeypatch, classify=classify_as("dimension_table")).dimension_tables[0]
    assert "duplicate_part_number" in {i.code for i in table.issues}
    assert table.status == "needs_review"


# ---------------------------------------------------------------------------
# Classification and choice


def test_coordinate_table_is_identified_with_the_existing_rules(monkeypatch):
    sheet = Sheet()
    coordinate_table(sheet, left=200, top=200)
    analysis = run(sheet, monkeypatch, classify=classify_as("coordinate_table"))
    assert analysis.status == "found"
    assert analysis.coordinate_table is not None
    assert [p.symbol for p in analysis.coordinate_table.points] == ["a", "b", "c", "d"]
    assert analysis.selected_candidate_id == analysis.coordinate_candidate_id == "T1"


def test_only_tables_classified_as_reference_tables_are_read(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet)  # the larger table: candidate 1
    coordinate_table(sheet, left=1700, top=1100)
    calls = []

    def reader(page, lattice, config, usage, **kwargs):
        calls.append(lattice.bbox)
        return sheet.reader()(page, lattice, config, usage)

    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table", "revision_table"), reader=reader)
    assert len(calls) == 1
    assert analysis.status == "found"
    assert [c.kind for c in analysis.candidates] == ["dimension_table", "revision_table"]
    assert analysis.coordinate_table is None


def test_two_valid_dimension_tables_ask_the_inspector(monkeypatch):
    sheet = Sheet(width=2600, height=2000)
    dimension_table(sheet, labels=["A", "B"], top=100)
    dimension_table(sheet, labels=["A", "B"], top=1000, parts=("2-100-1", "2-100-2", "2-200-1", "2-200-2"))
    analysis = run(sheet, monkeypatch, classify=classify_as("dimension_table", "dimension_table"))
    assert analysis.status == "ambiguous"
    assert analysis.selected_candidate_id is None
    assert len(analysis.dimension_tables) == 2


def test_low_confidence_everywhere_asks_the_inspector(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"])

    def unsure(prompt):
        return json.dumps({"kind": "dimension_table", "confidence": 0.2, "headers": [], "observations": ""})

    analysis = run(sheet, monkeypatch, classify=unsure)
    assert analysis.status == "needs_selection"
    assert analysis.message == rv.NEEDS_SELECTION_MESSAGE


def test_a_picked_candidate_is_read_whatever_it_was_classified_as(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"])
    analysis = run(sheet, monkeypatch, classify=classify_as("parts_list"), candidate_id="T1")
    assert analysis.status == "found"
    assert analysis.dimension_tables[0].candidate_id == "T1"
    assert analysis.candidates[0].classified_by == "geometry"


def test_a_drawn_region_is_read_as_the_inspector_says(monkeypatch):
    sheet = Sheet()
    box = dimension_table(sheet, labels=["A", "B"])
    region = LayoutBox(box.x - 6, box.y - 6, box.width + 12, box.height + 12)
    analysis = run(sheet, monkeypatch, classify=classify_as("other"), region=region, kind_hint="dimension_table")
    assert analysis.status == "found"
    candidate = analysis.candidates[0]
    assert (candidate.id, candidate.source, candidate.kind, candidate.classified_by) == ("M1", "manual", "dimension_table", "inspector")
    assert "Model classified it as other" in candidate.observations
    assert row_values(analysis.dimension_tables[0])["1-100-1"] == {"A": "1.1", "B": "1.2"}


def test_a_region_named_a_parts_list_is_recorded_not_read(monkeypatch):
    sheet = Sheet()
    box = dimension_table(sheet, labels=["A", "B"])
    analysis = run(
        sheet, monkeypatch, classify=classify_as("other"), region=LayoutBox(box.x - 6, box.y - 6, box.width + 12, box.height + 12),
        kind_hint="parts_list",
    )
    assert analysis.status == "classified_only"
    assert analysis.dimension_tables == []


# ---------------------------------------------------------------------------
# The model's replies and its absence


def test_classification_is_held_to_its_schema():
    good = rv.parse_classification('```json\n{"kind": "dimension_table", "confidence": 0.8, "headers": ["A"], "observations": "x"}\n```')
    assert good["kind"] == "dimension_table" and good["confidence"] == 0.8
    for bad in (
        "no json here",
        '{"kind": "table", "confidence": 0.8}',
        '{"kind": "dimension_table", "confidence": "high"}',
        '{"kind": "dimension_table", "confidence": 1.5}',
        '{"kind": "dimension_table", "confidence": true}',
        '{"kind": "dimension_table", "confidence": 0.5, "headers": "A B"}',
    ):
        with pytest.raises(ValueError):
            rv.parse_classification(bad)


def test_an_invalid_classification_falls_back_to_the_structure(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"])
    analysis = run(sheet, monkeypatch, classify=lambda prompt: "I think it is a table")
    candidate = analysis.candidates[0]
    assert candidate.classification_error.startswith("invalid response")
    # Unclassified, so its structure was tried and proved it.
    assert analysis.status == "found"
    assert (candidate.kind, candidate.classified_by) == ("dimension_table", "geometry")


def test_an_unreachable_model_reads_with_paddle(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], values={"A": ["4.0", "4.5"], "B": ["4.2", "4.7"]})
    monkeypatch.setattr(rv, "read_cells_vlm", no_model)

    def down(*_args):
        raise vlm_reader.VlmError("connection refused")

    analysis = rv.analyze_page(sheet.image, paddle_cells=sheet.paddle(), config=CONFIG, ask=down, cache=rv.CellReadCache())
    assert analysis.engine == "paddleocr"
    assert analysis.fallback_reason == "the model endpoint could not be reached"
    assert row_values(analysis.dimension_tables[0])["1-200-2"] == {"A": "4.5", "B": "4.7"}


def test_without_a_model_endpoint_paddle_reads_every_table(monkeypatch):
    sheet = Sheet()
    coordinate_table(sheet, left=200, top=200)
    monkeypatch.setattr(rv, "read_cells_vlm", no_model)
    analysis = rv.analyze_page(sheet.image, paddle_cells=sheet.paddle(), config=None, ask=no_model, cache=rv.CellReadCache())
    assert analysis.engine == "paddleocr"
    assert analysis.coordinate_table is not None
    assert analysis.candidates[0].classified_by == "geometry"


def test_cell_reads_are_cached_retried_and_failures_reported():
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], parts=("1-100-1", "1-100-2"), groups=(1, 1))
    lattice = rv.find_candidates(sheet.image)[0].lattice
    prompts = []

    def ask(config, prompt, images, max_tokens, min_short_side):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise vlm_reader.VlmError("timeout")
        if prompt == rv.CELL_PROMPT and len(prompts) == 2:
            return "NONE"
        return "1.5"

    cache = rv.CellReadCache()
    usage = rv.Usage()
    texts, failed = rv.read_cells_vlm(sheet.image, lattice, CONFIG.__class__(**{**CONFIG.__dict__, "concurrency": 1}), usage, ask=ask, cache=cache)
    assert len(failed) == 1 and usage.failed == 1
    assert rv.CELL_RETRY_PROMPT in prompts  # the NONE reply was asked again
    assert all(texts[cell] == "" for cell in failed)

    before = len(prompts)
    again = rv.Usage()
    rv.read_cells_vlm(sheet.image, lattice, CONFIG.__class__(**{**CONFIG.__dict__, "concurrency": 1}), again, ask=ask, cache=cache)
    # Everything answered the first time is now cached; only the failure is retried.
    assert again.cached >= len(texts) - len(failed) - 1
    assert len(prompts) - before <= 2


# ---------------------------------------------------------------------------
# The route


def _upload(image: Image.Image):
    from starlette.datastructures import UploadFile

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return UploadFile(file=buffer, filename="page.png")


class _Pipeline:
    def __init__(self, sheet: Sheet):
        self.sheet = sheet
        self.legacy_calls = 0

    def reference_points(self, image):
        self.legacy_calls += 1
        return {"table": None, "markers": [], "table_count": 0}

    def _read_table_cells(self, page, grid):
        return self.sheet.paddle()(page, grid)

    @staticmethod
    def reference_markers(page, reference, excluded):
        return []


def _call_route(monkeypatch, sheet: Sheet, **form):
    import main

    pipeline = _Pipeline(sheet)
    monkeypatch.setattr(main, "get_pipeline", lambda: pipeline)
    form.setdefault("display_scale", 1.0)
    form.setdefault("region", "")
    form.setdefault("table_kind", "")
    form.setdefault("candidate_id", "")
    form.setdefault("detections", "")
    result = asyncio.run(main.read_reference_points(file=_upload(sheet.image), **form))
    return result, pipeline


def test_route_with_the_flag_off_is_the_existing_pass(monkeypatch):
    monkeypatch.delenv(rv.FLAG, raising=False)
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"])
    result, pipeline = _call_route(monkeypatch, sheet)
    assert pipeline.legacy_calls == 1
    assert result == {"found": False, "tableCount": 0, "table": None, "unmatchedSymbols": []}


def test_route_with_the_flag_on_adds_the_analysis(monkeypatch):
    monkeypatch.setenv(rv.FLAG, "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"], values={"A": ["4.0", "4.5"], "B": ["4.2", "4.7"]})
    result, pipeline = _call_route(monkeypatch, sheet, display_scale=2.0)
    analysis = result["analysis"]
    assert result["found"] is False and result["table"] is None
    assert analysis["status"] == "found"
    assert analysis["engine"] == "paddleocr"
    assert analysis["fallbackReason"] == "no model endpoint is configured"
    table = analysis["dimensionTables"][0]
    assert [c["label"] for c in table["columns"]] == ["A", "B"]
    # Geometry comes back in annotation coordinates: half the submitted pixels.
    candidate = analysis["candidates"][0]
    assert candidate["bbox"]["x"] == pytest.approx(100 / 2, abs=2)
    assert pipeline.legacy_calls == 0  # a reference table was found


def test_route_runs_the_existing_pass_when_nothing_is_found(monkeypatch):
    monkeypatch.setenv(rv.FLAG, "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    sheet = Sheet()
    result, pipeline = _call_route(monkeypatch, sheet)
    assert pipeline.legacy_calls == 1
    assert result["analysis"]["status"] == "needs_selection"


def test_route_converts_a_drawn_region_to_page_pixels(monkeypatch):
    monkeypatch.setenv(rv.FLAG, "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    sheet = Sheet()
    box = dimension_table(sheet, labels=["A", "B"])
    scale = 2.0
    region = json.dumps({"x": (box.x - 6) / scale, "y": (box.y - 6) / scale, "width": (box.width + 12) / scale, "height": (box.height + 12) / scale})
    result, pipeline = _call_route(monkeypatch, sheet, display_scale=scale, region=region, table_kind="dimension_table")
    analysis = result["analysis"]
    assert analysis["status"] == "found"
    manual = analysis["candidates"][0]
    assert manual["source"] == "manual" and manual["classifiedBy"] == "inspector"
    assert manual["bbox"]["x"] == pytest.approx((box.x - 6) / scale, abs=1)
    assert pipeline.legacy_calls == 0


def test_route_rejects_a_bad_region_or_kind(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setenv(rv.FLAG, "1")
    sheet = Sheet(400, 400)
    for form in ({"region": "{not json"}, {"region": json.dumps({"x": 1, "y": 1, "width": 1, "height": 1})}, {"table_kind": "spreadsheet"}):
        with pytest.raises(HTTPException) as error:
            _call_route(monkeypatch, sheet, **form)
        assert error.value.status_code == 422


def test_the_value_reader_flag_does_not_switch_this_pass(monkeypatch):
    monkeypatch.setenv("OCR_VLM_READ_ENABLED", "1")
    monkeypatch.delenv(rv.FLAG, raising=False)
    assert rv.enabled() is False
    monkeypatch.setenv(rv.FLAG, "on")
    monkeypatch.delenv("OCR_VLM_READ_ENABLED", raising=False)
    monkeypatch.setenv("OCR_VLM_API_KEY", "k")
    monkeypatch.setenv("OCR_VLM_BASE_URL", "http://ours/v1")
    monkeypatch.setenv("OCR_VLM_MODEL", "m")
    assert rv.enabled() is True
    assert vlm_reader.current() is None
    assert rv.connection() is not None


# ---------------------------------------------------------------------------
# The sheet that motivated this: 430011664806


DRAWING = Path(__file__).resolve().parents[3] / "Docs" / "Minda" / "430011664806.pdf"
TRUTH = Path(__file__).resolve().parent / "benchmarks" / "reference_tables" / "430011664806.json"


@pytest.fixture(scope="module")
def crimp_sheet():
    if not DRAWING.exists():
        pytest.skip(f"{DRAWING} is not on this machine")
    import pypdfium2

    document = pypdfium2.PdfDocument(str(DRAWING))
    return document[0].render(scale=300 / 72).to_pil().convert("RGB")


def test_crimp_sheet_geometry(crimp_sheet):
    """The ruled-grid finder misses this table; the candidates do not, and the
    lattice holds the letter-header row as cells of its own."""

    assert all(table.column_count < 20 for table in extract_grid_tables(crimp_sheet))
    candidates = rv.find_candidates(crimp_sheet)
    table = max(candidates, key=lambda c: c.bbox.width * c.bbox.height)
    lattice = table.lattice
    assert lattice.column_count >= 22 and lattice.row_count >= 35
    # 32 order-number rows, each a cell of its own in one column.
    single = [c for c in lattice.cells if c.column == 1 and c.row_end - c.row == 1]
    assert len(single) >= 32
    # The header letters sit in single-column cells under the spanning captions.
    header_cells = [c for c in lattice.cells if c.row >= lattice.row_count - 4 and c.column_end - c.column == 1]
    assert len(header_cells) >= 15


def test_crimp_sheet_extraction_against_the_truth(crimp_sheet):
    """Live model only: OCR_VLM_REFERENCE_TEST_URL=http://localhost:8765/v1 and OCR_VLM_API_KEY."""

    import os

    url = os.environ.get("OCR_VLM_REFERENCE_TEST_URL")
    key = os.environ.get("OCR_VLM_API_KEY")
    if not (url and key):
        pytest.skip("no live model endpoint for the reference test")
    config = vlm_reader.VlmConfig(
        api_key=key, model=os.environ.get("OCR_VLM_MODEL", "qwen3vl-8b-gdt2"), base_url=url, concurrency=16
    )
    analysis = rv.analyze_page(crimp_sheet, paddle_cells=no_model, config=config, cache=rv.CellReadCache())
    assert analysis.status == "found"
    table = next(t for t in analysis.dimension_tables if t.candidate_id == analysis.selected_candidate_id)
    truth = json.loads(TRUTH.read_text())
    got = row_values(table)
    assert [c["label"] for c in table.columns] == truth["columns"]
    expected = {part: dict(zip(truth["columns"], group["values"])) for group in truth["groups"] for part in group["parts"]}
    assert got == expected


# ---------------------------------------------------------------------------
# Bare letters


def _letter_sheet():
    """A dimension label H on its line, a section-cut B on a short arrow, a
    blob the size of a letter's box, and a toleranced label for scale."""

    sheet = Sheet(1400, 900)
    d = sheet.draw
    def letter(x, y):  # a 14×30 px capital-shaped glyph: a box outline
        d.rectangle((x, y, x + 14, y + 30), outline="black", width=3)
    # H on a dimension line running 200 px each way
    letter(400, 200)
    d.line((207, 238, 621, 238), fill="black", width=2)
    # B over a short section arrow reaching one side only
    letter(700, 200)
    d.line((640, 238, 712, 238), fill="black", width=3)
    d.polygon([(712, 232), (730, 238), (712, 244)], fill="black")
    # a geometry fragment four times the lettering's height
    d.rectangle((1000, 150, 1030, 270), outline="black", width=3)
    # K±0.5 for the sheet's lettering height
    letter(400, 500); d.text((420, 505), "±0.5", fill="black")
    return sheet


def test_bare_letters_are_judged_by_their_geometry():
    sheet = _letter_sheet()
    detections = [
        rv.Detection("h", "H", LayoutBox(390, 190, 34, 50)),
        rv.Detection("b", "B", LayoutBox(690, 190, 34, 50)),
        rv.Detection("frag", "D", LayoutBox(995, 145, 40, 130)),
        rv.Detection("k", "K±0.5", LayoutBox(395, 495, 80, 40)),
        rv.Detection("title", "B-B", LayoutBox(1200, 50, 80, 40)),
    ]
    verdicts = {e["id"]: e["verdict"] for e in rv.letter_evidence(sheet.image, detections)}
    assert verdicts == {"h": "dimension_line", "b": "section_marker", "frag": "not_a_letter"}


def test_a_letter_with_no_line_and_no_section_title_is_left_to_the_inspector():
    sheet = _letter_sheet()
    out = rv.letter_evidence(sheet.image, [rv.Detection("b", "B", LayoutBox(690, 190, 34, 50))])
    assert out[0]["verdict"] == "no_dimension_line"


def test_crimp_sheet_letters_against_the_truth():
    """The scanner's own letter detections on 430011664806, judged at its 250 dpi."""

    if not DRAWING.exists():
        pytest.skip(f"{DRAWING} is not on this machine")
    import pypdfium2

    fixture = json.loads(TRUTH.read_text())["scan_letters"]
    page = pypdfium2.PdfDocument(str(DRAWING))[0].render(scale=fixture["dpi"] / 72).to_pil().convert("RGB")
    detections = [
        rv.Detection(item["id"], item["text"], LayoutBox(*(int(round(item["bbox"][k])) for k in ("x", "y", "width", "height"))))
        for item in fixture["items"]
    ]
    got = {e["id"]: e["verdict"] for e in rv.letter_evidence(page, detections)}
    expected = {item["id"]: item["truth"] for item in fixture["items"] if item["truth"]}
    assert {k: got[k] for k in expected} == expected


# ---------------------------------------------------------------------------
# Labels found from the table's headings


def _columns_table(*labels):
    from types import SimpleNamespace

    return SimpleNamespace(
        columns=[{"id": f"c{i}", "label": label, "headerCellId": ""} for i, label in enumerate(labels)],
        lattice=SimpleNamespace(cells=[]),
    )


def _find(sheet, reply, *, tables=(), labels=("H", "D_DR")):
    scale = rv.Detection("scale", "K±0.5", LayoutBox(1200, 800, 70, 40))
    return rv.find_labels(
        sheet.image,
        _columns_table(*labels),
        list(tables),
        [scale],
        vlm_reader.VlmConfig(api_key="k", model="m", base_url="http://x", concurrency=1),
        rv.Usage(),
        ask=lambda *_: reply,
        cache=rv.CellReadCache(),
    )


def _label_sheet():
    """One label on its dimension line, and the look-alikes that are not."""

    sheet = Sheet(1400, 900)
    d = sheet.draw

    def letter(x, y):  # a 14×30 px capital-shaped glyph
        d.rectangle((x, y, x + 14, y + 30), outline="black", width=3)

    letter(1200, 805)  # the K of the scale detection's K±0.5
    # H on its dimension line
    letter(400, 200)
    d.line((207, 238, 621, 238), fill="black", width=2)
    # a section letter hanging under another dimension's line
    letter(800, 200)
    d.line((700, 192, 900, 192), fill="black", width=2)
    # "JIS B 0405": a letter of an underlined note, a word's space from the next
    for x in (1000, 1040, 1062):
        letter(x, 200)
    d.line((960, 238, 1110, 238), fill="black", width=2)
    # a datum letter in a feature control frame's cell
    letter(400, 500)
    d.rectangle((300, 492, 520, 540), outline="black", width=2)
    d.line((390, 492, 390, 540), fill="black", width=2)
    d.line((424, 492, 424, 540), fill="black", width=2)
    # a letter on a line inside a table
    letter(800, 500)
    d.line((700, 538, 900, 538), fill="black", width=2)
    return sheet


def test_a_label_is_found_on_its_dimension_line_and_nowhere_else():
    found = _find(_label_sheet(), "H", tables=[LayoutBox(680, 450, 260, 120)])
    assert [(f["label"], f["box"].x, f["box"].y) for f in found] == [("H", 400, 200)]
    assert found[0]["angle"] == 0.0 and "dimension line" in found[0]["evidence"]


def test_a_reading_that_names_no_column_is_not_a_label():
    assert _find(_label_sheet(), "4.2±0.3") == []
    assert _find(_label_sheet(), "NONE") == []


def _numbered_sheet():
    """Forging-sheet labels: joined bold lettering, set well off the line or
    in a break in it."""

    sheet = Sheet(1400, 900)
    d = sheet.draw
    d.rectangle((1200, 805, 1214, 835), outline="black", width=3)  # the scale detection's K

    def word(x, y):  # "D4" as one 50×30 px blob
        d.rectangle((x, y, x + 50, y + 30), fill="black")

    word(400, 200)  # a full text height above its line
    d.line((200, 262, 650, 262), fill="black", width=2)
    word(400, 500)  # in a break in its line
    d.line((200, 515, 360, 515), fill="black", width=2)
    d.line((490, 515, 650, 515), fill="black", width=2)
    word(1000, 300)  # a word with no line at all
    return sheet


def test_numbered_labels_are_found_off_their_line_and_in_a_break_in_it():
    found = _find(_numbered_sheet(), "D4", labels=("D1", "D4", "L1"))
    assert [(f["label"], f["box"].x, f["box"].y) for f in found] == [("D4", 400, 200), ("D4", 400, 500)]
    assert "broken" in found[1]["evidence"]


def test_lone_letters_keep_their_strict_line_rule():
    """The looser geometry is for numbered labels only."""

    assert _find(_numbered_sheet(), "H", labels=("H", "K")) == []


def _leader_sheet():
    """Two letter-sized glyphs beside a 45° leader, as the crimp sheet sets D_DR."""

    sheet = Sheet(1400, 900)
    d = sheet.draw
    d.rectangle((1200, 805, 1214, 835), outline="black", width=3)  # scale K
    d.line((200, 200, 600, 600), fill="black", width=2)
    for x, y in ((430, 395), (462, 427)):
        d.rectangle((x, y, x + 20, y + 20), outline="black", width=3)
    return sheet


def test_a_subscripted_label_along_a_slanted_leader_is_found():
    found = _find(_leader_sheet(), "D_DR")
    assert [f["label"] for f in found] == ["D_DR"]
    assert 40 <= abs(found[0]["angle"]) <= 50


def test_a_lone_letter_along_a_slanted_leader_is_not_trusted():
    # What the model made of "11" and "4" on sheets without labels.
    assert _find(_leader_sheet(), "H") == []


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("B±0.3", ("B", "±0.3")),
        ("C ±0.3", ("C", "±0.3")),
        ("[ ±0.3", ("C", "±0.3")),
        ("K+0.5/-0.2", ("K", "+0.5/-0.2")),
        ("K +/- 0,5", ("K", "±0.5")),
        ("D_DR", ("D_DR", None)),
        ("D4", ("D4", None)),
        ("a", ("a", None)),
        ("4.2±0.3", None),
        ("0.3", None),
        ("COPYRIGHT", None),
    ],
)
def test_found_label_readings(reply, expected):
    parsed = rv.parse_found_label(reply)
    assert (parsed and (parsed["label"], parsed["tolerance"])) == expected or (parsed is None and expected is None)


def test_crimp_sheet_labels_are_all_found():
    """Live model only: every one of the 23 labels, with no scan detections to go on."""

    import os
    from collections import Counter

    url = os.environ.get("OCR_VLM_REFERENCE_TEST_URL")
    key = os.environ.get("OCR_VLM_API_KEY")
    if not (url and key):
        pytest.skip("no live model endpoint for the reference test")
    if not DRAWING.exists():
        pytest.skip(f"{DRAWING} is not on this machine")
    import pypdfium2

    page = pypdfium2.PdfDocument(str(DRAWING))[0].render(scale=250 / 72).to_pil().convert("RGB")
    config = vlm_reader.VlmConfig(
        api_key=key, model=os.environ.get("OCR_VLM_MODEL", "qwen3vl-8b-gdt2"), base_url=url, concurrency=16
    )
    analysis = rv.analyze_page(page, paddle_cells=no_model, config=config, cache=rv.CellReadCache())
    table = next(t for t in analysis.dimension_tables if t.candidate_id == analysis.selected_candidate_id)
    found = rv.find_labels(
        page, table, [c.bbox for c in analysis.candidates], [], config, rv.Usage(), cache=rv.CellReadCache()
    )
    truth = json.loads(TRUTH.read_text())["drawing_labels"]["per_view"]
    expected = Counter(re.match(r"[A-Z](?:_[A-Z]+)?", label).group() for view in truth.values() for label in view)
    assert Counter(f["label"] for f in found) == expected


# ---------------------------------------------------------------------------
# Cache and coordinate policy


def test_the_read_cache_survives_a_restart(tmp_path):
    path = str(tmp_path / "cache.sqlite")
    image = Image.new("L", (20, 10), 255)
    first = rv.CellReadCache(path=path)
    key = first.key(image, "model", "prompt")
    first.put(key, "4.0")
    second = rv.CellReadCache(path=path)  # a fresh process
    assert second.get(key) == "4.0"
    assert second.get(second.key(image, "other-model", "prompt")) is None
    assert (second.hits, second.misses) == (1, 1)


def test_crop_settings_are_part_of_the_cache_key(monkeypatch):
    image = Image.new("L", (20, 10), 255)
    before = rv.CellReadCache.key(image, "m", "p")
    monkeypatch.setattr(rv, "CELL_MIN_SHORT_SIDE", rv.CELL_MIN_SHORT_SIDE + 1)
    assert rv.CellReadCache.key(image, "m", "p") != before


def test_classification_is_cached(monkeypatch):
    sheet = Sheet()
    dimension_table(sheet, labels=["A", "B"])
    cache = rv.CellReadCache()
    calls = []

    def ask(cfg, prompt, images, max_tokens, min_short_side):
        calls.append(prompt)
        return classify_as("dimension_table")(prompt)

    monkeypatch.setattr(rv, "read_cells_vlm", sheet.reader())
    for _ in range(2):
        rv.analyze_page(sheet.image, paddle_cells=sheet.paddle(), config=CONFIG, ask=ask, cache=cache)
    assert len(calls) == 1


def test_route_prefers_the_existing_coordinate_pass(monkeypatch):
    """With the flag on, a coordinate table the PaddleOCR pass reads is the
    one returned, even when the model also read one."""

    monkeypatch.setenv(rv.FLAG, "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    sheet = Sheet()
    coordinate_table(sheet, left=200, top=200)
    from reference_table import ReferencePoint, ReferenceTable

    legacy_table = ReferenceTable(
        bbox=LayoutBox(1, 1, 2, 2), axes=("X", "Y"), name_header="P", header_box=LayoutBox(1, 1, 2, 2),
        points=(ReferencePoint("z", (("X", "9"), ("Y", "9")), LayoutBox(1, 1, 2, 2), LayoutBox(1, 1, 2, 2)),),
    )

    import main

    pipeline = _Pipeline(sheet)
    pipeline.reference_points = lambda image: {"table": legacy_table, "markers": [], "table_count": 1}
    monkeypatch.setattr(main, "get_pipeline", lambda: pipeline)
    result = asyncio.run(
        main.read_reference_points(file=_upload(sheet.image), display_scale=1.0, region="", table_kind="", candidate_id="", detections="")
    )
    assert [p["symbol"] for p in result["table"]["points"]] == ["z"]
    assert result["analysis"]["coordinateSource"] == "paddleocr"


def test_route_judges_the_letters_it_is_sent(monkeypatch):
    monkeypatch.setenv(rv.FLAG, "1")
    monkeypatch.delenv("OCR_VLM_API_KEY", raising=False)
    sheet = _letter_sheet()
    sent = json.dumps([{"id": "h", "text": "H", "bbox": {"x": 195, "y": 95, "width": 17, "height": 25}}])
    result, _ = _call_route(monkeypatch, sheet, display_scale=2.0, detections=sent)
    evidence = result["analysis"]["letterEvidence"]
    assert evidence[0]["verdict"] == "dimension_line"
    assert evidence[0]["glyphBox"]["x"] == pytest.approx(200, abs=3)  # back in annotation coordinates
