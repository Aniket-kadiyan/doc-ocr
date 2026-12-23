#!/usr/bin/env python3
"""
EXPERIMENT: the saved runs of ``run_vlm_eval.py`` for one drawing, as an Excel
workbook and a marked-up PDF.

    uv run --no-project --with openpyxl --with pypdfium2 --with pillow \\
        python scripts/vlm_eval_report.py BS1801006.020

Reads every ``Model file runs/<drawing>/vlm_eval/*.json`` (or only the readers
named after the drawing) and writes, beside them:

    <drawing>_benchmark.xlsx   Summary (accuracy and time per reader),
                               Callouts (each expected callout, per reader),
                               Reads (every box each reader produced)
    <drawing>_benchmark.pdf    the drawing once per reader, each read boxed
                               and numbered as in the Reads sheet: green
                               accepted, orange sent to review
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pypdfium2 as pdfium
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont

BACKEND = Path(__file__).resolve().parent.parent
FIXTURES = BACKEND / "benchmarks" / "documents"

VERDICT_FILL = {
    "match": PatternFill("solid", fgColor="C6EFCE"),
    "partial": PatternFill("solid", fgColor="FFEB9C"),
    "miss": PatternFill("solid", fgColor="FFC7CE"),
}
ACCEPTED, REVIEW = (0, 140, 60), (230, 120, 0)


def _sheet(book: Workbook, title: str, header: list[str], rows: list[list]) -> None:
    sheet = book.create_sheet(title)
    sheet.append(header)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = "A2"
    for index, name in enumerate(header, start=1):
        longest = max([len(str(name))] + [len(str(row[index - 1] or "")) for row in rows])
        sheet.column_dimensions[get_column_letter(index)].width = min(max(longest + 2, 8), 44)


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    drawing, wanted = sys.argv[1], sys.argv[2:]
    fixture = json.loads((FIXTURES / f"{drawing}.json").read_text(encoding="utf-8"))
    root = next(p for p in BACKEND.parents if (p / "Model file runs").is_dir())
    folder = root / "Model file runs" / drawing / "vlm_eval"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    if wanted:
        runs = [run for run in runs if run["reader"] in wanted]
    if not runs:
        raise SystemExit(f"no saved runs for {wanted or 'any reader'} in {folder}")
    # PaddleOCR first: it is what the others are compared with.
    runs.sort(key=lambda run: (run["reader"] != "paddleocr", run["reader"]))

    book = Workbook()
    book.remove(book.active)

    summary = []
    for run in runs:
        totals, calls = run["report"]["totals"], run["calls"]
        summary.append(
            [
                run["reader"],
                totals["expected"],
                totals["matched"],
                totals["partial"],
                totals["missed"],
                round(totals["mean_percent"], 1),
                f"{totals['type_correct']}/{totals['type_total']}",
                totals["unexpected_detections"],
                len(run["review_candidates"]),
                round(run["seconds"], 1),
                calls.get("calls", 0),
                calls.get("failed", 0),
                calls.get("mean_seconds"),
                calls.get("p95_seconds"),
                calls.get("prompt_tokens"),
                calls.get("completion_tokens"),
            ]
        )
    _sheet(
        book,
        "Summary",
        [
            "Reader", "Expected callouts", "Matched", "Partial", "Missed", "Mean match %",
            "Type correct", "Unexpected reads", "Sent to review", "Scan seconds",
            "Model calls", "Failed calls", "Seconds per call", "p95 seconds per call",
            "Tokens in", "Tokens out",
        ],
        summary,
    )

    header = ["#", "Expected"]
    for run in runs:
        header += [f"{run['reader']} read", f"{run['reader']} verdict", f"{run['reader']} %"]
    rows = []
    for index, first in enumerate(runs[0]["report"]["items"]):
        row = [first["id"], first["expected"]]
        for run in runs:
            item = run["report"]["items"][index]
            row += [item["detected"] or "", item["verdict"], round(item["percent"], 1)]
        rows.append(row)
    _sheet(book, "Callouts", header, rows)
    sheet = book["Callouts"]
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            if cell.value in VERDICT_FILL:
                cell.fill = VERDICT_FILL[cell.value]

    reads, numbered = [], {}
    for run in runs:
        boxes = [(region, "accepted") for region in run["regions"]]
        boxes += [(region, "review") for region in run["review_candidates"]]
        numbered[run["reader"]] = boxes
        for number, (region, state) in enumerate(boxes, start=1):
            box = region["bbox"]
            reads.append(
                [
                    run["reader"], number, region.get("page", 1), region.get("text") or "",
                    region.get("label") or "", state, region.get("review_reason") or "",
                    region.get("confidence"), round(box["x"]), round(box["y"]),
                    round(box["width"]), round(box["height"]),
                ]
            )
    _sheet(
        book,
        "Reads",
        ["Reader", "Box", "Page", "Read", "Label", "State", "Review reason", "Confidence", "x", "y", "width", "height"],
        reads,
    )
    workbook_path = folder / f"{drawing}_benchmark.xlsx"
    book.save(workbook_path)

    # The drawing as it was scanned, once per reader.
    source = root / fixture["document"]
    scale = fixture.get("dpi", 250) / 72.0
    pdf = pdfium.PdfDocument(source)
    rendered = [pdf[i].render(scale=scale).to_pil().convert("RGB") for i in range(len(pdf))]
    pages = []
    for run, line in zip(runs, summary):
        for page_number, base in enumerate(rendered, start=1):
            size = max(base.width // 90, 18)
            font = ImageFont.load_default(size=size)
            band = size * 3
            page = Image.new("RGB", (base.width, base.height + band), "white")
            page.paste(base, (0, band))
            draw = ImageDraw.Draw(page)
            draw.text(
                (size, size),
                f"{drawing}   {run['reader']}   scan {line[9]} s   "
                f"matched {line[2]}, partial {line[3]}, missed {line[4]} of {line[1]}   "
                f"page {page_number}/{len(rendered)}",
                fill="black",
                font=font,
            )
            for number, (region, state) in enumerate(numbered[run["reader"]], start=1):
                if region.get("page", 1) != page_number:
                    continue
                box, colour = region["bbox"], ACCEPTED if state == "accepted" else REVIEW
                x, y = box["x"], box["y"] + band
                draw.rectangle((x, y, x + box["width"], y + box["height"]), outline=colour, width=max(size // 8, 2))
                label = str(number)
                left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                draw.rectangle((x, y - (bottom - top) - 8, x + (right - left) + 8, y), fill=colour)
                draw.text((x + 4, y - (bottom - top) - 6 - top), label, fill="white", font=font)
            pages.append(page)
    pdf_path = folder / f"{drawing}_benchmark.pdf"
    pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=fixture.get("dpi", 250))

    print(workbook_path)
    print(pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
