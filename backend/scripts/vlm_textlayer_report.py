#!/usr/bin/env python3
"""
EXPERIMENT: the saved runs of ``run_vlm_textlayer_eval.py`` as a marked-up PDF.

    .venv/bin/python scripts/vlm_textlayer_report.py \\
        --reader paddleocr --reader QuantTrio/Qwen3-VL-32B-Instruct-AWQ \\
        Docs/Drawings/P0001.pdf Docs/Drawings/P0002.pdf

A summary page, then each drawing once per reader. Every callout printed in
the drawing's text layer is boxed where it is printed and the reader's text is
written above it:

    green   read exactly as printed
    blue    the whole callout read where the text layer holds it in pieces
            (dual units, a frame's symbol, a fit and its limits)
    red     read differently
    grey    the detector did not box it

A scanned drawing has no text layer; with two readers, each is set against
the other instead: green the same text, red different, grey only one of
them boxed it.

``×``/``x``, spacing and minute marks do not count as differences. Written to
``Model file runs/<--out>/`` as one PDF for all drawings, and one per drawing
in its ``vlm_eval`` folder.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import pypdfium2 as pdfium  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from scripts.run_vlm_eval import runs_dir  # noqa: E402
from benchmarks.scoring import similarity  # noqa: E402
from scripts.run_vlm_textlayer_eval import DPI, OVERLAP, _overlap, compare  # noqa: E402

FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
COLOURS = {
    "exact": (0, 150, 60),
    "whole": (30, 100, 220),
    "different": (215, 30, 30),
    "not boxed": (140, 140, 140),
}
LEGEND = {
    "exact": "read exactly",
    "whole": "whole callout read (text layer splits it)",
    "different": "read differently",
    "not boxed": "not boxed by the detector",
}


# A scanned drawing has no text layer: each reader is set against the other.
AGREEMENT = {
    "exact": "same text as the other reader",
    "whole": "holds the other reader's text and more",
    "different": "different from the other reader",
    "not boxed": "the other reader has no box here",
}


def agreement(found: dict, other: dict) -> list[dict]:
    """Each box ``found`` holds, with the other reader's best read over it."""
    theirs = list(other["regions"]) + list(other["review_candidates"])
    rows = []
    for region in list(found["regions"]) + list(found["review_candidates"]):
        read = region.get("text") or ""
        over = [r for r in theirs if _overlap(region["bbox"], r["bbox"]) >= OVERLAP]
        best = max(over, key=lambda r: similarity(read, r.get("text") or ""), default=None)
        rows.append(
            {
                "printed": (best.get("text") or "") if best else "",
                "read": read,
                "bbox": region["bbox"],
                "verdict": "match" if best else "alone",
            }
        )
    return rows


def _folded(text: str) -> str:
    text = text.upper().replace("X", "×").replace("⌀", "Ø").replace("Φ", "Ø").replace("•", "●")
    return re.sub(r"[\s'′’]+", "", text)


def outcome(row: dict) -> str:
    if row["verdict"] in ("not boxed", "alone"):
        return "not boxed"
    printed, read = _folded(row["printed"]), _folded(row["read"])
    if printed == read:
        return "exact"
    return "whole" if printed and printed in read else "different"


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def drawing_page(base: Image.Image, title: str, rows: list[dict], legend: dict = LEGEND) -> Image.Image:
    size = max(base.width // 150, 14)
    band = size * 5
    page = Image.new("RGB", (base.width, base.height + band), "white")
    page.paste(base, (0, band))
    draw = ImageDraw.Draw(page)
    draw.text((size, size // 2), title, fill="black", font=_font(int(size * 1.5)))
    x = size
    for key, text in legend.items():
        count = sum(outcome(row) == key for row in rows)
        label = f"■ {text}: {count}"
        draw.text((x, size * 3), label, fill=COLOURS[key], font=_font(size))
        x += int(draw.textlength(label, font=_font(size))) + size * 3
    font = _font(size)
    for row in rows:
        colour = COLOURS[outcome(row)]
        box = row["bbox"]
        left, top = box["x"], box["y"] + band
        draw.rectangle((left, top, left + box["width"], top + box["height"]), outline=colour, width=max(size // 6, 2))
        label = row["read"] if row["verdict"] != "not boxed" else "—"
        if outcome(row) == "different" and row["read"]:
            word = "other" if legend is AGREEMENT else "printed"
            label = f"{row['read']}  ({word} {row['printed'] or 'blank'})"
        label = " / ".join(part for part in label.splitlines() if part.strip())
        width = draw.textlength(label, font=font)
        draw.rectangle((left, top - size - 6, left + width + 8, top), fill=colour)
        draw.text((left + 4, top - size - 4), label, fill="white", font=font)
    return page


COLUMNS = (
    ("drawing", 0), ("reader", 14), ("printed", 31), ("boxed", 37), ("exact", 43), ("whole", 49),
    ("different", 55), ("not boxed", 62), ("scan_seconds", 70), ("model_seconds", 77), ("model_calls", 85),
)


def summary_page(width: int, height: int, lines: list[dict]) -> Image.Image:
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)
    size = max(width // 110, 16)
    font = _font(size)

    def row(y: int, values: dict, bold: bool = False) -> None:
        for key, at in COLUMNS:
            text = str(values.get(key, ""))
            draw.text((size * (2 + at), y), text[: 18 if key == "drawing" else 24], fill="black", font=_font(int(size * 1.1)) if bold else font)

    draw.text(
        (size * 2, size * 2),
        "Callout reads: Qwen vs PaddleOCR, scored against each PDF's text layer",
        fill="black",
        font=_font(int(size * 1.6)),
    )
    y = size * 6
    row(y, {key: key.replace("_seconds", " s").replace("model_calls", "calls") for key, _ in COLUMNS}, bold=True)
    y += int(size * 1.8)
    totals: dict[str, dict] = {}
    for line in lines:
        row(y, line)
        y += int(size * 1.5)
        total = totals.setdefault(line["reader"], {"drawing": "ALL", "reader": line["reader"]})
        for key, _ in COLUMNS[2:]:
            total[key] = round(total.get(key, 0) + line[key], 1)
    y += size
    for total in totals.values():
        row(y, total, bold=True)
        y += int(size * 1.5)
    y += size * 2
    for key, text in LEGEND.items():
        draw.text((size * 2, y), f"■ {key}: {text}", fill=COLOURS[key], font=font)
        y += int(size * 1.5)
    draw.text((size * 2, y + size), "×/x, spacing and minute marks are not counted as differences.", fill="black", font=font)
    return page


def main() -> int:
    from pdf_text_layer import text_layer_regions

    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("drawings", nargs="+", help="PDFs, relative to doc-ocr-box")
    parser.add_argument("--reader", action="append", required=True, help="reader name as saved (repeatable)")
    parser.add_argument("--out", default="vlm_textlayer_eval")
    args = parser.parse_args()

    root = next(p for p in BACKEND.parents if (p / "Model file runs").is_dir())
    tags = {reader: reader.replace("/", "_").replace(":", "_") for reader in args.reader}
    every, lines = [], []
    for name in args.drawings:
        path = root / name
        data = path.read_bytes()
        truth = text_layer_regions(data, 0, dpi=DPI, read_frames=False)["regions"]
        base = pdfium.PdfDocument(data)[0].render(scale=DPI / 72).to_pil().convert("RGB")
        pages = []
        runs = {
            reader: json.loads((runs_dir(path) / f"{tag}.textlayer.json").read_text(encoding="utf-8"))
            for reader, tag in tags.items()
        }
        for reader, saved in runs.items():
            if not truth:
                (other,) = [run for name, run in runs.items() if name != reader]
                rows = agreement(saved, other)
                counts = {key: sum(outcome(row) == key for row in rows) for key in AGREEMENT}
                title = (
                    f"{path.stem}   {reader}   scan {saved['scan_seconds']} s"
                    + (f" ({saved['model_seconds']} s in the model, {saved['model_calls']} calls)" if saved["model_calls"] else "")
                    + f"   {len(rows)} boxes, {len(saved['review_candidates'])} sent to review   (scanned drawing: no text layer, compared with the other reader)"
                )
                pages.append(drawing_page(base, title, rows, AGREEMENT))
                continue
            rows = compare(truth, saved)
            line = {key: sum(outcome(row) == key for row in rows) for key in LEGEND}
            line.update(
                drawing=path.stem,
                reader=reader.split("/")[-1],
                printed=len(rows),
                boxed=len(rows) - line["not boxed"],
                scan_seconds=saved["scan_seconds"],
                model_seconds=saved["model_seconds"],
                model_calls=saved["model_calls"],
            )
            lines.append(line)
            title = (
                f"{path.stem}   {reader}   scan {saved['scan_seconds']} s"
                + (f" ({saved['model_seconds']} s in the model, {saved['model_calls']} calls)" if saved["model_calls"] else "")
            )
            pages.append(drawing_page(base, title, rows))
        target = runs_dir(path) / "qwen_vs_paddleocr.pdf"
        pages[0].save(target, save_all=True, append_images=pages[1:], resolution=DPI, quality=80)
        every += pages
        print(target, flush=True)
    if lines:
        every.insert(0, summary_page(every[0].width, every[0].height, lines))
    out = root / "Model file runs" / args.out / "qwen_vs_paddleocr.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    every[0].save(out, save_all=True, append_images=every[1:], resolution=DPI, quality=80)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
