#!/usr/bin/env python3
"""
EXPERIMENT: a test of how often the fine-tuned VLM calls something a feature
control frame when it is not one.

Cuts every frame-sized ruled box out of real drawings (title-block and table
cells, basic dimensions, datum boxes, boxed notes, closed outlines of the
part), with the margin ``vlm_reader.frame_crop`` gives a frame, and writes them
as a test set whose every answer is "no rows":

    cd backend
    .venv/bin/python scripts/gdt_vlm_negatives.py Docs --out "Model file runs/gdt_negatives"
    python scripts/gdt_vlm_eval.py ".../gdt_negatives/test_negatives.jsonl" --model ... --out ...

Real frames are boxes too, so some crops are frames: every crop the model
reads as one has to be looked at (the eval's misses.csv) before it counts as
a false call.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import vlm_reader  # noqa: E402

DPI = 250
SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# Box sizes a frame finder would take for a frame, in pixels at DPI.
MIN_HEIGHT, MAX_HEIGHT = 14, 160
MIN_ASPECT, MAX_ASPECT = 1.0, 16.0


def pages(path: Path, limit: int) -> list[Image.Image]:
    if path.suffix.lower() != ".pdf":
        return [Image.open(path).convert("RGB")]
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    return [pdf[i].render(scale=DPI / 72).to_pil().convert("RGB") for i in range(min(limit, len(pdf)))]


def boxes(image: Image.Image) -> list[tuple[int, int, int, int]]:
    """Closed, nearly rectangular outlines of frame size."""
    gray = np.asarray(image.convert("L"))
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (MIN_HEIGHT <= h <= MAX_HEIGHT and MIN_ASPECT <= w / h <= MAX_ASPECT):
            continue
        # Its outline fills its bounding box: a ruled box, not a curve or a glyph.
        if cv2.contourArea(contour) < 0.85 * w * h:
            continue
        found.append((x, y, w, h))
    # A ruled line traced on both edges gives two nested outlines: keep the outer.
    found.sort(key=lambda b: -b[2] * b[3])
    kept: list[tuple[int, int, int, int]] = []
    for x, y, w, h in found:
        if any(abs(x - k[0]) < 6 and abs(y - k[1]) < 6 and abs(w - k[2]) < 12 and abs(h - k[3]) < 12 for k in kept):
            continue
        kept.append((x, y, w, h))
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("drawings", nargs="+", help="PDFs, images or folders, relative to doc-ocr-box")
    parser.add_argument("--out", required=True, help="folder, relative to doc-ocr-box")
    parser.add_argument("--per-drawing", type=int, default=25, help="most crops kept from one drawing")
    parser.add_argument("--pages", type=int, default=3, help="most pages read from one PDF")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = next(p for p in BACKEND.parents if (p / "Model file runs").is_dir())
    out = root / args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    paths: dict[str, Path] = {}
    for name in args.drawings:
        path = root / name
        for p in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if p.suffix.lower() in SUFFIXES:
                paths.setdefault(p.stem, p)

    examples = []
    for stem, path in paths.items():
        try:
            rendered = pages(path, args.pages)
        except Exception as error:  # noqa: BLE001 - one unreadable drawing is not a failed run
            print(f"{stem}: {error}")
            continue
        found = [(n, b) for n, image in enumerate(rendered) for b in boxes(image)]
        for index, (n, (x, y, w, h)) in enumerate(rng.sample(found, min(args.per_drawing, len(found)))):
            region = {"bbox": {"x": x, "y": y, "width": w, "height": h}}
            name = f"neg_{stem}_p{n + 1}_{index:03d}.png".replace(" ", "_")
            vlm_reader.frame_crop(rendered[n], region).save(out / "images" / name)
            examples.append({"image": f"images/{name}", "target": {"rows": []}, "source": f"neg:{stem}"})
        print(f"{stem}: {len(found)} boxes, kept {min(args.per_drawing, len(found))}", flush=True)
    with (out / "test_negatives.jsonl").open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"{len(examples)} crops from {len(paths)} drawings in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
