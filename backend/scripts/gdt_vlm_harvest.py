#!/usr/bin/env python3
"""
EXPERIMENT: cut every feature control frame out of real drawings, for
fine-tuning the VLM (``scripts/gdt_vlm_data.py``).

Each drawing goes through the app's detector scan, PaddleOCR reading the
values (no model endpoint is called). Where the scan would send a frame to
the VLM, the crop the VLM would be shown (``vlm_reader.frame_crop``) is saved
instead, with what the template matcher read from it:

    cd backend
    .venv/bin/python scripts/gdt_vlm_harvest.py Docs            # every PDF under Docs
    .venv/bin/python scripts/gdt_vlm_harvest.py Docs/P0001.pdf Docs/Drawings

Paths are relative to ``doc-ocr-box``. Output, beside the other model runs:

    Model file runs/gdt_frames_real/<drawing>/frame_p1_000.png ...
    Model file runs/gdt_frames_real/<drawing>/labels.csv
    Model file runs/gdt_frames_real/review.html     every crop with its labels

A drawing that already has a labels.csv is skipped (``--redo`` to cut again,
which overwrites its labels). The scan is the app's, so it takes as long as
one: run it in the background, and not while the dev server is scanning.

Checking the labels
-------------------
In each labels.csv, ``truth`` starts as the template read. Correct it where
it is wrong, in the balloon's own form, then mark ``checked``:

    ⌖ Ø0.05 Ⓜ A BⓂ C        position, Ø zone, MMC, datums A, B at MMC, C
    position Ø0.05 (M) A B(M) C        the same, typed without symbols
    ⌓ 0.2 Ⓤ A / ⌓ 0.1      two rows (composite), joined by " / "

    checked = 1   truth is right: train on it
    checked = x   not a feature control frame: train it to reply "no rows"
    (empty)       not looked at: left out

The symbol may be its glyph (⏤ ⏥ ○ ⌭ ⌒ ⌓ ∠ ⟂ ∥ ⌖ ◎ ⌯ ↗ ⌰) or its id
(straightness, flatness, circularity, cylindricity, profile_of_a_line,
profile_of_a_surface, angularity, perpendicularity, parallelism, position,
concentricity, symmetry, circular_runout, total_runout).

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import csv
import html
import os
import sys
import time
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import vlm_reader  # noqa: E402
from scripts.run_vlm_eval import scan_document  # noqa: E402

DPI = 250
SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
COLUMNS = ["image", "drawing", "page", "template_read", "truth", "checked", "x", "y", "width", "height"]


def _drawings(root: Path, names: list[str]) -> list[Path]:
    found: dict[str, Path] = {}
    for name in names:
        path = root / name
        paths = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUFFIXES) if path.is_dir() else [path]
        for p in paths:
            # The same drawing filed in two folders is cut once.
            found.setdefault(p.stem, p)
    return list(found.values())


def _review_page(out: Path) -> None:
    sections = []
    for labels in sorted(out.glob("*/labels.csv")):
        with labels.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        cells = "".join(
            f"<tr><td><img src=\"{html.escape(labels.parent.name)}/{html.escape(r['image'])}\"></td>"
            f"<td>{html.escape(r['image'])}</td><td>{html.escape(r['template_read'])}</td>"
            f"<td>{html.escape(r['truth'])}</td><td>{html.escape(r['checked'])}</td></tr>"
            for r in rows
        )
        sections.append(
            f"<h2>{html.escape(labels.parent.name)}</h2><table><tr><th>crop</th><th>image</th>"
            f"<th>template read</th><th>truth</th><th>checked</th></tr>{cells}</table>"
        )
    (out / "review.html").write_text(
        "<!doctype html><meta charset=utf-8><title>GD&T frames</title><style>"
        "body{font:14px sans-serif;margin:16px}td,th{border:1px solid #ccc;padding:4px;text-align:left}"
        "table{border-collapse:collapse}img{max-height:90px;max-width:520px}</style>"
        "<p>Edit <code>truth</code> and <code>checked</code> in each drawing's labels.csv; "
        "re-run the harvest (it skips cut drawings) to refresh this page.</p>" + "".join(sections),
        encoding="utf-8",
    )


def main() -> int:
    from config_env import load_env_files

    load_env_files()
    # .env.local may turn on the scan dumps; ninety drawings of them fill the disk.
    os.environ["DEBUG_DUMP"] = "0"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("drawings", nargs="+", help="PDFs, images or folders, relative to doc-ocr-box")
    parser.add_argument("--out", default="gdt_frames_real", help="folder in Model file runs")
    parser.add_argument("--redo", action="store_true", help="cut drawings that already have labels again")
    args = parser.parse_args()

    root = next(p for p in BACKEND.parents if (p / "Model file runs").is_dir())
    out = root / "Model file runs" / args.out
    out.mkdir(parents=True, exist_ok=True)

    # The frame pass hands its frames to the VLM only when the experiment is
    # on; on here, with both reads replaced so nothing leaves the machine.
    vlm_reader.use(vlm_reader.VlmConfig(api_key="harvest", model="harvest", base_url="http://unused"))
    from page_scan import PAGE_SCAN_RECOGNITION_BATCH_SIZE

    vlm_reader.read_values = lambda pipeline, crops, _settled: pipeline._recognize_page_batch(
        list(crops), batch_size=PAGE_SCAN_RECOGNITION_BATCH_SIZE
    )
    import yolo_scan

    cut: list[tuple[int, Any, dict[str, Any], float]] = []
    page = [0]
    vlm_reader.read_frames = lambda image, frames, scale=1.0: cut.extend((page[0], image, f, scale) for f in frames)
    scan_page = yolo_scan.scan_with_detector

    def counted(*a: Any, **k: Any) -> Any:
        # scan_document scans the pages in order, one call each.
        page[0] += 1
        return scan_page(*a, **k)

    yolo_scan.scan_with_detector = counted

    total = 0
    for path in _drawings(root, args.drawings):
        folder = out / path.stem
        if (folder / "labels.csv").exists() and not args.redo:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        cut.clear()
        page[0] = 0
        started = time.perf_counter()
        try:
            scan_document(path, DPI)
        except Exception as error:  # noqa: BLE001 - one bad drawing is not a failed run
            print(f"{path.stem}: scan failed: {error}", flush=True)
            continue
        rows = []
        for index, (page_number, image, region, scale) in enumerate(cut):
            name = f"frame_p{page_number}_{index:03d}.png"
            vlm_reader.frame_crop(image, region, scale).save(folder / name)
            read = str(region.get("text") or "")
            box = region["bbox"]
            rows.append(
                {
                    "image": name,
                    "drawing": path.stem,
                    "page": page_number,
                    "template_read": read,
                    "truth": read,
                    "checked": "",
                    **{k: round(float(box[k]), 1) for k in ("x", "y", "width", "height")},
                }
            )
        with (folder / "labels.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        total += len(rows)
        print(f"{path.stem}: {len(rows)} frames in {time.perf_counter() - started:.0f} s", flush=True)
        _review_page(out)
    _review_page(out)
    print(f"{total} frames cut; check them in {out / 'review.html'} and each labels.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
