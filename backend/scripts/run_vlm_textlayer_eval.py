#!/usr/bin/env python3
"""
EXPERIMENT: the vision language model's reading time and accuracy on vector
drawings that have no benchmark fixture.

Each drawing is rendered to pixels and scanned through the app's detector scan
exactly as ``run_vlm_eval.py`` scans a fixture drawing (detail render, zoomed
views, frames), with the model as the reader. What it read is then compared
with the drawing's own PDF text layer, which the scan never saw: the callouts
printed there are the truth.

    export OCR_VLM_API_KEY=...
    .venv/bin/python scripts/run_vlm_textlayer_eval.py --concurrency 16 \\
        --model 'http://localhost:8765/v1=QuantTrio/Qwen3-VL-32B-Instruct-AWQ' \\
        Docs/Drawings/P0001.pdf Docs/Drawings/P0002.pdf

Without ``--model`` the same scan runs with PaddleOCR, the app's own reader.

Paths are relative to ``doc-ocr-box``. Each drawing's regions are saved under
``Model file runs/<drawing>/vlm_eval/``; the table across drawings and every
callout's read go to ``Model file runs/<--out>/`` as CSV.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import vlm_reader  # noqa: E402
from benchmarks.scoring import digits_of, normalize, similarity  # noqa: E402
from scripts.run_vlm_eval import call_summary, parse_model, runs_dir, scan_document  # noqa: E402

DPI = 250
# A scan box is a read of a printed callout when it covers this much of the
# smaller of the two boxes.
OVERLAP = 0.3

_model_seconds = 0.0


def _timed(function):
    """``function``, with the wall time spent inside it added up: the model's
    requests run several at once, so their own seconds do not sum to it."""

    def wrapper(*args, **kwargs):
        global _model_seconds
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            _model_seconds += time.perf_counter() - started

    return wrapper


def _overlap(a: dict[str, float], b: dict[str, float]) -> float:
    width = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
    height = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / max(min(a["width"] * a["height"], b["width"] * b["height"]), 1e-6)


def compare(truth: list[dict], found: dict[str, list[dict]]) -> list[dict[str, Any]]:
    """Each printed callout with the scan's best read of it."""
    reads = [(r, "accepted") for r in found["regions"]] + [(r, "review") for r in found["review_candidates"]]
    rows = []
    for callout in truth:
        over = [(r, state) for r, state in reads if _overlap(callout["bbox"], r["bbox"]) >= OVERLAP]
        best = max(over, key=lambda item: similarity(callout["text"], item[0].get("text") or ""), default=None)
        read = (best[0].get("text") or "") if best else ""
        score = similarity(callout["text"], read)
        rows.append(
            {
                "printed": callout["text"],
                "label": callout.get("label") or "",
                "turned": bool(callout.get("rotation")),
                "read": read,
                "bbox": callout["bbox"],
                "state": best[1] if best else "not boxed",
                "by_model": bool(best) and "vlm:" in str(best[0].get("engine") or ""),
                "percent": round(100 * score, 1),
                "exact": bool(best) and normalize(callout["text"]) == normalize(read),
                "digits": bool(best) and digits_of(callout["text"]) == digits_of(read),
                "verdict": "not boxed" if not best else "match" if score >= 0.9 else "partial" if score >= 0.6 else "wrong",
            }
        )
    return rows


def main() -> int:
    global _model_seconds
    from config_env import load_env_files
    from pdf_text_layer import text_layer_regions

    load_env_files()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("drawings", nargs="+", help="PDFs, relative to doc-ocr-box")
    parser.add_argument("--model", help="provider=model, as in run_vlm_eval.py (default: PaddleOCR)")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", default="vlm_textlayer_eval", help="folder in Model file runs for the tables")
    args = parser.parse_args()

    # The baseline must be the app with the experiment off, whatever .env.local says.
    os.environ.pop("OCR_VLM_READ_ENABLED", None)
    config = parse_model(args.model, args.concurrency) if args.model else None
    vlm_reader.use(config)
    vlm_reader.read_values = _timed(vlm_reader.read_values)
    vlm_reader.read_frames = _timed(vlm_reader.read_frames)
    root = next(p for p in BACKEND.parents if (p / "Model file runs").is_dir())
    out = root / "Model file runs" / args.out
    out.mkdir(parents=True, exist_ok=True)
    reader = config.model if config else "paddleocr"
    tag = reader.replace("/", "_").replace(":", "_")

    summary, callouts = [], []
    head = f"{'drawing':<22}{'printed':>8}{'boxed':>7}{'exact':>7}{'match':>7}{'part':>6}{'wrong':>7}{'digits':>8}"
    print(head + f"{'scan s':>8}{'model s':>9}{'calls':>7}{'fail':>6}{'s/call':>8}{'p95':>7}", flush=True)
    for name in args.drawings:
        path = root / name
        data = path.read_bytes()
        # The marks pass (a drawn Ø, × or ° beside a bare number) is part of
        # the truth; the frame pass is a template read, so frames are left out.
        truth = text_layer_regions(data, 0, dpi=DPI, read_frames=False)["regions"]
        vlm_reader.take_calls()
        _model_seconds = 0.0
        found, seconds = scan_document(path, DPI)
        found = {key: [r for r in regions if r["page"] == 1] for key, regions in found.items()}
        calls = call_summary(vlm_reader.take_calls())
        rows = compare(truth, found)
        boxed = [row for row in rows if row["verdict"] != "not boxed"]
        line = {
            "drawing": path.stem,
            "printed_callouts": len(rows),
            "boxed": len(boxed),
            "exact": sum(row["exact"] for row in boxed),
            "match": sum(row["verdict"] == "match" for row in boxed),
            "partial": sum(row["verdict"] == "partial" for row in boxed),
            "wrong": sum(row["verdict"] == "wrong" for row in boxed),
            "digits_right": sum(row["digits"] for row in boxed),
            "mean_percent_of_boxed": round(statistics.fmean(row["percent"] for row in boxed), 1) if boxed else 0.0,
            "read_by_fallback": sum(not row["by_model"] for row in boxed) if config else 0,
            "scan_boxes": len(found["regions"]) + len(found["review_candidates"]),
            "sent_to_review": len(found["review_candidates"]),
            "scan_seconds": round(seconds, 1),
            "model_seconds": round(_model_seconds, 1),
            "model_calls": calls.get("calls", 0),
            "failed_calls": calls.get("failed", 0),
            "seconds_per_call": calls.get("mean_seconds"),
            "p95_seconds_per_call": calls.get("p95_seconds"),
            "tokens_in": calls.get("prompt_tokens"),
            "tokens_out": calls.get("completion_tokens"),
        }
        summary.append(line)
        callouts += [{"drawing": path.stem, **row} for row in rows]
        print(
            f"{path.stem[:20]:<22}{line['printed_callouts']:>8}{line['boxed']:>7}{line['exact']:>7}{line['match']:>7}"
            f"{line['partial']:>6}{line['wrong']:>7}{line['digits_right']:>8}{seconds:>8.1f}{_model_seconds:>9.1f}"
            f"{line['model_calls']:>7}{line['failed_calls']:>6}{line['seconds_per_call'] or 0:>8.2f}"
            f"{line['p95_seconds_per_call'] or 0:>7.2f}",
            flush=True,
        )
        target = runs_dir(path) / f"{tag}.textlayer.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"reader": reader, **line, "callouts": rows, **found}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        # Rewritten after every drawing, so a run cut short keeps what it did.
        for file_name, table in (("summary.csv", summary), ("callouts.csv", callouts)):
            # A scanned drawing has no text layer, so no callouts to list.
            if not table:
                continue
            with (out / f"{tag}.{file_name}").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
