#!/usr/bin/env python3
"""
EXPERIMENT: speed and accuracy of vision language models as the reader behind
the callout detector, beside PaddleOCR on the same boxes.

Each benchmark drawing is scanned once per reader through the app's own
detector scan (``yolo_scan.scan_with_detector``, with the detail render and
zoomed views the app uses) and scored against its fixture exactly as
``run_benchmark.py`` scores the classic route.

    # PaddleOCR against one model (GROQ_API_KEY in the environment or .env.local)
    .venv/bin/python scripts/run_vlm_eval.py --model groq=qwen/qwen3.8-27b

    # several models, one drawing
    .venv/bin/python scripts/run_vlm_eval.py BS1801006.020 \\
        --model groq=qwen/qwen3.8-27b --model openrouter=google/gemini-2.5-flash

    # extra request fields for one model, after "::"
    --model 'groq=qwen/qwen3.8-27b::{"reasoning_effort": "none"}'

    # the feature control frame fields, on the synthetic GD&T suite
    .venv/bin/python scripts/run_vlm_eval.py --gdt --model groq=qwen/qwen3.8-27b

A model is ``provider=model``; the provider is one of the presets below or a
base URL (``https://host/v1=model``, key in ``OCR_VLM_API_KEY``). Every run's
regions and report are saved under ``Model file runs/<drawing>/vlm_eval/``.
"""

from __future__ import annotations

import argparse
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
from benchmarks.scoring import load_document, score_document  # noqa: E402
from scripts.run_benchmark import DOCUMENTS, resolve_document  # noqa: E402

# provider -> (base URL, environment variable holding its key)
PRESETS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "local": ("http://localhost:11434/v1", ""),
}
PADDLE = "paddleocr"


def parse_model(spec: str, concurrency: int) -> vlm_reader.VlmConfig:
    spec, _, extra = spec.partition("::")
    provider, _, model = spec.rpartition("=")
    if not provider or not model:
        raise SystemExit(f"--model {spec!r}: expected provider=model")
    base_url, key_name = PRESETS.get(provider, (provider, "OCR_VLM_API_KEY"))
    key = os.environ.get(key_name, "").strip() if key_name else "none"
    if not key:
        raise SystemExit(f"--model {spec!r}: set {key_name} in the environment or .env.local")
    return vlm_reader.VlmConfig(
        api_key=key,
        model=model,
        base_url=base_url.rstrip("/"),
        concurrency=concurrency,
        extra_body=json.loads(extra) if extra else {},
    )


def scan_document(path: Path, dpi: int) -> tuple[dict[str, list[dict]], float]:
    """Every page of a drawing through the detector scan, as the app runs it."""
    import pypdfium2 as pdfium
    from PIL import Image

    import callout_detector
    from ocr_pipeline import get_pipeline
    from page_layout import analyze_page_layout
    from yolo_scan import scan_with_detector

    pipeline = get_pipeline()
    is_pdf = path.suffix.lower() == ".pdf"
    data = path.read_bytes() if is_pdf else None
    scale = dpi / 72.0
    if is_pdf:
        pdf = pdfium.PdfDocument(data)
        pages = [pdf[i].render(scale=scale).to_pil().convert("RGB") for i in range(len(pdf))]
    else:
        pages = [Image.open(path).convert("RGB")]

    out: dict[str, list[dict]] = {"regions": [], "review_candidates": []}
    started = time.perf_counter()
    for index, image in enumerate(pages):
        detail, render_region = None, None
        if is_pdf:
            if scale < callout_detector.TRAINING_DPI / 72.0:
                detail = callout_detector.render_pdf_page(data, index)

            def render_region(box, zoom, index=index):
                return callout_detector.render_pdf_region(
                    data, index, tuple(v / scale for v in box), scale * zoom
                )

        result = scan_with_detector(
            pipeline,
            image,
            layout=lambda image=image: analyze_page_layout(image),
            detail_image=detail,
            render_region=render_region,
        )
        for key in out:
            out[key] += [{**region, "page": index + 1} for region in result[key]]
    return out, time.perf_counter() - started


def call_summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """The speed of one run's requests."""
    if not calls:
        return {"calls": 0}
    seconds = sorted(call["seconds"] for call in calls)
    return {
        "calls": len(calls),
        "failed": sum(not call["ok"] for call in calls),
        "retried": sum(call["attempts"] > 1 for call in calls),
        "mean_seconds": round(statistics.fmean(seconds), 2),
        "p95_seconds": round(seconds[int(0.95 * (len(seconds) - 1))], 2),
        "prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in calls),
        "completion_tokens": sum(call.get("completion_tokens") or 0 for call in calls),
    }


def runs_dir(document: Path) -> Path:
    """``doc-ocr-box/Model file runs/<drawing>/vlm_eval``, beside ``Docs``."""
    root = next(p for p in document.parents if (p / "Model file runs").is_dir())
    return root / "Model file runs" / document.stem / "vlm_eval"


def evaluate_drawings(names: list[str], readers: list[tuple[str, Any]], dpi: int | None) -> None:
    fixtures = sorted(DOCUMENTS.glob("*.json"))
    if names:
        fixtures = [f for f in fixtures if f.stem in names]
    if not fixtures:
        raise SystemExit(f"no fixture among {names} in {DOCUMENTS}")

    for fixture in fixtures:
        spec = load_document(fixture)
        path = resolve_document(spec["document"])
        reports: dict[str, Any] = {}
        print(f"\n=== {spec.get('title') or fixture.stem} ===")
        header = f"{'reader':<34}{'match':>7}{'part':>6}{'miss':>6}{'mean%':>7}{'type':>6}{'extra':>7}{'review':>8}{'scan s':>8}"
        print(header + f"{'calls':>7}{'fail':>6}{'s/call':>8}{'p95':>7}{'tok in':>9}{'tok out':>9}")
        for name, config in readers:
            vlm_reader.use(config)
            vlm_reader.take_calls()
            found, seconds = scan_document(path, dpi or spec.get("dpi", 250))
            calls = call_summary(vlm_reader.take_calls())
            report = score_document(
                spec["expected"],
                found["regions"],
                document=fixture.stem,
                noise_patterns=spec.get("noise_patterns", ()),
                match_threshold=spec.get("match_threshold", 0.9),
                partial_threshold=spec.get("partial_threshold", 0.6),
                seconds=seconds,
            )
            reports[name] = report
            verdicts = [item.verdict for item in report.items]
            typed = [item.type_ok for item in report.items if item.type_ok is not None]
            line = (
                f"{name:<34}{verdicts.count('match'):>7}{verdicts.count('partial'):>6}{verdicts.count('miss'):>6}"
                f"{statistics.fmean(i.percent for i in report.items):>7.1f}{sum(typed):>6}{len(report.extras):>7}"
                f"{len(found['review_candidates']):>8}{seconds:>8.1f}"
            )
            if calls["calls"]:
                line += (
                    f"{calls['calls']:>7}{calls['failed']:>6}{calls['mean_seconds']:>8.2f}{calls['p95_seconds']:>7.2f}"
                    f"{calls['prompt_tokens']:>9}{calls['completion_tokens']:>9}"
                )
            print(line, flush=True)
            target = runs_dir(path) / f"{name.replace('/', '_').replace(':', '_')}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(
                    {"reader": name, "seconds": seconds, "calls": calls, "report": report.to_dict(), **found},
                    indent=1,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        # What each reader made of each callout. Some fixtures list a past
        # misread as the expected string, so the totals alone can mislead.
        print(f"\n{'expected':<28}" + "".join(f"{name[:30]:<32}" for name, _ in readers))
        for index, item in enumerate(spec["expected"]):
            row = f"{item.label[:26]:<28}"
            for name, _ in readers:
                got = reports[name].items[index]
                mark = {"match": "✓", "partial": "~", "miss": "✗"}[got.verdict]
                row += f"{mark + ' ' + (got.detected or '-')[:28]:<32}"
            print(row)
        print(f"saved to {runs_dir(path)}")


def _frame_fields(row: dict[str, Any]) -> dict[str, Any]:
    """A model's row in the terms the synthetic truth uses."""
    letters = [str(m).upper() for m in row.get("modifiers") or []]
    try:
        tolerance = float(str(row.get("tolerance")).replace(",", "."))
    except ValueError:
        tolerance = None
    return {
        "symbol": row.get("characteristic"),
        "tolerance": tolerance,
        "diameter_zone": bool(row.get("diameter")),
        "material_condition": "mmc" if "M" in letters else "lmc" if "L" in letters else None,
        "datums": [str(d).split("(")[0].strip().upper() for d in row.get("datums") or []],
    }


def evaluate_frames(readers: list[tuple[str, Any]], conditions: list[str]) -> None:
    """Frame fields on the synthetic suite's frames.

    PaddleOCR's row is the app's template matcher and cell reads on the frames
    its finder found. A model reads every true frame, cut out at its true box:
    its row measures the reading alone, with the finder out of the picture.
    """
    import gdt_pipeline
    from benchmarks import gdt_eval, gdt_synthetic as syn
    from scripts.run_gdt_eval import build_ocr

    fields = ("symbol", "tolerance", "diameter_zone", "material_condition", "datums")
    scenes = [name for name in syn.BUILDERS if syn.build(name).frames]
    print(f"\n=== GD&T frame fields, synthetic scenes: {', '.join(scenes)} ===")
    print(f"{'reader':<34}{'condition':<11}{'frames':>8}" + "".join(f"{f[:10]:>12}" for f in fields) + f"{'s/frame':>9}")
    for name, config in readers:
        ocr_fn = build_ocr() if config is None else None
        for condition in conditions:
            correct = dict.fromkeys(fields, 0)
            read = total = 0
            seconds = 0.0
            for scene_name in scenes:
                scene = syn.build(scene_name)
                if condition != "clean":
                    scene = syn.with_condition(scene, condition)
                total += len(scene.frames)
                started = time.perf_counter()
                if config is None:
                    report = gdt_eval.evaluate_scene(
                        scene, lambda image: gdt_pipeline.analyze_page(image, ocr_fn=ocr_fn, source="vlm-eval")
                    )
                    read += report.frames.frames_found
                    for f in fields[:-1]:
                        correct[f] += report.frames.field_correct[f]
                    correct["datums"] += report.frames.datum_sequences_correct
                else:
                    vlm_reader.use(config)
                    for truth in scene.frames:
                        x, y, w, h = truth.bbox
                        margin = vlm_reader.FRAME_MARGIN * h
                        crop = scene.image.crop((x - margin, y - margin, x + w + margin, y + h + margin))
                        try:
                            rows = vlm_reader.read_frame(crop)
                        except vlm_reader.VlmError as error:
                            print(f"  {error}", file=sys.stderr)
                            continue
                        if not rows:
                            continue
                        read += 1
                        got = _frame_fields(rows[0])
                        want = {
                            "symbol": truth.symbol_id,
                            "tolerance": float(truth.tolerance),
                            "diameter_zone": bool(truth.diameter_zone),
                            "material_condition": truth.material_condition,
                            "datums": list(truth.datums),
                        }
                        for f in fields:
                            correct[f] += got[f] == want[f]
                seconds += time.perf_counter() - started
            print(
                f"{name:<34}{condition:<11}{f'{read}/{total}':>8}"
                + "".join(f"{f'{correct[f]}/{total}':>12}" for f in fields)
                + f"{seconds / max(total, 1):>9.2f}",
                flush=True,
            )
        vlm_reader.take_calls()


def main() -> int:
    from config_env import load_env_files

    load_env_files()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("names", nargs="*", help="fixture names (default: all)")
    parser.add_argument("--model", action="append", default=[], help="provider=model (repeatable)")
    parser.add_argument("--no-paddle", action="store_true", help="skip the PaddleOCR baseline")
    parser.add_argument("--concurrency", type=int, default=8, help="requests in flight per model")
    parser.add_argument("--dpi", type=int, default=None, help="override the fixture's render DPI")
    parser.add_argument("--gdt", action="store_true", help="score frame fields on the synthetic GD&T suite instead")
    parser.add_argument("--conditions", default="clean,scan", help="--gdt: synthetic conditions")
    args = parser.parse_args()

    # The baseline must be the app with the experiment off, whatever .env.local says.
    os.environ.pop("OCR_VLM_READ_ENABLED", None)
    readers: list[tuple[str, Any]] = [] if args.no_paddle else [(PADDLE, None)]
    readers += [(config.model, config) for config in (parse_model(m, args.concurrency) for m in args.model)]
    if not readers:
        raise SystemExit("nothing to run: give --model, or drop --no-paddle")
    try:
        if args.gdt:
            evaluate_frames(readers, [c.strip() for c in args.conditions.split(",") if c.strip()])
        else:
            evaluate_drawings(args.names, readers, args.dpi)
    finally:
        vlm_reader.use(None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
