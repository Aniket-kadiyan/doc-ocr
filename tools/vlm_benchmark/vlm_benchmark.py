#!/usr/bin/env python3
"""Accuracy of Gemma, Nemotron and Qwen as the reader, on one drawing.

Standalone: nothing in the app imports this. Each model reads the same drawing
through the app's own scan (detector, zoomed views, hidden pass, value gate,
GD&T frames), and is scored against the drawing's hand-checked values in
``backend/benchmarks/documents/``. PaddleOCR, the app without a model, is the
baseline.

Keys, in ``.env.local`` or the environment:

    OPENROUTER_API_KEY=... openrouter.ai     (gemma, nemotron, qwen)
    GROQ_API_KEY=...       Groq              (qwen-groq)
    GEMINI_API_KEY=...     Google AI Studio  (gemma-google)
    NVIDIA_API_KEY=...     build.nvidia.com  (nemotron-nvidia)

From the repository root:

    backend/.venv/bin/python tools/vlm_benchmark/vlm_benchmark.py
    backend/.venv/bin/python tools/vlm_benchmark/vlm_benchmark.py 47630 --models qwen,nemotron

Crops of the drawing are sent to those companies; OpenRouter passes them to the
one host named in ``MODELS``.

The app hides a failed request by reading that crop with PaddleOCR. Here that
would score a model on Paddle's reads, so a failed request stops that model
and it gets no score. Replies are cached: run again to continue where a rate
limit stopped it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import vlm_reader  # noqa: E402
from benchmarks.scoring import load_document, normalize, score_document  # noqa: E402
from config_env import load_env_files  # noqa: E402
from scripts.run_benchmark import DOCUMENTS, resolve_document  # noqa: E402
from scripts.run_vlm_eval import runs_dir, scan_document  # noqa: E402

GOOGLE = ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY")
NVIDIA = ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY")
OPENROUTER = ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")
GROQ = ("https://api.groq.com/openai/v1", "GROQ_API_KEY")

def only_host(tag: str) -> dict[str, Any]:
    """OpenRouter: this host or an error, and only if it keeps no data. A
    model's hosts run it at different precisions, so a changing host would
    change the reads."""

    return {"only": [tag], "allow_fallbacks": False, "data_collection": "deny", "zdr": True}


# NVIDIA's own example settings for Nemotron, with thinking on.
NEMOTRON = {"temperature": 1, "top_p": 0.95, "seed": 42, "max_tokens": 16384}

# rpm/tpm: requests and tokens per minute to stay under. Groq's are its
# published limits; the others are cautious guesses.
# extra: request fields the provider needs. Thinking is off except for Nemotron.
MODELS: dict[str, dict[str, Any]] = {
    "gemma": {
        "at": OPENROUTER,
        "model": "google/gemma-4-31b-it",
        "rpm": 60,
        "extra": {"provider": only_host("featherless/fp8"), "reasoning": {"enabled": False}},
    },
    "nemotron": {
        "at": OPENROUTER,
        "model": "nvidia/nemotron-3.5-super-vl",
        "rpm": 60,
        "timeout": 300,
        "extra": {**NEMOTRON, "provider": only_host("together/us"), "reasoning": {"enabled": True}},
    },
    "gemma-google": {"at": GOOGLE, "model": "gemma-4-31b-it", "rpm": 10, "extra": {"max_tokens": 2048}},
    "nemotron-nvidia": {
        "at": NVIDIA,
        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "rpm": 30,
        "timeout": 300,
        "extra": {**NEMOTRON, "stream": False, "chat_template_kwargs": {"enable_thinking": True}},
    },
    "qwen": {
        "at": OPENROUTER,
        "model": "qwen/qwen3.8-27b",
        "rpm": 60,
        "extra": {"provider": only_host("crusoe/bf16"), "reasoning": {"enabled": False}},
    },
    "qwen-groq": {
        "at": GROQ,
        "model": "qwen/qwen3.8-27b",
        "rpm": 10,
        "tpm": 8000,
        "extra": {"reasoning_effort": "none"},
    },
}
DEFAULT_MODELS = "gemma,nemotron,qwen"
DEFAULT_DRAWING = "BS1801006.020"

_ask_endpoint = vlm_reader._ask


def same_reading(text: str) -> str:
    """For the exact column. The reading prompt asks for a slash between
    stacked deviations; the hand-checked values are written without one. An x
    for ×, or a dimension line read as a dash at either end, is no error."""

    return re.sub("[xX]", "×", normalize(text).replace("/", "")).strip("-")


class PacedCachedAsk:
    """Stands in for ``vlm_reader._ask`` while one model is benchmarked."""

    def __init__(self, spec: dict[str, Any], cache_file: Path) -> None:
        self.spec = spec
        self.cache_file = cache_file
        self.cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
        self.failure: str | None = None
        self.used: dict[str, dict[str, Any]] = {}
        self._next_at = 0.0
        self._lock = threading.Lock()

    def __call__(self, config, prompt, images, *, max_tokens, min_short_side=vlm_reader.MIN_SHORT_SIDE):
        digest = hashlib.sha256(json.dumps([config.model, config.extra_body, max_tokens, prompt]).encode())
        for image in images:
            digest.update(vlm_reader._data_url(image, min_short_side).encode())
        key = digest.hexdigest()
        with self._lock:
            if key not in self.cache:
                if self.failure:  # the scan carries on; no more requests do
                    raise vlm_reader.VlmError(self.failure)
                time.sleep(max(self._next_at - time.monotonic(), 0.0))
                started = time.monotonic()
                vlm_reader.take_calls()
                try:
                    reply = _ask_endpoint(
                        config, prompt, images, max_tokens=max_tokens, min_short_side=min_short_side
                    )
                except vlm_reader.VlmError as error:
                    self.failure = str(error)
                    raise
                call = vlm_reader.take_calls()[-1]
                tokens = (call.get("prompt_tokens") or 0) + (call.get("completion_tokens") or 0)
                self._next_at = started + max(
                    60 / self.spec["rpm"], 60 * tokens / self.spec["tpm"] if "tpm" in self.spec else 0
                )
                reply = re.sub(r"<thought>.*?</thought>", "", reply, flags=re.DOTALL).strip()
                # A retried call's time is mostly the wait, not the model.
                seconds = call["seconds"] if call["attempts"] == 1 else None
                self.cache[key] = {"reply": reply, "tokens": tokens, "seconds": seconds}
                self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
                print(f"\r  {len(self.cache)} replies", end="", file=sys.stderr, flush=True)
            self.used[key] = self.cache[key]
            return self.cache[key]["reply"]


def check_model(config: vlm_reader.VlmConfig, ask: PacedCachedAsk) -> None:
    """A small image first, sent both ways up as the scan does when it is not
    sure: a bad key, or a host that takes no images or only one, shows in
    seconds and not halfway through the scan."""

    image = Image.new("RGB", (240, 70), "white")
    ImageDraw.Draw(image).text((30, 8), "25.4±0.1", fill="black", font=ImageFont.load_default(44))
    reply = ask(config, vlm_reader.TWO_WAYS_PROMPT, [image, image.rotate(180)], max_tokens=120)
    print(f"  test image '25.4±0.1' read as {reply!r}")
    ask.used.clear()


def run_reader(name: str, path: Path, dpi: int, out: Path, check_only: bool = False) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """The drawing's regions as the app would show them, and the call numbers."""

    if name == "paddleocr":
        vlm_reader.use(None)
        return scan_document(path, dpi)[0], {"calls": 0}

    spec = MODELS[name]
    base_url, key_name = spec["at"]
    api_key = os.environ.get(key_name, "").strip()
    if not api_key:
        raise vlm_reader.VlmError(f"{key_name} is not set")
    config = vlm_reader.VlmConfig(
        api_key=api_key, model=spec["model"], base_url=base_url, concurrency=1, extra_body=spec["extra"]
    )
    ask = PacedCachedAsk(spec, out / f"{name}_replies.json")
    vlm_reader.use(config)
    vlm_reader._ask = ask
    default_timeout = vlm_reader.TIMEOUT_SECONDS
    vlm_reader.TIMEOUT_SECONDS = spec.get("timeout", default_timeout)
    try:
        check_model(config, ask)
        if check_only:
            return {}, {}
        found, _seconds = scan_document(path, dpi)
    finally:
        vlm_reader._ask = _ask_endpoint
        vlm_reader.TIMEOUT_SECONDS = default_timeout
        vlm_reader.use(None)
        print(file=sys.stderr)
    # The reader and the scan's zoom passes both swallow errors.
    if ask.failure:
        raise vlm_reader.VlmError(ask.failure)
    calls = list(ask.used.values())
    timed = [c["seconds"] for c in calls if c["seconds"] is not None]
    return found, {
        "calls": len(calls),
        "median_seconds": round(statistics.median(timed), 2) if timed else None,
        "tokens": sum(c["tokens"] for c in calls),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("drawing", nargs="?", default=DEFAULT_DRAWING, help="fixture name, or path to a fixture JSON")
    parser.add_argument("--models", default=DEFAULT_MODELS, help=f"comma separated, from: {', '.join(MODELS)}")
    parser.add_argument("--no-paddle", action="store_true", help="skip the PaddleOCR baseline")
    parser.add_argument("--check", action="store_true", help="only send each model the test image")
    args = parser.parse_args()

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    if unknown := [n for n in names if n not in MODELS]:
        parser.error(f"unknown model {', '.join(unknown)}; choose from {', '.join(MODELS)}")
    fixture = Path(args.drawing) if args.drawing.endswith(".json") else DOCUMENTS / f"{args.drawing}.json"
    if not fixture.exists():
        known = ", ".join(sorted(f.stem for f in DOCUMENTS.glob("*.json")))
        parser.error(f"no hand-checked values at {fixture}; drawings that have them: {known}")

    load_env_files()
    # The app's own model settings must not reach the baseline.
    os.environ.pop("OCR_VLM_READ_ENABLED", None)
    os.environ["DEBUG_DUMP"] = "0"

    truth = load_document(fixture)
    path = resolve_document(truth["document"])
    out = runs_dir(path).parent / "vlm_benchmark"
    out.mkdir(parents=True, exist_ok=True)

    reports: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    stopped: dict[str, str] = {}
    for name in ([] if args.no_paddle or args.check else ["paddleocr"]) + names:
        label = MODELS[name]["model"] if name in MODELS else "PaddleOCR (baseline)"
        print(f"{name}: {label}", flush=True)
        try:
            found, calls = run_reader(name, path, truth.get("dpi", 250), out, args.check)
        except vlm_reader.VlmError as error:
            stopped[name] = str(error)
            print(f"  STOPPED, not scored: {error}", flush=True)
            continue
        if args.check:
            continue
        report = score_document(
            truth["expected"],
            found["regions"],
            document=fixture.stem,
            noise_patterns=truth.get("noise_patterns", ()),
            match_threshold=truth.get("match_threshold", 0.9),
            partial_threshold=truth.get("partial_threshold", 0.6),
        )
        reports[name] = report
        exact = sum(
            same_reading(item.detected or "") in {same_reading(a) for a in item.expected.accept} for item in report.items
        )
        rows.append(
            {
                "reader": name,
                "model": label,
                "expected": report.total,
                "exact": exact,
                "exact_percent": round(100 * exact / report.total, 1),
                "matched": report.matched,
                "partial": report.partial,
                "missed": report.missed,
                "similarity_percent": round(100 * report.mean_score, 1),
                "extra": len(report.extras),
                "in_review": len(found["review_candidates"]),
                **calls,
            }
        )
        (out / f"{name}.json").write_text(
            json.dumps({**rows[-1], "report": report.to_dict(), **found}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )

    if rows:
        print(f"\n=== {truth.get('title') or fixture.stem}: {rows[0]['expected']} known values ===")
        print(f"{'reader':<14}{'exact':>12}{'match':>7}{'part':>6}{'miss':>6}{'simil%':>8}{'extra':>7}{'review':>8}{'calls':>7}{'s/call':>8}")
        for r in sorted(rows, key=lambda r: (-r["exact"], -r["similarity_percent"])):
            exact_cell = f"{r['exact']} ({r['exact_percent']}%)"
            print(
                f"{r['reader']:<14}{exact_cell:>12}{r['matched']:>7}{r['partial']:>6}{r['missed']:>6}"
                f"{r['similarity_percent']:>8}{r['extra']:>7}{r['in_review']:>8}{r['calls']:>7}{r.get('median_seconds') or '-':>8}"
            )
        print("exact = same characters; match = same digits, 90% alike; extra = shown but not a known value\n")
        print(f"{'expected':<24}" + "".join(f"{name:<24}" for name in reports))
        for index, item in enumerate(truth["expected"]):
            cells = [report.items[index] for report in reports.values()]
            marks = {"match": "✓", "partial": "~", "miss": "✗"}
            print(f"{item.accept[0][:22]:<24}" + "".join(f"{marks[c.verdict] + ' ' + (c.detected or '-')[:20]:<24}" for c in cells))
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = list(dict.fromkeys(field for row in rows for field in row))
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nsaved to {out}")
    for name, reason in stopped.items():
        print(f"NOT SCORED {name}: {reason}")
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
