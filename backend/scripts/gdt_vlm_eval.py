#!/usr/bin/env python3
"""
EXPERIMENT: how well a served VLM reads feature control frames, field by field.

Sends every crop of a test set (``scripts/gdt_vlm_data.py``) to the model
through ``vlm_reader.read_frame``, the call the app makes, and scores the
reply against the label:

    python scripts/gdt_vlm_eval.py DATA/test_real.jsonl DATA/test_synthetic.jsonl \\
        --url http://localhost:8765/v1 --model qwen3vl-8b-gdt --key-file vlm/api_key \\
        --out eval/finetuned

Scored per frame: the characteristic, Ø, tolerance (as printed), modifiers
and datums (in order), and the whole frame exact. "not a frame" crops
score whether the model replied with no rows. A test of callouts
(``scripts/handwriting_vlm_data.py``, "reply" in place of "target") is sent
through VALUE_PROMPT and scored on its text, spaces and case aside. Every miss is listed in
``<out>.misses.csv``; the summary goes to ``<out>.json``.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

import vlm_reader  # noqa: E402

FIELDS = ("characteristic", "diameter", "tolerance", "modifiers", "datums")


def _norm(field: str, value: Any) -> Any:
    if field == "diameter":
        return bool(value)
    if field in ("modifiers", "datums"):
        return [str(v).replace(" ", "").upper() for v in value or []]
    return str(value or "").strip()


def score(truth: list[dict], read: list[dict]) -> dict[str, Any]:
    """Which fields of each row came out right; rows matched in order."""
    if not truth:
        return {"frame": not read, "fields": {}}
    fields = {f: sum(_norm(f, t.get(f)) == _norm(f, r.get(f)) for t, r in zip(truth, read)) for f in FIELDS}
    exact = len(read) == len(truth) and all(v == len(truth) for v in fields.values())
    return {"frame": exact, "fields": fields}


def _text(value: str) -> str:
    return "".join(value.split()).upper().replace("×", "X").replace("⌀", "Ø")


def score_callouts(test: Path, examples: list[dict], concurrency: int, misses: list[dict]) -> dict[str, Any]:
    config = vlm_reader.current()

    def read(example: dict[str, Any]) -> str | None:
        try:
            return vlm_reader._ask(config, vlm_reader.VALUE_PROMPT, [Image.open(test.parent / example["image"])], max_tokens=120)
        except vlm_reader.VlmError as error:
            print(f"  {example['image']}: {error}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        reads = list(pool.map(read, examples))
    right, similar, answered = 0, 0.0, 0
    for example, got in zip(examples, reads):
        if got is None:
            continue
        answered += 1
        same = _text(got) == _text(example["reply"])
        right += same
        similar += difflib.SequenceMatcher(None, _text(got), _text(example["reply"]), autojunk=False).ratio()
        if not same:
            misses.append({"test": test.name, "image": example["image"], "source": example["source"], "truth": example["reply"], "read": got})
    return {
        "callouts": answered,
        "exact": round(right / answered, 3) if answered else None,
        "similarity": round(similar / answered, 3) if answered else None,
        "failed_calls": len(examples) - answered,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("tests", nargs="+", help="test .jsonl files")
    parser.add_argument("--url", default="http://localhost:8765/v1")
    parser.add_argument("--model", required=True, help="the served model name")
    parser.add_argument("--key", default=os.environ.get("OCR_VLM_API_KEY", ""))
    parser.add_argument("--key-file", help="file holding the key (serve_qwen.sh's api_key)")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", required=True, help="path prefix for <out>.json and <out>.misses.csv")
    args = parser.parse_args()

    key = Path(args.key_file).read_text().strip() if args.key_file else args.key
    vlm_reader.use(vlm_reader.VlmConfig(api_key=key, model=args.model, base_url=args.url.rstrip("/"), concurrency=args.concurrency))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"model": args.model}
    misses = []
    for test in map(Path, args.tests):
        with test.open(encoding="utf-8") as handle:
            examples = [json.loads(line) for line in handle if line.strip()]
        if not examples:
            print(f"{test.name}: empty")
            continue

        if "reply" in examples[0]:
            summary[test.stem] = score_callouts(test, examples, args.concurrency, misses)
            print(f"{test.name}: {summary[test.stem]}")
            continue

        def read(example: dict[str, Any]) -> tuple[dict[str, Any], list[dict] | None]:
            image = Image.open(test.parent / example["image"])
            try:
                return example, vlm_reader.read_frame(image)
            except vlm_reader.VlmError as error:
                print(f"  {example['image']}: {error}", flush=True)
                return example, None

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            results = list(pool.map(read, examples))

        frames = negatives = frame_right = negative_right = failed = 0
        rows_total = 0
        fields: Counter[str] = Counter()
        by_symbol: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for example, rows in results:
            truth = example["target"]["rows"]
            if rows is None:
                failed += 1
                continue
            result = score(truth, rows)
            if truth:
                frames += 1
                frame_right += result["frame"]
                rows_total += len(truth)
                fields.update(result["fields"])
                tally = by_symbol[truth[0]["characteristic"]]
                tally[0] += truth[0]["characteristic"] == str((rows[:1] or [{}])[0].get("characteristic"))
                tally[1] += 1
            else:
                negatives += 1
                negative_right += result["frame"]
            if not result["frame"]:
                misses.append(
                    {
                        "test": test.name,
                        "image": example["image"],
                        "source": example.get("source", ""),
                        "truth": " / ".join(vlm_reader.row_text(r) for r in truth) or "not a frame",
                        "read": " / ".join(vlm_reader.row_text(r) for r in rows) or "no rows",
                    }
                )
        line = {
            "frames": frames,
            "frame_exact": round(frame_right / frames, 3) if frames else None,
            **{f"{f}_right": round(fields[f] / rows_total, 3) if rows_total else None for f in FIELDS},
            "not_a_frame": negatives,
            "not_a_frame_right": round(negative_right / negatives, 3) if negatives else None,
            "failed_calls": failed,
            "characteristic_by_symbol": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_symbol.items())},
        }
        summary[test.stem] = line
        print(f"{test.name}: {frames} frames, exact {line['frame_exact']}", end="")
        print("".join(f", {f} {line[f + '_right']}" for f in FIELDS), end="")
        print(f"; not-a-frame {negative_right}/{negatives}; failed calls {failed}")
        for symbol, tally in line["characteristic_by_symbol"].items():
            print(f"    {symbol:<22}{tally}")

    Path(f"{out}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(f"{out}.misses.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["test", "image", "source", "truth", "read"])
        writer.writeheader()
        writer.writerows(misses)
    print(f"saved {out}.json and {out}.misses.csv ({len(misses)} misses)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
