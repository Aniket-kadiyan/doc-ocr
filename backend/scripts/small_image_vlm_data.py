#!/usr/bin/env python3
"""
EXPERIMENT: a second round of training, for callouts shown at a quarter of the
image size.

    python scripts/small_image_vlm_data.py --base data_gemma --emnist SRC/emnist --out data_small

A T4 takes Gemma about 0.5 s to look at one image of 280 tokens, and that is
most of a scan. At 70 the model of the first round confused "+0.1" with
"±0.1" and misread digits. This keeps ``handwriting_vlm_data.py``'s callouts,
part of its frames so they are not forgotten, and adds printed callouts in the
forms drawings use and the first round lacked, hatching with nothing written
in it, and both-ways requests (``two_ways``: how the crop was cut).

The tests are the first round's, unchanged. Part of the VLM experiment: remove
with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from scripts.gdt_vlm_data import _weighted, find_fonts  # noqa: E402
from scripts.handwriting_vlm_data import Emnist, _number, _small, callout, draw_callout, font_writer  # noqa: E402

TWO_WAYS = 0.35


def drawing_callout(rng: random.Random) -> tuple[str, tuple[str, str] | None]:
    """Forms seen on drawings that ``callout`` never writes, and lone digits."""
    if rng.random() < 0.35:
        return callout(rng)
    n, lead = _number(rng), rng.choice(["", "Ø", "R"])
    count = rng.randint(2, 68)
    kind = _weighted(
        rng, [("one_sided", 28), ("plusminus", 14), ("minutes", 12), ("digits", 14), ("count", 10), ("inch", 14), ("mark", 8)]
    )
    if kind == "one_sided":
        return f"{lead}{n} {rng.choice('+-')}{_small(rng)}" + (f" ({count}X)" if rng.random() < 0.15 else ""), None
    if kind == "plusminus":
        return f"{lead}{n} ±{_small(rng)}" + (f" ({count}X)" if rng.random() < 0.2 else ""), None
    if kind == "minutes":
        return f"{rng.choice([5, 30, 42, 45, 60, 70, 90, rng.randint(1, 179)])}° ±{rng.randint(0, 2)}°{rng.choice(['', ' 30' + chr(39), ' 15' + chr(39)])}", None
    if kind == "digits":
        return str(rng.randint(0, 9) if rng.random() < 0.5 else rng.randint(10, 99)), None
    if kind == "count":
        return rng.choice([f"({count}X)", f"{count}X {lead or 'Ø'}{n}", f"{count}-{lead or 'Ø'}{n}"]), None
    if kind == "inch":
        point = f"{rng.uniform(0.01, 0.99):.3f}"[1:]
        low, high = sorted(rng.sample(range(100, 990), 2))
        return rng.choice([point, f"{lead}{point}", f"{rng.randint(2, 6)}X R{point} MAX", f"{lead}.{high}/.{low}", f"{rng.randint(1, 5)} {rng.choice(['1/2', '3/8', '5/8', '7/8', '1/4'])}", f"Ø{rng.choice(['1/2', '5/8', '7/8'])}", f"{point} ±.{rng.choice(['005', '010', '002'])}"]), None
    return f"※{lead}{n}" + rng.choice(["", f" ±{_small(rng)}"]), None


def hatching(rng: random.Random) -> Image.Image:
    """A piece of a drawing with only lines in it."""
    w, h = rng.randint(30, 200), rng.randint(20, 110)
    big = Image.new("RGB", (4 * w, 4 * h), "white")
    draw = ImageDraw.Draw(big)
    ink = rng.choice([(0, 0, 0), (0, 130, 60), (0, 160, 0), (60, 60, 60), (0, 0, 160)])
    step, lean, pen = rng.randint(16, 60), rng.uniform(-2, 2), rng.randint(2, 7)
    for x in range(-8 * h, 4 * w + 8 * h, step):
        draw.line((x, 0, x + lean * 4 * h, 4 * h), fill=ink, width=pen)
    for _ in range(rng.randint(0, 3)):
        x, y, r = rng.randint(0, 4 * w), rng.randint(0, 4 * h), rng.randint(20, 400)
        draw.arc((x - r, y - r, x + r, y + r), rng.randint(0, 360), rng.randint(361, 720), fill=ink, width=pen + 2)
    return big.resize((w, h), Image.LANCZOS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--base", required=True, type=Path, help="the first round's dataset")
    parser.add_argument("--emnist", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--printed", type=int, default=5000)
    parser.add_argument("--written", type=int, default=1200)
    parser.add_argument("--hatching", type=int, default=400)
    parser.add_argument("--frames", type=int, default=2600)
    parser.add_argument("--seed", type=int, default=70)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)

    def old(name: str) -> list[dict]:
        rows = [json.loads(line) for line in (args.base / f"{name}.jsonl").open(encoding="utf-8") if line.strip()]
        return [{**row, "image": str((args.base / row["image"]).resolve())} for row in rows]

    def add(prefix: str, count: int, draw) -> list[dict]:  # noqa: ANN001
        rows = []
        for index in range(count):
            image, reply = draw()
            name = f"{prefix}_{index:05d}.png"
            image.save(images / name)
            rows.append({"image": f"images/{name}", "reply": reply, "source": prefix})
        print(f"  {prefix}: {len(rows)}", flush=True)
        return rows

    fonts = find_fonts()
    held = fonts[:: max(2, len(fonts) // 4)]  # as handwriting_vlm_data: its printed test's
    fonts = [f for f in fonts if f not in held]
    glyphs = Emnist(args.emnist, "train")

    def printed() -> tuple[Image.Image, str]:
        style = rng.randint(0, 2**31)

        def make(h: int):  # noqa: ANN202
            pick = random.Random(style)
            return font_writer(pick, pick.choice(fonts), h, False)

        while True:
            try:
                return draw_callout(rng, make, False, drawing_callout)
            except KeyError:  # a mark this font lacks and no stroke draws
                style = rng.randint(0, 2**31)

    def written() -> tuple[Image.Image, str]:
        style = rng.randint(0, 2**31)
        while True:
            try:
                return draw_callout(rng, lambda h: glyphs.writer(random.Random(style), h), True, drawing_callout)
            except KeyError:
                pass

    base = old("train")
    frames = [r for r in base if "target" in r]
    values = [r for r in base if "target" not in r]
    values += add("printed70", args.printed, printed) + add("written70", args.written, written)
    values += add("hatching", args.hatching, lambda: (hatching(rng), "NONE"))
    train = rng.sample(frames, min(args.frames, len(frames))) + values
    val = old("val")
    for row in values + [r for r in val if "target" not in r]:
        if rng.random() < TWO_WAYS:
            # "69" and "6" read either way up: nothing in the image tells, and
            # on drawings the crop as cut is nearly always the right one.
            digits = re.sub(r"[^0-9A-Z]", "", row["reply"])
            either = not digits.strip("01689")
            row["two_ways"] = "upright" if either or rng.random() < 0.6 else "turned"
    rng.shuffle(train)
    for name, rows in {"train": train, "val": val}.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{name}: {len(rows)}, {sum('two_ways' in r for r in rows)} both ways, {sum('target' in r for r in rows)} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
