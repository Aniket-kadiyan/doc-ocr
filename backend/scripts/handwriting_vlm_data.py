#!/usr/bin/env python3
"""
EXPERIMENT: handwriting (and printed callouts) for fine-tuning the VLM.

Builds the examples ``vlm_reader``'s VALUE_PROMPT asks for, beside the GD&T
frames ``scripts/gdt_vlm_data.py`` builds, and joins the two into one dataset:

    python scripts/handwriting_vlm_data.py --emnist SRC/emnist --gnhk SRC/gnhk \\
        --hand-fonts SRC/fonts --frames data2 --out data_gemma

    train.jsonl / val.jsonl     frames + callouts, shuffled
    test_real.jsonl, test_synthetic.jsonl      the frame tests, unchanged
    test_hand_callouts.jsonl    callouts written with EMNIST's test glyphs
    test_hand_lines.jsonl       lines of real handwriting, GNHK's test pages
    test_printed_callouts.jsonl printed callouts: what must not get worse

A callout's line is {"image": ..., "reply": "Ø12 +0.1/0", "source": ...};
a frame's has "target" in place of "reply".

Sources, all free for commercial use: EMNIST (NIST SD19 glyphs), GNHK
(CC BY 4.0, credit GoodNotes), handwriting fonts under the OFL. IAM is left
out: its terms are non-commercial.

Part of the VLM experiment: remove with the files ``vlm_reader.py`` lists.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

BACKEND = Path(__file__).resolve().parent.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from benchmarks.gdt_synthetic import degrade  # noqa: E402
from scripts.gdt_vlm_data import INKS, _weighted, find_fonts  # noqa: E402

# ── What a callout says ──────────────────────────────────────────────────────

NOTES = [
    "THRU", "2 HOLES", "DEBURR", "BREAK EDGES", "SEE NOTE 3", "TYP", "REF", "MATERIAL EN8", "QTY 4", "SECTION A-A",
    "DETAIL B", "HARDEN", "NOT TO SCALE", "SCALE 1:2", "ALL OVER", "DRILL 6 DEEP 12", "REAM 10 H7", "TAP M6", "OK", "CHECKED",
    "GRIND", "WELD", "BOTH SIDES", "EQUI SPACED", "PCD 60", "KEYWAY 6", "REV C", "MS PLATE", "SQ 25", "A/F 17",
]


def _number(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.35:
        return str(rng.randint(1, 400))
    if kind < 0.9:
        return f"{rng.uniform(0.2, 300):.{rng.choice([1, 1, 2, 2, 3])}f}"
    return f"{rng.uniform(0.2, 90):.2f}".replace(".", ",")


def _small(rng: random.Random) -> str:
    return rng.choice(["0.01", "0.02", "0.03", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3", "0.5", "1"])


def callout(rng: random.Random) -> tuple[str, tuple[str, str] | None]:
    """The callout's line, and the two values stacked after it if any."""
    kind = _weighted(
        rng,
        [("plain", 24), ("diameter", 16), ("radius", 8), ("plusminus", 14), ("stack", 12), ("limits", 5),
         ("angle", 7), ("thread", 6), ("count", 6), ("chamfer", 3), ("fit", 4), ("bracket", 4), ("note", 12)],
    )
    lead = "Ø" if rng.random() < 0.45 else ""
    n = _number(rng)
    if kind == "plain":
        return n, None
    if kind == "diameter":
        return f"Ø{n}", None
    if kind == "radius":
        return f"R{n}", None
    if kind == "plusminus":
        return f"{lead}{n} ±{_small(rng)}", None
    if kind == "stack":
        up, low = rng.choice([("+" + _small(rng), "-" + _small(rng)), ("+" + _small(rng), "0"), ("0", "-" + _small(rng))])
        return f"{lead}{n}", (up, low)
    if kind == "limits":
        value = rng.uniform(3, 150)
        return lead, (f"{value + rng.uniform(0.02, 0.6):.2f}", f"{value:.2f}")
    if kind == "angle":
        return f"{rng.choice([15, 30, 45, 60, 90, 120, rng.randint(1, 179)])}°" + (f" ±{rng.choice(['1', '0.5', '2'])}°" if rng.random() < 0.3 else ""), None
    if kind == "thread":
        size, pitch = rng.choice([(4, "0.7"), (5, "0.8"), (6, "1"), (8, "1.25"), (10, "1.5"), (12, "1.75"), (16, "2"), (20, "2.5")])
        return f"M{size}" + (f"X{pitch}" if rng.random() < 0.5 else "") + (f"-{rng.choice(['6H', '6G'])}" if rng.random() < 0.3 else ""), None
    if kind == "count":
        return f"{rng.randint(2, 12)}X {rng.choice(['Ø', 'R', 'M'])}{rng.randint(2, 30)}", None
    if kind == "chamfer":
        return f"{rng.choice(['0.5', '1', '1.5', '2', '3'])}X45°", None
    if kind == "fit":
        return f"Ø{rng.randint(4, 120)} {rng.choice(['H7', 'H8', 'G6', 'K6', 'P6'])}", None
    if kind == "bracket":
        return f"({n})", None
    return rng.choice(NOTES), None


# ── Writing it ───────────────────────────────────────────────────────────────

# Drawn by hand-like strokes: EMNIST has only letters and digits, and most
# handwriting fonts lack Ø or ±.
# A glyph is its ink (255 on 0) and how many of its rows stand above cap height.
Glyph = tuple[np.ndarray, int]


def _stroke_glyph(rng: random.Random, char: str, h: int, pen: int) -> Glyph:
    """``char`` for a cap height of h, in strokes ``pen`` thick."""
    j = lambda v, s=0.05: int(round((v + rng.uniform(-s, s)) * h))  # noqa: E731
    width = {".": 0.25, ",": 0.25, ":": 0.25, "°": 0.4, "-": 0.55, "/": 0.5, "(": 0.35, ")": 0.35, "[": 0.35, "]": 0.35}.get(char, 0.75)
    g = np.zeros((h + h // 2 + 2 * pen, int(width * h) + 2 * pen), np.uint8)
    w = width

    def line(x1: float, y1: float, x2: float, y2: float) -> None:
        middle = (j((x1 + x2) / 2) + pen, j((y1 + y2) / 2) + pen)
        cv2.polylines(g, [np.array([(j(x1) + pen, j(y1) + pen), middle, (j(x2) + pen, j(y2) + pen)])], False, 255, pen, cv2.LINE_AA)

    if char == "Ø":
        cv2.ellipse(g, (j(w / 2) + pen, j(0.52) + pen), (int(rng.uniform(0.27, 0.34) * h), int(rng.uniform(0.3, 0.38) * h)), rng.uniform(-15, 15), 0, 360, 255, pen, cv2.LINE_AA)
        line(0.08, 0.98, 0.68, 0.03)
    elif char == "±":
        line(0.1, 0.38, 0.65, 0.38), line(0.37, 0.12, 0.37, 0.66), line(0.1, 0.86, 0.65, 0.86)
    elif char == "+":
        line(0.1, 0.5, 0.65, 0.5), line(0.37, 0.24, 0.37, 0.78)
    elif char == "-":
        line(0.06, 0.52, 0.48, 0.52)
    elif char == "°":
        cv2.ellipse(g, (j(0.2) + pen, j(0.16, 0.02) + pen), (int(0.12 * h), int(0.13 * h)), 0, 0, 360, 255, pen, cv2.LINE_AA)
    elif char == "/":
        line(0.05, 1.0, 0.42, 0.0)
    elif char in ".:":
        for y in [0.95] if char == "." else [0.35, 0.8]:
            cv2.circle(g, (j(0.1, 0.03) + pen, j(y, 0.02) + pen), max(1, round(pen * rng.uniform(0.6, 0.9))), 255, -1, cv2.LINE_AA)
    elif char == ",":
        line(0.2, 0.88, 0.03, 1.28)
    elif char in "([":
        points = [(0.28, 0), (0.08, 0.3), (0.08, 0.7), (0.28, 1)] if char == "(" else [(0.28, 0), (0.08, 0), (0.08, 1), (0.28, 1)]
        cv2.polylines(g, [np.array([(j(x, 0.02) + pen, j(y, 0.02) + pen) for x, y in points])], False, 255, pen, cv2.LINE_AA)
    elif char in ")]":
        return _stroke_glyph(rng, "(" if char == ")" else "[", h, pen)[0][:, ::-1], pen
    else:
        raise KeyError(char)
    return g, pen


class Emnist:
    """Real handwritten digits and capitals, by character."""

    def __init__(self, folder: Path, split: str) -> None:
        def raw(kind: str, skip: int) -> np.ndarray:
            path = next(folder.rglob(f"*byclass-{split}-{kind}*.gz"))
            return np.frombuffer(gzip.open(path).read(), np.uint8, offset=skip)

        labels = raw("labels", 8)
        # Stored on their side.
        images = raw("images", 16).reshape(-1, 28, 28).transpose(0, 2, 1)
        names = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.glyphs = {c: images[labels == i] for i, c in enumerate(names)}

    def writer(self, rng: random.Random, height: int) -> Callable[[str], Glyph]:
        pen = max(1, round(height * rng.uniform(0.07, 0.13)))
        thin = rng.random() < 0.6

        def glyph(char: str) -> Glyph:
            if char not in self.glyphs:
                return _stroke_glyph(rng, char, height, pen)
            image = rng.choice(self.glyphs[char])
            ys, xs = np.nonzero(image > 60)
            image = image[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            h = max(6, round(height * rng.uniform(0.9, 1.1)))
            w = max(2, round(image.shape[1] * h / image.shape[0]))
            big = cv2.GaussianBlur(cv2.resize(image, (4 * w, 4 * h), interpolation=cv2.INTER_CUBIC), (0, 0), max(0.6, h / 14))
            # A 28 px glyph's edge is a wide grey ramp: cut to a pen's edge,
            # higher up the ramp for a finer pen.
            big = ((big > (150 if thin else 105)) * 255).astype(np.uint8)
            return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA), h - height

        return glyph


def font_writer(rng: random.Random, path: str, height: int, hand: bool) -> Callable[[str], Glyph]:
    probe = ImageFont.truetype(path, 100).getbbox("0")
    font = ImageFont.truetype(path, max(6, round(100 * height / max(probe[3] - probe[1], 1))))
    top = font.getbbox("0")[1]
    pen = max(1, round(height * rng.uniform(0.06, 0.12)))
    missing = font.getmask("\U0010FFFD")

    def glyph(char: str) -> Glyph:
        mask = font.getmask(char)
        if mask.size[0] == 0 or (mask.size == missing.size and bytes(mask) == bytes(missing)):
            return _stroke_glyph(rng, char, height, pen)
        box = font.getbbox(char)
        image = Image.new("L", (max(box[2] - min(box[0], 0), 1) + 2, height + max(height // 2, box[3] - top) + 1), 0)
        ImageDraw.Draw(image).text((-min(box[0], 0) + 1, height - top), char, font=font, fill=255)
        array = np.asarray(image)
        columns = np.nonzero(array.max(axis=0))[0]
        return (array[:, columns.min() : columns.max() + 1] if len(columns) else array), height

    return glyph


def _write_text(canvas: np.ndarray, rng: random.Random, glyph: Callable[[str], Glyph], text: str, x: int, y: int, h: int, hand: bool) -> int:
    """``text`` as ink from (x, y), cap height h; returns where it ends."""
    drift = rng.uniform(-0.04, 0.04) * h if hand else 0.0
    gap = rng.uniform(0.08, 0.2) * h
    for index, char in enumerate(text):
        if char == " ":
            x += round(h * rng.uniform(0.45, 0.75))
            continue
        g, above = glyph(char)
        dy = round(drift * index + (rng.uniform(-0.05, 0.05) * h if hand else 0))
        top = max(0, y + dy - above)
        area = canvas[top : top + g.shape[0], x : x + g.shape[1]]
        np.maximum(area, g[: area.shape[0], : area.shape[1]], out=area)
        x += g.shape[1] + round(gap * (rng.uniform(0.6, 1.4) if hand else 1.0))
    return x


def draw_callout(
    rng: random.Random, make: Callable[[int], Callable[[str], Glyph]], hand: bool, say: Callable = callout
) -> tuple[Image.Image, str]:
    h = rng.randint(18, 64)
    text, stack = say(rng)
    blank = rng.random() < 0.04
    ink = np.zeros((6 * h, 60 * h), np.uint8)
    x0, y0 = 2 * h, 2 * h + h // 2
    right, top, bottom = x0 + 3 * h, y0, y0 + h
    if not blank:
        right = _write_text(ink, rng, make(h), text, x0, y0, h, hand) if text else x0
        if stack:
            small = h if not text or text == "Ø" else round(h * rng.uniform(0.55, 0.8))
            lead = right + (round(0.25 * h) if text else 0)
            space = round(small * rng.uniform(0.2, 0.4))
            top = y0 + h // 2 - space // 2 - small
            bottom = top + 2 * small + space
            right = max(_write_text(ink, rng, make(small), part, lead, top + i * (small + space), small, hand) for i, part in enumerate(stack))
    thickness = max(1, round(h * rng.uniform(0.03, 0.07)))
    if blank or rng.random() < 0.4:
        # The dimension line under it, or a piece of geometry beside it.
        y = bottom + round(h * rng.uniform(0.25, 0.5))
        cv2.line(ink, (x0 - h, y), (right + h, y + (rng.randint(-2, 2) if hand else 0)), 255, thickness, cv2.LINE_AA)
    if blank or rng.random() < 0.15:
        x = right + round(h * rng.uniform(0.3, 0.6))
        cv2.line(ink, (x, top - h), (x, bottom + h), 255, thickness, cv2.LINE_AA)
    m = [round(h * rng.uniform(0.1, 0.6)) for _ in range(4)]
    if not blank:
        # Tall letters, tails and drift reach past the cap height: never cut.
        rows = np.nonzero(ink[top - h // 2 : bottom + h // 2, x0:right].max(axis=1))[0] + top - h // 2
        top, bottom = min(top, rows.min()), max(bottom, rows.max() + 1)
    crop = 255 - ink[max(0, top - m[0]) : bottom + m[1], max(0, x0 - m[2]) : right + m[3]]
    image = Image.fromarray(crop)
    if rng.random() < 0.7:
        image = degrade(
            image,
            blur=rng.choice([0, 0, 0, 3]),
            noise=rng.choice([0.0, 0.0, 5.0, 10.0, 18.0]),
            skew_deg=rng.uniform(-3, 3) if hand and rng.random() < 0.5 else 0.0,
            scale=rng.uniform(0.5, 1.0) if rng.random() < 0.4 else 1.0,
            jpeg_quality=rng.choice([None, None, 40, 60, 85]),
            seed=rng.randint(0, 2**31),
        )
    gray = np.asarray(image.convert("L"), np.float32)[..., None] / 255.0
    colour = np.array(_weighted(rng, INKS), np.float32)
    paper = np.array([rng.uniform(205, 255)] * 3 if hand and rng.random() < 0.4 else [255.0] * 3, np.float32)
    rgb = gray * paper + (1.0 - gray) * colour
    reply = "NONE" if blank else " ".join(p for p in (text, "/".join(stack) if stack else "") if p)
    # Limits after a lone Ø belong to it: "Ø66.16/65.41".
    reply = re.sub(r"^Ø (?=\d)", "Ø", reply)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8)), reply


# ── Real handwriting: GNHK ───────────────────────────────────────────────────


def gnhk_lines(folder: Path, split: str, count: int, rng: random.Random, images: Path, prefix: str) -> list[dict[str, Any]]:
    """Runs of one to five words written on one line, everything around them painted out."""
    pages = [p for p in sorted(folder.rglob("*.json")) if split in str(p.parent).lower() and "__MACOSX" not in str(p)]
    rng.shuffle(pages)
    runs = []
    for page in pages:
        lines: dict[int, list[dict]] = {}
        for word in json.loads(page.read_text(encoding="utf-8")):
            lines.setdefault(word["line_idx"], []).append(word)
        for words in lines.values():
            words.sort(key=lambda w: w["polygon"]["x0"])
            start = 0
            while start < len(words):
                run = words[start : start + rng.randint(1, 5)]
                start += len(run)
                text = " ".join(w["text"] for w in run)
                # "%math%" and the like mark what was not transcribed.
                if all(w.get("type") == "H" for w in run) and text.isascii() and "%" not in text and re.search(r"\w", text):
                    runs.append((page, run, text))
    rng.shuffle(runs)
    # Lines with digits are what the app reads; they are a minority in prose.
    runs.sort(key=lambda r: not re.search(r"\d", r[2]))
    digits = [r for r in runs if re.search(r"\d", r[2])][: count // 2]
    rest = [r for r in runs if not re.search(r"\d", r[2])][: count - len(digits)]
    examples = []
    chosen = sorted(digits + rest, key=lambda r: str(r[0]))
    opened: tuple[Path, np.ndarray] | None = None
    for index, (page, run, text) in enumerate(chosen):
        if opened is None or opened[0] != page:
            picture = next((p for p in (page.with_suffix(s) for s in (".jpg", ".jpeg", ".png")) if p.exists()), None)
            if picture is None:
                continue
            # The polygons are on the photo the right way up, as its EXIF turns it.
            opened = (page, np.asarray(ImageOps.exif_transpose(Image.open(picture)).convert("RGB")))
        full = opened[1]
        polygons = [np.array([(w["polygon"][f"x{i}"], w["polygon"][f"y{i}"]) for i in range(4)], np.int32) for w in run]
        points = np.concatenate(polygons)
        (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
        pad = max(4, (y2 - y1) // 10)
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        crop = full[y1 : y2 + pad, x1 : x2 + pad].copy()
        if min(crop.shape[:2]) < 12:
            continue
        keep = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(keep, [p - (x1, y1) for p in polygons], 255)
        keep = cv2.dilate(keep, np.ones((pad, pad), np.uint8))
        crop[keep == 0] = np.median(crop[keep > 0], axis=0)
        name = f"{prefix}_{index:05d}.png"
        image = Image.fromarray(crop)
        image.thumbnail((1280, 1280))
        image.save(images / name)
        examples.append({"image": f"images/{name}", "reply": text, "source": f"gnhk:{page.stem}"})
    return examples


# ── The dataset ──────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--emnist", required=True, type=Path)
    parser.add_argument("--gnhk", required=True, type=Path)
    parser.add_argument("--hand-fonts", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path, help="a dataset gdt_vlm_data.py built")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--glyph-callouts", type=int, default=3500)
    parser.add_argument("--font-callouts", type=int, default=1500)
    parser.add_argument("--lines", type=int, default=2500)
    parser.add_argument("--printed", type=int, default=1500)
    parser.add_argument("--test", type=int, default=200, help="examples in each callout test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    hand_fonts = sorted(str(p) for p in args.hand_fonts.rglob("*.ttf"))
    printed_fonts = find_fonts()
    # Fonts never trained on, for the printed test.
    held_font = printed_fonts[:: max(2, len(printed_fonts) // 4)]
    train_fonts = [f for f in printed_fonts if f not in held_font]
    print(f"{len(hand_fonts)} handwriting fonts, {len(train_fonts)} + {len(held_font)} printed")

    def callouts(count: int, seed: int, prefix: str, make: Callable[[random.Random, int], Callable[[str], Glyph]], hand: bool) -> list[dict]:
        rng = random.Random(seed)
        examples = []
        for index in range(count):
            # One hand, or one font, through the callout.
            style = rng.randint(0, 2**31)
            image, reply = draw_callout(rng, lambda h: make(random.Random(style), h), hand)
            name = f"{prefix}_{index:05d}.png"
            image.save(images / name)
            examples.append({"image": f"images/{name}", "reply": reply, "source": prefix})
        print(f"  {prefix}: {len(examples)}", flush=True)
        return examples

    def from_fonts(paths: list[str], hand: bool) -> Callable[[random.Random, int], Callable[[str], Glyph]]:
        return lambda rng, h: font_writer(rng, rng.choice(paths), h, hand)

    seed = args.seed
    glyphs = Emnist(args.emnist, "train")
    values = callouts(args.glyph_callouts, seed + 1, "hand_glyph", glyphs.writer, True)
    del glyphs
    values += callouts(args.font_callouts, seed + 2, "hand_font", from_fonts(hand_fonts, True), True)
    values += callouts(args.printed, seed + 3, "printed", from_fonts(train_fonts, False), False)
    values += gnhk_lines(args.gnhk, "train", args.lines, random.Random(seed + 4), images, "gnhk")
    tests = {
        "test_hand_callouts": callouts(args.test, seed + 11, "handtest", Emnist(args.emnist, "test").writer, True),
        "test_printed_callouts": callouts(args.test, seed + 12, "printedtest", from_fonts(held_font, False), False),
        "test_hand_lines": gnhk_lines(args.gnhk, "test", args.test, random.Random(seed + 13), images, "gnhktest"),
    }

    def frames(name: str) -> list[dict]:
        with (args.frames / f"{name}.jsonl").open(encoding="utf-8") as handle:
            examples = [json.loads(line) for line in handle if line.strip()]
        for example in examples:
            source, copy = args.frames / example["image"], args.out / example["image"]
            if not copy.exists():
                copy.hardlink_to(source.resolve())
        return examples

    rng = random.Random(seed)
    rng.shuffle(values)
    val, values = values[:160], values[160:]
    train = frames("train") + values
    rng.shuffle(train)
    written = {
        "train": train,
        "val": frames("val") + val,
        "test_real": frames("test_real"),
        "test_synthetic": frames("test_synthetic"),
        **tests,
    }
    for name, examples in written.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"{name}: {len(examples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
