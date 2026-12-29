#!/usr/bin/env python3
"""
EXPERIMENT: make a Gemma 4 12B folder read images in float16, in place.

A T4 has no bfloat16. In float16 the first layer an image goes through,
vision_embedder.patch_dense, reaches 153,600 where the format ends at 65,504,
and every reply about an image is one word repeated. Its output goes straight
into a LayerNorm, which divides any scale back out, so the layer's weights
divided by 16 give the same reply and stay in range. No server patch needed.

    python scripts/gemma_float16_fix.py models/gemma4-12b-gdt

Safe to run twice: a scaled folder is recognised by the marker it leaves.
"""

import sys
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SCALE = 16.0


def main() -> int:
    folder = Path(sys.argv[1])
    marker = folder / "float16_fix.txt"
    if marker.exists():
        print("already scaled")
        return 0
    found = 0
    for path in sorted(folder.glob("*.safetensors")):
        with safe_open(path, "pt") as handle:
            names = [n for n in handle.keys() if ".patch_dense." in n]
            if not names:
                continue
            metadata = handle.metadata()
            tensors = {n: handle.get_tensor(n) for n in handle.keys()}
        for name in names:
            if not tensors[name].is_floating_point():
                raise SystemExit(f"{name} is quantized; leave it out of the quantization")
            tensors[name] = tensors[name] / SCALE
            print(f"{name} / {SCALE:g}")
            found += 1
        scaled = path.with_suffix(".tmp")
        save_file(tensors, scaled, metadata=metadata)
        scaled.replace(path)
    if found != 2:
        raise SystemExit(f"expected patch_dense's weight and bias, found {found}")
    marker.write_text(f"patch_dense divided by {SCALE:g}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
