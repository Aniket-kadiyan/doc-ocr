#!/usr/bin/env python3
"""
EXPERIMENT: make an installed vLLM 0.32 run Gemma 4 on a T4.

Gemma 4's 512-wide attention heads make vLLM's Triton kernel ask for 96 KiB of
shared memory; a T4 has 64, and every request fails with OutOfResources
(vllm-project/vllm#38918). On cards older than Ampere this gives the kernel
16-wide tiles and one pipeline stage. Other cards are not affected.

    python scripts/vllm_t4_patch.py VENV/lib/python3.12/site-packages/vllm

Safe to run twice. Reinstalling or upgrading vLLM undoes it.
"""

import sys
from pathlib import Path

MARKER = "    # doc-ocr: T4 shared-memory limit (vllm#38918)\n"
ANCHOR = "    # Wider KV tile for the tuned large-head path"
PATCH = (
    MARKER
    + """\
    if current_platform.get_device_capability()[0] < 8 and head_size > 128:
        TILE_SIZE_PREFILL = TILE_SIZE_DECODE = 16
        launch_num_stages = 1

"""
)


def main() -> int:
    path = Path(sys.argv[1]) / "v1/attention/ops/triton_unified_attention.py"
    source = path.read_text()
    if MARKER in source:
        print("already patched")
        return 0
    if source.count(ANCHOR) != 1:
        raise SystemExit(f"{path} is not the vLLM 0.32 this was written for; nothing changed")
    # A new file, not a write in place: uv hard-links packages to its cache.
    patched = path.with_suffix(".tmp")
    patched.write_text(source.replace(ANCHOR, PATCH + ANCHOR))
    patched.replace(path)
    print("patched", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
