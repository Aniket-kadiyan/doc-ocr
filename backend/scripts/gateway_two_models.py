#!/usr/bin/env python3
"""
EXPERIMENT: let the VM's gateway pass requests to Qwen or Gemma, whichever the
GPU holds. It was written for one model name. A request naming the model that
is not loaded gets HTTP 503. It also passes on 16 requests at a time, as it was
meant to: asyncio's own threads are the CPU count + 4, which held it to 8. Run on the VM by ``upload_gemma_gcp.sh``:

    python gateway_two_models.py /home/aniket/qwen-service/qtracx_gateway.py

Safe to run twice. The old file is kept beside it as .before-gemma.
"""

import shutil
import sys
from pathlib import Path

CHANGES = [
    ('NAME = "qwen-gdt"\n', 'NAME = "qwen-gdt"\nNAMES = (NAME, "gemma-gdt")\n'),
    ('doc.get("model", NAME) != NAME or', 'doc.get("model", NAME) not in NAMES or'),
    ('return {"model": NAME, "max_tokens"', 'return {"model": doc.get("model", NAME), "max_tokens"'),
    ('"Use qwen-gdt, stream', '"Use qwen-gdt or gemma-gdt, stream'),
    ('if m.get("id") == NAME), {})', 'if m.get("id") in NAMES), {})'),
    ('{"ready": True, "model": NAME,', '{"ready": True, "model": data["data"][0].get("id"),'),
    ('info.get("model") != NAME:', 'info.get("model") not in NAMES:'),
    ('sample = {"model": NAME,', 'sample = {"model": info["model"],'),
]
SIXTEEN = [
    ("import asyncio\n", "import asyncio\nfrom concurrent.futures import ThreadPoolExecutor\n"),
    ("    gpu = asyncio.Semaphore(16)\n", "    gpu = asyncio.Semaphore(16)\n    callers = ThreadPoolExecutor(16)\n"),
    ("await asyncio.to_thread(upstream, CHAT, body)", "await asyncio.get_running_loop().run_in_executor(callers, upstream, CHAT, body)"),
]


def main() -> int:
    path = Path(sys.argv[1])
    source = path.read_text()
    changes = [] if "NAMES = (" in source else CHANGES
    changes = changes + ([] if "callers = " in source else SIXTEEN)
    if not changes:
        print("gateway already takes both models, 16 requests at a time")
        return 0
    for old, new in changes:
        if source.count(old) != 1:
            raise SystemExit(f"the gateway is not the version this was written for ({old!r}); nothing changed")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    backup = Path(f"{path}.before-gemma")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(source)
    print("gateway takes both models, 16 requests at a time")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
