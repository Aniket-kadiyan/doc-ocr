"""Start the model server on Google Cloud when the app is about to read with it.

Unless ``OCR_VLM_BASE_URL`` names another server, the first VLM read starts
the VM if it is stopped, starts the model on it, and opens the endpoint with
``scripts/qtracx_poc.py``. The address that script prints is used, not
configured, because the VM's IP changes between boots.
``OCR_VLM_AUTOSTART=gcp`` picks this server even when a base URL is set.
``OCR_VLM_API_KEY`` must hold the gateway's key.

The VM holds Gemma (the default) and Qwen, and its GPU has room for one at a
time. ``choose`` picks which; the choice lasts until the backend restarts.
``scripts/upload_gemma_gcp.sh`` put Gemma there.

Needs ``gcloud`` signed in to the project. A cold start takes about four
minutes, and the scan that triggers it waits. Nothing here stops the VM or
closes the port:

    python scripts/qtracx_poc.py close
    gcloud compute instances stop qwen-gdt-t4 --zone=asia-south1-b --project=qtracx
"""

from __future__ import annotations

import http.client
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from scripts import qtracx_poc as poc

logger = logging.getLogger(__name__)

# How long an answer is trusted before the endpoint is looked at again.
RECHECK_SECONDS = 60.0
# After a failed start, scans read with PaddleOCR this long before a new try.
RETRY_SECONDS = 300.0

# The VM boots qwen-gdt.service (slow, one request at a time) on the same port
# and GPU; the vLLM server replaces it until the next boot.
_START_MODEL = """set -e
ready() { curl -s -m 3 http://127.0.0.1:8001/v1/models | grep -q $NAME; }
if ! systemctl is-active -q $UNIT; then
  sudo -n systemctl stop qwen-gdt.service qwen-vllm-test gemma-vllm 2>/dev/null || true
  sudo -n systemctl reset-failed $UNIT 2>/dev/null || true
  sudo -n systemd-run --unit=$UNIT --uid=aniket --gid=aniket \
    --working-directory=/home/aniket/qwen-vllm --setenv=HOME=/home/aniket \
    /home/aniket/qwen-vllm/venv/bin/vllm serve /home/aniket/qwen-vllm/$NAME-w4a16 \
    --served-model-name $NAME --host 127.0.0.1 --port 8001 --max-model-len 2048 \
    --gpu-memory-utilization 0.92 --max-num-seqs 16 $FLAGS
fi
for i in $(seq 1 120); do
  if ready; then echo MODEL_READY; exit 0; fi
  systemctl is-active -q $UNIT || break
  sleep 5
done
sudo -n journalctl -u $UNIT --no-pager | tail -15
exit 1
"""

# model -> (name the gateway knows it by, systemd unit, vLLM flags of its own).
# Its weights are in /home/aniket/qwen-vllm/<name>-w4a16. A T4 has no bfloat16.
# Gemma's CUDA graphs halve the time per answer token (97 to 42 ms) and change
# no read; Qwen was not tried with them.
MODELS = {
    "gemma": (
        "gemma-gdt",
        "gemma-vllm",
        """--dtype float16 -cc.mode=none -cc.cudagraph_mode=full --generation-config vllm --max-num-batched-tokens 2048 \
    --limit-mm-per-prompt '{"image": 2, "audio": 0, "video": 0}' \
    --mm-processor-kwargs '{"max_soft_tokens": 280}'""",
    ),
    "qwen": (
        "qwen-gdt",
        "qwen-vllm-test",
        """--enforce-eager --max-num-batched-tokens 1024 --limit-mm-per-prompt '{"image": 2}' \
    --mm-processor-kwargs '{"size": {"longest_edge": 1048576, "shortest_edge": 4096}}'""",
    ),
}

_lock = threading.Lock()
_selected = "gemma"
_endpoint: tuple[str, str] | None = None
_check_after = 0.0
_starting = False


def enabled() -> bool:
    """Whether reads go to this server: the default, and in place of Groq,
    which must never be sent a drawing."""

    base_url = os.environ.get("OCR_VLM_BASE_URL", "").strip().lower()
    return (
        os.environ.get("OCR_VLM_AUTOSTART", "").strip().lower() == "gcp"
        or not base_url
        or "groq.com" in base_url
    )


def state() -> str:
    """``standby`` (not needed yet), ``starting``, ``ready`` or ``failed``.
    Only looks: it takes no lock, which a start holds for minutes, and never
    starts the VM."""

    if _starting:
        return "starting"
    if _endpoint is not None and _endpoint[1] == MODELS[_selected][0]:
        return "ready"
    return "failed" if _check_after else "standby"


def selected() -> str:
    """The model scans read with, a key of ``MODELS``."""

    return _selected


def choose(model: str) -> None:
    """Read with ``model`` from now on. The server changes over on the next
    ``endpoint``, which takes a few minutes."""

    global _selected, _check_after
    MODELS[model]
    _selected = model
    _check_after = 0.0


def endpoint() -> tuple[str, str] | None:
    """The running server's (base URL, model), starting it if need be;
    ``None`` when it could not be started."""

    global _endpoint, _check_after, _starting
    with _lock:
        model = _selected
        loaded = _endpoint is not None and _endpoint[1] == MODELS[model][0]
        if time.monotonic() < _check_after and (loaded or _endpoint is None):
            return _endpoint
        if not loaded or not _answers(_endpoint[0]):
            _starting = True
            try:
                _endpoint = _start(model)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError, poc.Problem) as error:
                logger.warning("Google Cloud VLM server did not start; reading with PaddleOCR: %s", error)
                _endpoint = None
            finally:
                _starting = False
        _check_after = time.monotonic() + (RECHECK_SECONDS if _endpoint else RETRY_SECONDS)
        return _endpoint


def _answers(base_url: str) -> bool:
    """Whether the gateway is there: it turns away a request without a key."""

    url = urlsplit(base_url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 401
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def start_script(model: str) -> str:
    name, unit, flags = MODELS[model]
    return _START_MODEL.replace("$NAME", name).replace("$UNIT", unit).replace("$FLAGS", flags)


def _start(model: str) -> tuple[str, str]:
    if not poc.GCLOUD:
        raise poc.Problem("gcloud is not installed or not on PATH")
    logger.info("Starting %s on Google Cloud; a cold start takes about four minutes", model)
    if poc.vm_info().get("status") != "RUNNING":
        poc.cli("instances", "start", poc.VM, poc.ZONE_ARG)
        _wait_for_ssh()
    poc.ssh(start_script(model))
    done = subprocess.run(
        [sys.executable, str(Path(poc.__file__)), "open"], capture_output=True, text=True, timeout=300
    )
    url = re.search(r"^API base URL: (\S+)$", done.stdout, re.MULTILINE)
    if done.returncode != 0 or not url:
        raise poc.Problem("qtracx_poc.py open failed: " + (done.stderr or done.stdout).strip()[-400:])
    logger.info("Google Cloud VLM server ready at %s", url.group(1))
    return url.group(1).rstrip("/"), MODELS[model][0]


def _wait_for_ssh() -> None:
    for attempt in range(12):
        try:
            poc.ssh("true")
            return
        except poc.Problem:
            if attempt == 11:
                raise
            time.sleep(10)
