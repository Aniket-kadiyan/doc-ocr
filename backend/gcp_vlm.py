"""Start the Qwen server on Google Cloud when the app is about to read with it.

Unless ``OCR_VLM_BASE_URL`` names another server, the first VLM read starts
the VM if it is stopped, starts the model on it, and opens the endpoint with
``scripts/qtracx_poc.py``. The address and model name that script prints are
used, not configured, because the VM's IP changes between boots.
``OCR_VLM_AUTOSTART=gcp`` picks this server even when a base URL is set.
``OCR_VLM_API_KEY`` must hold the gateway's key.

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
ready() { curl -s -m 3 http://127.0.0.1:8001/v1/models | grep -q qwen-gdt; }
if ! systemctl is-active -q qwen-vllm-test; then
  sudo -n systemctl stop qwen-gdt.service
  sudo -n systemctl reset-failed qwen-vllm-test 2>/dev/null || true
  sudo -n systemd-run --unit=qwen-vllm-test --uid=aniket --gid=aniket \
    --working-directory=/home/aniket/qwen-vllm --setenv=HOME=/home/aniket \
    /home/aniket/qwen-vllm/venv/bin/vllm serve /home/aniket/qwen-vllm/qwen-gdt-w4a16 \
    --served-model-name qwen-gdt --host 127.0.0.1 --port 8001 --max-model-len 2048 \
    --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image": 2}' \
    --mm-processor-kwargs '{"size": {"longest_edge": 1048576, "shortest_edge": 4096}}' \
    --max-num-seqs 16 --max-num-batched-tokens 1024 --enforce-eager
fi
for i in $(seq 1 120); do
  if ready; then echo MODEL_READY; exit 0; fi
  systemctl is-active -q qwen-vllm-test || break
  sleep 5
done
sudo -n journalctl -u qwen-vllm-test --no-pager | tail -15
exit 1
"""

_lock = threading.Lock()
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
    if _endpoint is not None:
        return "ready"
    return "failed" if _check_after else "standby"


def endpoint() -> tuple[str, str] | None:
    """The running server's (base URL, model), starting it if need be;
    ``None`` when it could not be started."""

    global _endpoint, _check_after, _starting
    with _lock:
        if time.monotonic() < _check_after:
            return _endpoint
        if _endpoint is None or not _answers(_endpoint[0]):
            _starting = True
            try:
                _endpoint = _start()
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


def _start() -> tuple[str, str]:
    if not poc.GCLOUD:
        raise poc.Problem("gcloud is not installed or not on PATH")
    logger.info("Starting the Google Cloud VLM server; a cold start takes about four minutes")
    if poc.vm_info().get("status") != "RUNNING":
        poc.cli("instances", "start", poc.VM, poc.ZONE_ARG)
        _wait_for_ssh()
    poc.ssh(_START_MODEL)
    done = subprocess.run(
        [sys.executable, str(Path(poc.__file__)), "open"], capture_output=True, text=True, timeout=300
    )
    url = re.search(r"^API base URL: (\S+)$", done.stdout, re.MULTILINE)
    model = re.search(r"^Model: (\S+)$", done.stdout, re.MULTILINE)
    if done.returncode != 0 or not url or not model:
        raise poc.Problem("qtracx_poc.py open failed: " + (done.stderr or done.stdout).strip()[-400:])
    logger.info("Google Cloud VLM server ready at %s", url.group(1))
    return url.group(1).rstrip("/"), model.group(1)


def _wait_for_ssh() -> None:
    for attempt in range(12):
        try:
            poc.ssh("true")
            return
        except poc.Problem:
            if attempt == 11:
                raise
            time.sleep(10)
