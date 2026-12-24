"""Keep a developer's .env.local model switches out of the tests.

``main`` copies .env.local into the environment on its first import. With the
Qwen switches on there, tests that fake PaddleOCR would read through the live
server instead, and a test that turns a switch off would see it come back when
it first imports ``main``. Import it once here, then drop the switches and the
endpoint settings; tests that want them set them. The API key stays for the
live-model tests, which skip without it.
"""

import os

import gcp_vlm
import main  # noqa: F401  (loads .env.local once, before any test)

# Google Cloud is the default endpoint; no test may start the real VM.
gcp_vlm.poc.GCLOUD = None

for _name in (
    "OCR_VLM_READ_ENABLED",
    "OCR_VLM_REFERENCE_ENABLED",
    "OCR_VLM_MODEL",
    "OCR_VLM_BASE_URL",
    "OCR_VLM_CONCURRENCY",
    "OCR_VLM_EXTRA_BODY",
    "OCR_VLM_AUTOSTART",
    "OCR_DETECTOR_GPU",
):
    os.environ.pop(_name, None)
