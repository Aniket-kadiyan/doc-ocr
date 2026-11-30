# Optional model-based auto-ballooning

QTracX uses usable native PDF text first. For raster pages and raster sections,
the optional ONNX detector finds oriented callouts and PaddleOCR reads them.
ONNX runs on CPU; the Paddle device and inference capacity settings are
unchanged. Manual Draw Value never uses the detector.

From the repository root in PowerShell, install the add-on into the backend
environment you actually run (use `.venv` instead of `.venv-gpu` for CPU):

~~~powershell
.\backend\.venv-gpu\Scripts\python.exe -m pip install -r backend\requirements-model-detector.txt
~~~

1. Put an approved, compatible model at
   `backend/models/callout_detector.bin`. The file is deliberately ignored by
   Git and is not included in a standard installation.
2. Set `OCR_MODEL_SCAN_ENABLED=1` in the root `.env.local` or server
   environment and restart the backend. The default is `0`.
3. Check `/health`: `model_scan.enabled` reports the setting and
   `model_scan.ready` becomes true once the session is loaded. A
   `callout_detector_scan_complete` log confirms that a particular job used
   the detector. Set the flag back to `0` and restart to roll back.

Missing or failed model loads/inference use classic OCR. Jobs requesting OCR
debug dumps, or with the slanted-value option off, stay on classic OCR to
preserve those settings. Recognition, notes, and optional GD&T finish
before the result is returned. Progress exposes counts and stages only.
Cancelled jobs never add balloons.

All model recovery passes are children of the existing authenticated scan
job. The configured job-worker count and Paddle model-pool limits are
unchanged. ONNX inference is serialized separately (one CPU detector call
at a time); PDFium reads and renders share a process-wide lock. A running
model call is not forcibly interrupted, but cancellation is checked before
the next zoomed view, recovery pass, or OCR batch.

For internal validation, compare classic and model scans of the same
scanned PDF and image; check page/section alignment and rotated-page crops.
Also verify text-layer priority, manual Draw Value, and cancellation.
Comma decimals are an opt-in workspace setting. Notes number after values.

The sealed file format does not confer redistribution rights. Confirm the
weights' provenance and client deployment rights before distributing a model.
The on-disk seal is packaging, not a security or licensing boundary.
