# Model-based auto-ballooning

QTracX uses usable native PDF text first. For raster pages and raster sections,
the ONNX detector finds oriented callouts and PaddleOCR reads them. ONNX runs
on CPU. PaddleOCR uses the configured Paddle device. Manual Draw Value uses
the regular OCR pipeline.

The checkout includes `backend/models/callout_detector.bin`, and both Paddle
requirements manifests include the CPU detector dependencies. The detector is
enabled by default. After pulling this change into an existing deployment,
refresh its normal requirements and remove an existing
`OCR_MODEL_SCAN_ENABLED=0` override if you want model-based scans.

Check `/health` after starting the backend. `model_scan.enabled` reports the
setting, and `model_scan.ready` becomes true once the session loads. Scan a
raster drawing and look for `callout_detector_scan_complete` for that job. To
switch to classic OCR, set `OCR_MODEL_SCAN_ENABLED=0` in the root `.env.local`
or server environment and restart the backend.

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
