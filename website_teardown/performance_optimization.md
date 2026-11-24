# Performance Optimization — Our Current Pipeline

Ranked by expected impact ÷ effort. All targets are from `[VERIFIED]` code. **Measure before/after with `performance_benchmarks.md`** — no speedup here is assumed proven.

## 1. GPU PaddlePaddle build — highest impact, lowest code change
- **Now:** installed wheel is CPU-only; `paddle.is_compiled_with_cuda()==False`. Forcing `OCR_DEVICE=gpu` **hard-fails at startup** (`ocr_runtime.py:86-101`, `ocr_pipeline.py:521-527`) — the GPU code path already exists and is wired (`_device_kwargs`, `configured_ocr_device`).
- **Do:** install `paddlepaddle-gpu` matching the target CUDA; set `OCR_DEVICE=gpu`. No application code change.
- **Risk:** CUDA/cuDNN version matching; VRAM (4 GB RTX 2050 is tight — keep `OCR_MODEL_BUNDLE_COUNT=1`). **Decide target GPU first.**
- **Acceptance:** status reports `paddle_cuda_compiled=true`, `ocr_device_effective=gpu`; measured per-page scan time drops materially on the benchmark set.

## 2. Collapse the detection fan-out — highest *algorithmic* win
- **Now:** detection runs per-tile × per-variant, bounded by `PAGE_SCAN_MAX_DETECTOR_CALLS`; this dominates the ~13-stage flow.
- **Do (short term):** profile `run_report.py` per-stage timings on real drawings; cut the lowest-yield variants/passes; raise tile size where detection is the bottleneck, not recognition.
- **Do (real fix):** replace the sweep with a trained **YOLOv11-obb** detector (one GPU pass) — see blueprint/roadmap Phase 2.
- **Acceptance:** `detecting` stage time falls sharply with no drop in detected-count on the benchmark set.

## 3. Concurrency tuning
- **Now:** 1 bundle, 1 inference/bundle, 2 scan workers (`ocr_capacity.py`, `scan_jobs.py`). On a bigger CPU/GPU, raise `OCR_MODEL_BUNDLE_COUNT` and `OCR_SCAN_WORKERS` within `min(bundle_slots, worker_threads)`.
- **Risk:** RSS scales with bundles; watch `ResourceSample.rss_bytes`.
- **Acceptance:** higher throughput under concurrent scans without OOM in `run_report`.

## 4. Prefer the vector text-layer path aggressively
- **Now:** `pdf_text_layer.py` is ~3 orders of magnitude faster (5 ms vs 30 s). Ensure every vector/CAD PDF takes it and only falls back to OCR per-region.
- **Do:** verify `has_usable_text_layer` gating isn't over-rejecting; confirm CAD-exported PDFs hit the fast path.
- **Acceptance:** vector drawings complete in well under a second end-to-end (measure vs Pre6's "5 seconds").

## 5. Reread / slanted / notes pass pruning
- **Now:** `rereading`, `slanted`, `notes` are separate passes with their own caps (`PAGE_SCAN_MAX_SLANT_NEIGHBOURHOODS` etc.).
- **Do:** gate rereads on confidence so clean regions skip them (memory: `recognize-paddle-early-accept` 0.95 shortcut already exists — ensure it's effective); skip the slanted pass when the detector (Phase 2) already returns oriented boxes.
- **Acceptance:** reread/slanted stage time drops on clean drawings with no accuracy loss.

## Do-NOT list (avoid wasted effort — from memory + code)
- Don't chase 1× zoom or section-gating for speed (memory `page-scan-time-budget`: dead ends).
- Don't add crop padding before the batch recognizer (memory `primary-batch-crop-padding`: no detector in front).
- Don't silently fall back CPU↔GPU — the hard-fail is intentional; keep it.

## Measurement protocol
Use `run_report.py` (already writes per-stage timings + RSS). For each benchmark drawing record: total time, per-stage times, max RSS, detected/recognized counts. Put results in `performance_benchmarks.md`. Compare CPU baseline → GPU → GPU+detector.
