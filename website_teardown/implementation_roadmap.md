# Implementation Roadmap

Phased, prioritized. Each phase: files/modules, new components, deps, benefits, risks, acceptance. Nothing here has been built or committed — this is the plan.

---

## Phase 1 — Optimize existing implementation (days)
**Goal:** cut latency with minimal code change.
- **Files:** none application-side for GPU; deployment/env only. For pass pruning: `ocr_pipeline.py` (`segment_page`), `detection_passes.py`, `ocr_runtime.py` (env).
- **New components:** GPU paddle wheel in `.venv`; `OCR_DEVICE=gpu`.
- **Deps:** `paddlepaddle-gpu` (CUDA-matched); a target GPU (decide: ≥16 GB recommended; 4 GB RTX 2050 = detector/quantized only).
- **Benefits:** large latency drop; unblocks everything downstream.
- **Risks:** CUDA/cuDNN matching; VRAM limits bundle count; keep the GPU hard-fail (don't auto-fallback).
- **Acceptance:** `paddle_cuda_compiled=true`; measured per-page time ↓ on `performance_benchmarks.md` set; no accuracy regression.

## Phase 2 — Specialized detection & recognition models (weeks)
**Goal:** replace brute-force detection with a trained oriented detector.
- **Files:** new `backend/detector/` service; `segment_page` detection stage swapped to call it; keep `TextRecognition` (GPU) for reading; keep `SegmentRegion` contract so frontend is untouched.
- **New components:** YOLOv11-obb (or permissive-license equivalent) trained on our labeled drawings; Donut for note/table/title region parsing.
- **Deps:** training GPU; label export (we have `/training/export-labels`); **license review** (Ultralytics AGPL → commercial license or permissive alternative).
- **Benefits:** collapses per-tile×variant sweep to one pass; native rotation handling retires the heuristic slanted pass.
- **Risks:** dataset size/quality; license; detector recall on rare callouts.
- **Acceptance:** `detecting`+`slanted` stage time ↓ sharply; detected-count ≥ current on benchmark; FCF parser still fed correctly.

## Phase 3 — Geometric association & spatial reasoning (weeks)
**Goal:** link leader → dimension → view/feature; enable zones.
- **Files:** new `backend/association/` (graph over detected boxes + leader lines); feeds `classify_feature` and export.
- **New components:** leader-line detector (reuse `_suppress_long_lines` geometry inversely), spatial graph, view assignment (reuse `page_layout.py` panels).
- **Deps:** none new beyond Phase 2 outputs.
- **Benefits:** correctness (dimension↔feature), AS9102 zone mapping, "every dimension accounted for".
- **Risks:** leader-line ambiguity on dense drawings.
- **Acceptance:** on labeled drawings, ≥X% dimensions correctly associated to a view/feature (set X from a pilot).

## Phase 4 — Grounded VLM verification (weeks)
**Goal:** robustness on blurry/scanned without paying VLM cost everywhere.
- **Files:** new `backend/verifier/` behind `InferenceCapacityGate`; confidence gate in `segment_page` routes only low-conf/`needsReview` crops to it.
- **New components:** Qwen2.5-VL-7B or GutenOCR (local), crop-level prompt, agreement/merge with CV read.
- **Deps:** ≥16 GB GPU for 7B FP16 (or quantized/3B on smaller); vLLM optional.
- **Benefits:** recovers degraded-scan reads; keeps median latency low (gated).
- **Risks:** VRAM; must prevent the verifier from overriding correct high-res CV (agreement policy).
- **Acceptance:** accuracy ↑ on a scanned-drawing subset vs CV-only; median latency ~unchanged.

## Phase 5 — Fine-tune on our dataset (ongoing)
**Goal:** the real moat — domain adaptation.
- **Files:** `backend/training/` (expand `/training/export-labels`); dataset store.
- **New components:** fine-tune detector + verifier on our labeled drawings (the thing Pre6's "learns from every job" implies).
- **Deps:** labeled corpus; training GPU; eval set.
- **Benefits:** closes the accuracy gap on *our* customers' drawing styles.
- **Risks:** label quality; overfitting; eval discipline.
- **Acceptance:** measured accuracy ↑ on held-out drawings vs off-the-shelf weights.

## Phase 6 — Benchmark vs representative approaches (ongoing)
**Goal:** prove it.
- **Files:** `performance_benchmarks.md` filled; a repeatable harness over the benchmark drawing set.
- **New components:** ground-truth labels per benchmark drawing; a scoring script (dimension/tolerance/GD&T precision-recall + wall-clock).
- **Deps:** ground truth; (optional) Pre6 outputs **you** collected from your own account (`pre6_evidence/`).
- **Benefits:** evidence-based claims; regression guard.
- **Risks:** ground-truth effort.
- **Acceptance:** a living table: ours (CPU → GPU → +detector → +VLM) vs ground truth, and vs any Pre6 outputs you legitimately captured.

---

## The three highest-priority tasks right now
1. **Decide target GPU, then ship the GPU paddle build** (Phase 1). Biggest win, least code.
2. **Stand up a profiling run** with `run_report.py` on 3–5 representative drawings to quantify where the ~13 stages actually spend time (feeds Phase 2 scoping).
3. **Export our labeled drawings** via `/training/export-labels` and scope the YOLOv11-obb detector (Phase 2) — including the AGPL license decision.
