# Pre6 Lens — Competitive Teardown & Our Engineering Blueprint

**Date:** 2026-11-16
**Repo:** `doc-ocr-box/Aniket/doc-ocr` (branch MVP2)
**Scope:** Legitimate competitive analysis of Pre6 "Lens" + an evidence-based map of our own pipeline + a forward engineering plan. No access to Pre6 internals; no fabricated benchmarks.

## Evidence labels used throughout

| Label | Meaning |
|---|---|
| `[VERIFIED]` | Read directly from our source code (file:line cited). |
| `[OUR IMPLEMENTATION]` | How our product behaves today, from our code. |
| `[PUBLIC CLAIM]` | Stated on Pre6's public marketing pages (verbatim where possible). |
| `[HYPOTHESIS]` | Our architectural inference. Not confirmed. |
| `[OBSERVED]` / `[EXPORTED]` / `[MEASURED]` | Reserved for Pre6 app evidence **you** collect from your own licensed account (templates in `pre6_evidence/`). Empty until you fill them. |
| `[UNKNOWN]` | Not established by any source. |

## What was actually done

- **Pre6 public pages** (`pre6.ai/lens`, `pre6.ai/`) fetched and quoted — these are public, not login-gated. See `public_product_analysis.md`.
- **Our backend** (`backend/`, ~128 modules) inspected against real code. See `existing_architecture.md` §Backend.
- **Our frontend** (`src/`) inspected against real code. See `existing_architecture.md` §Frontend.
- **Current open-weight model landscape** researched from papers and model cards. See `model_research.md`.

## What was NOT done (and why)

- **No automated/scripted access to the Pre6 application.** The app behind `pre6.ai/lens/app/...` is login-gated. Driving it with an automated harness to extract its behavior, request/response metadata, and internal data structures for competitive reverse-engineering is what SaaS anti-automation / anti-reverse-engineering terms exist to catch — a deliberate legal-risk decision for founders + counsel, not something to automate into existence. The `pre6_evidence/` templates are designed to be filled from exports **you** obtain by using your own licensed account manually.
- **No fabricated measurements.** Every performance cell is either `[MEASURED]` from a real run or left `[UNKNOWN]`.

## File index

| File | Contents |
|---|---|
| `public_product_analysis.md` | Pre6 Lens public claims, verbatim, with sources. |
| `feature_comparison.md` | Capability matrix: Pre6 advertised vs our implementation vs gap vs proposed fix. |
| `existing_architecture.md` | Verified map of our backend + frontend pipeline. |
| `algorithm_analysis.md` | Likely Pre6 pipeline (hypotheses) vs our actual algorithms. |
| `model_research.md` | Candidate open-weight models/libraries with license, VRAM, tasks, evidence. |
| `implementation_blueprint.md` | Target architecture for a superior drawing-inspection platform. |
| `performance_optimization.md` | Concrete speedups for our current pipeline, ranked. |
| `limitations.md` | Where our pipeline fails today, and where a single-pass VLM predictably fails. |
| `implementation_roadmap.md` | Phased plan (files to touch, deps, risks, acceptance criteria). |
| `performance_benchmarks.md` | **Template** to collect real timing/accuracy on our own drawings. |
| `data_structures.md` | **Template** for our own export shapes + a slot for Pre6 export shapes. |
| `pre6_evidence/` | **Templates** to fill from your own licensed-account exports. |

## The three highest-priority next tasks (summary — detail in roadmap)

1. **Ship a GPU paddle build and wire `OCR_DEVICE=gpu`.** The GPU code path already exists and hard-fails today only because the installed wheel is CPU-only. This is the single biggest latency lever with near-zero code change. `[VERIFIED]`
2. **Replace the brute-force multi-pass detector sweep with a trained layout/callout detector (YOLOv11-obb)** to cut the ~13-stage, per-tile × per-variant detection cost that dominates page-scan time.
3. **Add a VLM verifier as a fallback** only on low-confidence / `needsReview` regions, not as the primary reader — keeping our precise CV where it already works.
