# Implementation Blueprint — Superior Local Drawing-Inspection Platform

**Design principle:** do **not** replace everything with one big VLM. Use specialized models for precise sub-tasks and a reasoning model only for ambiguity. Keep what already works (FCF parser, classifier, vector text layer, client numbering, exports). Stay **local-only** — it's our moat.

## Target pipeline

```
INPUT (PDF / scan / image)
  │
  ├─ Vector PDF? ──yes──► [A] Text-layer fast read (EXISTS: pdf_text_layer.py)  ──┐
  │                                                                               │
  └─ Raster/scan ──► [B] Preprocess (EXISTS: image_preprocess.py)                 │
                         │                                                        │
                         ▼                                                        │
                    [C] Learned detector  ── YOLOv11-det (layout) +               │
                         │                   YOLOv11-obb (oriented callouts)      │
                         ▼                   → replaces brute-force tile×variant   │
                    [D] Region router                                             │
                      ├─ dimension/number region ► PaddleOCR rec (EXISTS, GPU)    │
                      ├─ GD&T frame region ► FCF parser (EXISTS: fcf_parse.py)    │
                      └─ note/table/title region ► Donut OCR-free parser          │
                         │                                                        │
                         ▼                                                        │
                    [E] Confidence gate ── low-conf / needsReview only ──►        │
                         │                   [F] VLM verifier (Qwen2.5-VL /        │
                         │                       GutenOCR) re-reads the crop       │
                         ▼                                                        │
                    [G] Classify + stacked-value merge (EXISTS) ◄─────────────────┘
                         │
                         ▼
                    [H] Spatial association (leader→dimension→feature)  ── graph
                         │
                         ▼
                    [I] Client numbering 1..N, notes last (EXISTS: annotationNumbers.ts)
                         │
                         ▼
                    OUTPUT: inspection sheet → Excel/PDF/CSV/JSON/XML (EXISTS) + AS9102 map (NEW)
```

## Component decisions

| Stage | Build / reuse / buy | Why |
|---|---|---|
| [A] Vector read | **Reuse** `pdf_text_layer.py` | Already ~5 ms; likely already competitive on vector drawings |
| [B] Preprocess | **Reuse** `image_preprocess.py` | Solid; feeds detector |
| [C] Detector | **Build/train** YOLOv11-obb (or permissive equivalent) on our labeled drawings | Kills the dominant cost (per-tile × per-variant sweep); handles rotation natively |
| [D] Router + rec | **Reuse** PaddleOCR rec on **GPU** | Keep precise digit reading; GPU wheel is the unlock |
| [E] GD&T | **Reuse** `fcf_parse.py`, fed by detector frames | We already have real FCF parsing — don't rebuild |
| [F] Verifier | **Integrate** Qwen2.5-VL-7B or GutenOCR, **fallback only** | Robustness on blurry/scanned without paying VLM cost on every region |
| [H] Association | **Build** graph: leader-line → dimension → view/feature | Needed for correctness + AS9102 zone mapping; we have none today |
| [I] Numbering | **Reuse** `renumberValueAnnotations` | Already correct, notes-last |
| Export | **Reuse** + add AS9102 Form 1/2/3 mapping | Close the "FAIR in minutes" gap |

## Why hybrid beats "one VLM for everything"

- A single VLM over a 24 MP drawing either downsamples (loses small stacked tolerances — see `limitations.md`) or is tiled+expensive. A **detector** localizes at full resolution cheaply; the VLM then sees only small crops.
- Our FCF parser already produces auditable, structured GD&T — strictly better than hoping a VLM emits a correct feature control frame as free text.
- Confidence-gated verification spends GPU only where CV is unsure, so median latency stays low while worst-case accuracy rises.

## Stack

- **Backend:** keep FastAPI + the existing scan-job/queue design (`scan_jobs.py`, `inference_gate.py`, `ocr_model_pool.py`). Add a detector service and an optional VLM service behind the same `InferenceCapacityGate`.
- **Models:** PaddleOCR-GPU (det/rec) + YOLOv11-obb (detect) + Donut (region parse) + Qwen2.5-VL/GutenOCR (verify). All local, all open-weight.
- **GPU:** target a **16–24 GB** on-prem card (the 4 GB RTX 2050 only fits detector + PaddleOCR-GPU + a small quantized VLM). Decide hardware before model sizing.
- **Frontend:** unchanged contract — the detector/VLM still return `SegmentRegion`s, so `annotationsFromRegions` + numbering + exports work as-is.
- **Data/DB:** keep SQL checksheet persistence (`checksheet_storage.py`) and project bundle v6. Add a **labeled-drawing store** for fine-tuning (Phase 5).

## Updated after real Pre6 evidence
This blueprint is driven by our verified code + public claims + the published hybrid papers. When you supply real Pre6 exports (`pre6_evidence/`), update: (1) the association/zone design to match their inspection-plan field set; (2) the verifier trigger policy to cover failure modes you see them handle; (3) the AS9102 mapping to match the fields their FAIR populates.
