# Algorithm Analysis — Pre6 (hypothesis) vs Ours (verified)

## Pre6 Lens — likely pipeline `[HYPOTHESIS]`

No Pre6 internals were accessed. The following is inferred from public claims (`public_product_analysis.md`) and the current state of the art (`model_research.md`). Each inference is tagged with the evidence it rests on.

1. **Learned vision reader, not classical OCR.** `[HYPOTHESIS]` — grounded in the verbatim claim *"Unlike traditional OCR that only works on clean images… human-like cognition"* and the four hard cases they advertise (blurry, hand-sketch, old photo, rotated). Classical OCR fails precisely there; a product marketed on beating them is almost certainly a **fine-tuned vision-language model (VLM) or a grounded detector + VLM parser** that outputs text + boxes + types in one learned pass.
2. **Domain fine-tuning is the moat.** `[HYPOTHESIS]` — "purpose-built for manufacturing", "learns from every job". Open backbones (Qwen2.5-VL etc.) don't read dense GD&T out of the box; the differentiator is a proprietary **manufacturing-drawing training set** + fine-tune, exactly the recipe in the public papers (arXiv 2505.01530, 2510.21862).
3. **Agentic post-layer.** `[HYPOTHESIS]` — "agentic QMS", "AI agents… perform SPC", "critical parameters", "AS9102 FAIRs". The ballooning reader is one tool; a reasoning/agent layer assembles inspection plans, matches gauges, runs SPC. The "5 seconds" refers to the **read**, not the whole QMS.
4. **Cloud GPU inference.** `[HYPOTHESIS]` — SOC 2, "encrypted in transit", a hosted app. "5 seconds" on complex scanned drawings implies real GPU, not CPU.

**What would confirm/refute this** (fill from `pre6_evidence/`, using your own account): the **shape of their export** (grounded boxes+types ⇒ detector/VLM), their **balloon-numbering order** (reading strategy), **what they nail vs fumble** (single-pass VLM vs staged CV), and **timing by drawing type** (flat 5 s regardless of density ⇒ single model pass; scaling with density ⇒ staged pipeline).

## Ours — actual algorithms `[VERIFIED]`

| Stage | Our algorithm | File |
|---|---|---|
| Ink isolation | `cad_ink_to_gray` (255−max(rgb) + blue bias), white-on-black | `image_preprocess.py:31-39` |
| Binarize | Otsu | `image_preprocess.py:93` |
| Deskew | PCA skew estimate, ±90° for verticals | `image_preprocess.py:76-139` |
| Tiling | 2000 px tiles, 160 overlap, zoom≤2 | `detection_passes.py` |
| Detect | PP-OCRv5_mobile_det, per-tile × per-variant sweep | `ocr_pipeline.py:598-618,742-748` |
| Recognize | PP-OCRv6_medium_rec, batched | `ocr_pipeline.py:636-643,838-844` |
| Candidate pick | hand-written digit-biased scorer | `ocr_select.py` |
| Stacked merge | `group_stacked_values` | `page_scan.py:584-653` |
| Slanted | `_detect_angled_regions` (zoom 1.0/1.5) | `ocr_pipeline.py:4292` |
| Notes | `_detect_notes_blocks` | `ocr_pipeline.py:3028` |
| GD&T detect | frame_compartment + contour_topology | `gdt_detect.py` |
| GD&T parse | full FCF model | `fcf_parse.py:96-218` |
| Classify | `classify_feature` priority ladder | `feature_classifier.py:217+` |
| Vector path | pypdfium2 text layer + per-region OCR fallback | `pdf_text_layer.py` |

**Core architectural contrast:** Pre6 (likely) runs **one learned model** that jointly reads+locates+types; we run a **~13-stage deterministic CV pipeline** where each stage is a separate pass. Theirs is fast and robust on messy input but can hallucinate; ours is precise and auditable where it works but slow (CPU, brute-force fan-out) and brittle on degraded scans.

**Strategic read:** don't throw away the staged pipeline — it's accurate and explainable on clean/vector drawings and gives us real FCF parsing. Add a **learned detector** to kill the brute-force detection fan-out, and a **VLM verifier** only where our confidence is low. That captures their robustness without discarding our precision or our local-only property. Detail in `implementation_blueprint.md`.
