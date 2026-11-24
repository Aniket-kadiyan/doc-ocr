# Model & Technology Research

Current open-weight candidates for an industrial drawing-reading pipeline. Capability figures are from the cited public sources; **VRAM/throughput are approximate — verify on our own hardware.** No benchmark here is fabricated; unknowns are marked.

## Published pipelines that match our problem exactly (read these first)

- **"A Multi-Stage Hybrid Framework for Automated Interpretation of Multi-View Engineering Drawings Using Vision Language Model"** — arXiv **2510.21862** (Khan et al., ICIEA 2026). Stage 1 **YOLOv11-det** (views/title block/notes), Stage 2 **YOLOv11-obb** (oriented annotations: measures, GD&T, surface roughness), Stage 3 **two Donut VLMs** (textual + numerical parsing). Output = machine-readable JSON. Dataset 1,000 manually annotated drawings. Reports "high F1" (exact numbers in full paper). **This is essentially the architecture we should adopt.**
- **arXiv 2505.01530** — YOLOv11-obb + Donut, 1,367 publicly sourced drawings, **9 categories** (GD&T, general tolerances, material, measures, notes, radii, surface roughness, …).
- GD&T symbol detection with YOLO families: IJAI deep-learning GD&T classifier; Reddy et al. (J. Intelligent Manufacturing) compared YOLOv11 / Faster R-CNN / RetinaNet on CAD-drawing GD&T symbols. No public downloadable GD&T dataset surfaced — expect to build our own (we already have labeled drawings).

**Takeaway:** the field has converged on **detector (YOLOv11, obb for rotated) → VLM/Donut parser → JSON**. That is a local, open-weight, GPU-friendly recipe and maps cleanly onto our existing FCF parser and classifier.

## Candidate components

| Model / lib | Role | License | Size / VRAM (approx, verify) | Tasks | Evidence | Fit for us |
|---|---|---|---|---|---|---|
| **YOLOv11-det / -obb** (Ultralytics) | Layout + oriented callout detection | AGPL-3.0 (commercial license available) | small; fast on modest GPU | boxes / oriented boxes | arXiv 2510.21862, 2505.01530 | **High** — replaces our brute-force detection sweep. AGPL needs a commercial license for closed product. |
| **DocLayout-YOLO** | Document layout detection | AGPL-3.0 | ~50M params; paper 85.5 FPS | layout regions | Modal/comparison + paper | Medium — layout only; AGPL constraint |
| **Donut** (naver-clova) | OCR-free region → structured text | MIT | ~200M; modest GPU | region parsing to JSON | arXiv 2510.21862 uses it | **High** — parses detected callouts; permissive license |
| **GOT-OCR 2.0** | General OCR transformer | MIT / Apache (sources conflict — check model card) | ~580M; needs GPU for practical speed | end-to-end OCR | Modal comparison, HF | Medium — strong OCR, confirm license |
| **Qwen2.5-VL-7B** | General VLM / verifier | Apache-2.0 (7B); 72B = Tongyi Qianwen | FP16 ~16–18 GB; Q8 ~10 GB; Q4 ~6 GB (aggregator figures) | read / detect / ground / reason | HF model card; clore.ai guide | **High as verifier**, heavy as primary |
| **Qwen2.5-VL-3B** | Lighter VLM | Apache-2.0 | fits ~8–12 GB | same, smaller | HF | Good for constrained GPU |
| **GutenOCR** (Roots.ai) | Grounded OCR front-end | open weights, "license compatible with upstream" (verify) | fine-tune of Qwen2.5-VL-3B/7B | reading + detection + grounding via prompt | arXiv 2601.14490 (Jan 2026): composite grounded-OCR 0.40→0.82 vs backbone on 10.5K pages | **High** — grounded OCR is exactly our "read + locate" need |
| **dots.ocr** | Multilingual layout+OCR in one VLM | MIT | ~1.7B LLM base; recommends vLLM | layout parsing + OCR | HF model card; dots.ocr-bench 1,493 imgs | Medium-High — permissive, single model |
| **PaddleOCR PP-OCRv5/v6** (current) | Det + rec | Apache-2.0 | small; **runs on CPU today** | det / rec | our code | **Keep** — baseline + GPU build |

### License caution
YOLO (Ultralytics) and DocLayout-YOLO are **AGPL-3.0**. For a closed, distributed product that is a real constraint — either buy Ultralytics' commercial license or use a permissively licensed detector (e.g. a from-scratch or Apache/MIT detector). Donut (MIT), Qwen2.5-VL-7B (Apache), dots.ocr (MIT), GOT-OCR (confirm) are friendlier. **Confirm every license on the model card before shipping.**

### VRAM reality check
- Qwen2.5-VL-7B FP16 ≈ 16–18 GB; an on-prem shop GPU (e.g. a 16–24 GB card) runs it; the 4 GB RTX 2050 named in our deployment doc does **not** — it fits only a small detector + Donut + quantized small VLM, or PaddleOCR-GPU. **Hardware choice gates model choice — decide the target GPU first.**
- Numbers above are from mixed aggregator sources, not our measurements. **Benchmark on the actual target GPU before committing.**

## Sources
- https://arxiv.org/abs/2510.21862 · https://arxiv.org/pdf/2505.01530v3 · https://arxiv.org/abs/2601.14490 (GutenOCR)
- https://huggingface.co/papers/2510.21862 · dots.ocr model cards (HF) · DocLayout-YOLO paper
- https://frontend.modal.com/blog/8-top-open-source-ocr-models-compared · clore.ai Qwen2.5-VL guide
- GD&T YOLO: IJAI 25310; Springer s10845-025-02669-3
