# Competitive Feature Matrix

Pre6 column = `[PUBLIC CLAIM]` (marketing; unknown where unstated). Our column = `[VERIFIED]` from code. Pre6 behavior we have not observed is marked **unknown**, not invented. Fill `[OBSERVED]`/`[MEASURED]` cells from `pre6_evidence/` once you run your own account.

| Capability | Pre6 Lens advertised behavior | Our current implementation | Gap | Proposed solution |
|---|---|---|---|---|
| **Drawing reading model** | "A new foundation for reading drawings… human-like cognition" (model undisclosed) | PaddleOCR PP-OCRv5 det + PP-OCRv6 rec + OpenCV heuristics; no learned model | We use classical OCR; they appear to use a learned vision model | Add trained callout detector + VLM verifier (`model_research.md`) |
| **Scanned / blurry / old-photo / hand-sketch** | Claims to handle all four | Otsu + CLAHE + deskew + digit-biased candidate scoring; degrades on noisy scans (our stated pain) | Accuracy gap on degraded rasters | VLM verifier on low-confidence regions; fine-tune on our scans |
| **Rotated dimensions** | Claimed | Slanted pass `_detect_angled_regions` + ±90° orientations; known drop points (memory: slant dedupe) | Partial; lossy at page scale | YOLOv11-**obb** oriented detection replaces heuristic slanted pass |
| **GD&T feature control frames** | "Fast (5 s) Reads GD&T" | `gdt_detect` (frame_compartment + topology) + `fcf_parse` full FCF model | We have real FCF parsing; speed is the gap | Keep FCF parser; feed it detector-proposed frames instead of brute geometry |
| **Speed** | "Fast (5 seconds)" (no methodology) | ~13-stage CPU multi-pass; minutes on large rasters | Large speed gap | GPU paddle wheel (code path ready) + detector replaces per-tile×variant sweep |
| **Auto-ballooning** | "Instant, Accurate" | Backend yields values; client numbers 1..N (`renumberValueAnnotations`), notes last | Comparable feature; speed/accuracy gap upstream | Upstream fixes propagate; numbering already solid |
| **Tolerance parsing** | Implied | `deriveDecimalRange` (±, asym, stacked, one-sided, DMS) + European decimals | Near parity | Keep; add VLM fallback for odd formats |
| **Critical-parameter ID** | "AI auto-identifies critical parameters" | **None** | Missing feature | Rule + model pass flagging KC/critical per standard |
| **Inspection plan / AS9102 FAIR** | "AS9102 compliant FAIRs in minutes", "in any format" | Inspection sheet → Excel/CSV/JSON/XML/PDF; checksheet template JSON; no AS9102 form mapping | No AS9102 Form 3 auto-population | Map our sheet fields → AS9102 Form 1/2/3 |
| **Output formats** | "in any format", "fully customizable" | Excel, ballooned PDF, CSV, JSON, XML, project bundle | Customizable templates missing | Templated export layer |
| **SPC / monitoring** | "AI agents… perform SPC… automated alerts" | **None** | Missing product area | Out of scope for drawing-reading; separate track |
| **Instrument / gauge library** | "Knows your instruments… import calibration certs" | `method`/`tool` fields per annotation only | Missing library | Separate QMS track |
| **Memory / learns from jobs** | "Learns from every job" | **None** | Missing | Fine-tune loop on our labeled dataset (Phase 5) |
| **3D model reading** | Homepage: "reads… 3D models" | **None** (2D only) | Missing | Out of scope for now |
| **Standards compliance** | "All standards: Automotive, Defense, Aerospace" (none named) | Checksheet validation only | Unknown depth both sides | Define per-standard templates as needed |
| **Security posture** | SOC 2 Type II; encrypted at rest+transit; not used for training | Local-only deployment (no cloud) | Different model: our local-only is a **selling point** | Lean into local/on-prem as differentiator |

## Where we can realistically win

1. **Local-only / on-prem.** Pre6 is cloud SaaS ("encrypted in transit", SOC 2). Shops with ITAR/defense data often **cannot** send drawings to cloud. Our local-only stack is a genuine moat if we keep it. `[OUR IMPLEMENTATION]`
2. **Vector PDF speed.** Our text-layer path is already ~5 ms vs 30 s. For vector drawings we may already match or beat "5 seconds" — **measure this** (`performance_benchmarks.md`). `[VERIFIED]` code; speed `[UNKNOWN]` until measured.
3. **Real FCF parsing.** We have a full feature-control-frame model, not just symbol OCR. Keep it; make detection feed it.
