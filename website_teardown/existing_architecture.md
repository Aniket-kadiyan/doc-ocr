# Our Existing Architecture (verified against source)

Everything here is `[VERIFIED]` from the real code in `doc-ocr-box/Aniket/doc-ocr`, with file:line. This supersedes any earlier architectural description.

## Backend (`backend/`, ~128 non-test modules; `ocr_pipeline.py` is a 335 KB monolith)

### OCR engine
- Installed in `.venv` (python3.12): **`paddleocr==3.7.0`, `paddlepaddle==3.2.2` (CPU build)**, `paddlex==3.7.2`.
- Entry: `ocr_pipeline.py`. Lazy `import paddle` / `from paddleocr import PaddleOCR` at `ocr_pipeline.py:510-512`. 3.x chosen by version (`is_3x = major>=3 and hasattr(PaddleOCR,"predict")`, `:533-535`); a degraded 2.x path exists as fallback (`:571-596`).
- 3.x pipeline: `PaddleOCR(lang="en", text_detection_model_name="PP-OCRv5_mobile_det", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=True, text_det_thresh=0.2, text_det_box_thresh=0.4)` (`:540-557`).
- Detection and recognition are split into standalone modules so whole-page scans can batch them:
  - Detector `TextDetection("PP-OCRv5_mobile_det", thresh=0.2, box_thresh=0.4)` (`:598-618`).
  - Recognizer `TextRecognition("PP-OCRv6_medium_rec")` (`:636-643`).
  - Text-line orientation `TextLineOrientationClassification("PP-LCNet_x1_0_textline_ori")` (`:645-650`).
- Candidate selection across preprocessing variants is a **hand-written digit-biased scorer** (`ocr_select.py` `digit_quality_score`/`pick_best_candidate`), not Paddle's own ranking.

### Preprocessing (`image_preprocess.py`)
- Ink isolation `cad_ink_to_gray` (`:31-39`): `ink = 255 - max(r,g,b)` + blue bias for blue CAD strokes, then `NORM_MINMAX`. (White-on-black polarity — see memory `cad-ink-gray-is-white-on-black`.)
- Otsu binarization (`:93`); size-based despeckle (`gdt_detect.despeckle`); long-rule suppression before skew PCA (`_suppress_long_lines :42-73`).
- Deskew via PCA (`estimate_skew_angle :76-121`, fires 4°–45°); vertical callouts rotated ±90°.
- Upscale min-edge 280 px (LANCZOS, cap 12×), 36 px pad, CLAHE `clipLimit=3.0`.
- Tiling (`detection_passes.py`): `TILE_MAX_EDGE=2000`, overlap 160, `MAX_INPUT_EDGE=4000`, `MAX_ZOOM=2.0`; angled re-reads at zoom (1.0, 1.5).

### Multi-pass scan flow (`OcrPipeline.segment` `:4997` → `segment_page` `:5632-7592`)
~**13 ordered stages**: `preparing → detecting (N detector-only passes = tiles×variants, bounded by PAGE_SCAN_MAX_DETECTOR_CALLS) → grouping → recognizing (batch) → recovering → context → filtering → rereading → filtering → splitting → slanted → notes → gdt → deduplicating → finalizing`. Detection is itself multi-pass (per-tile × per-variant); rereads/slanted/notes/GD&T are separate passes. **This fan-out is the dominant cost.**

### GD&T (`gdt_detect.py`, `fcf_parse.py` 82 KB, `gdt_pipeline.py`, `gdt_registry.py`)
- Two methods: `contour_topology` and `frame_compartment` (`gdt_detect.py:77-80`); frames found geometrically (rule masks + connected components), hairline handling (`_restore_hairline_marks`).
- Parse: `FeatureControlFrame/Compartment/Field/DatumRef` (`fcf_parse.py:96-218`) → characteristic / tolerance / modifiers (Ⓟ Ⓕ Ⓣ Ⓤ, MMC/LMC) / ordered datums.
- Classifier routes GD&T first: `classify_feature` priority-1 `_detect_gdt` (`feature_classifier.py:263-273`).

### Segmentation / sectioning (`page_layout.py` 48 KB)
- Tabular regions from repeated H/V line intersections; overlapping panels from whitespace/ink density. `MIN_PANELS=4`, `MAX_PANELS=8`. Same table masks for `page` and `section` scope so a value can't change with selection (`:114-128`).
- Fragment→callout clustering `region_cluster.py` (`cluster_boxes`, `merge_fragment_clusters`, `split_mixed_clusters`, `order_clusters`); cached per page (`page_layout_cache.py`).

### Balloon numbering (backend side)
- Backend produces **values/annotations, not final balloon numbers**. Feature typing `classify_feature(text, symbols, geometry)` (`feature_classifier.py:217+`).
- Stacked-value merge `group_stacked_values` (`page_scan.py:584-653`, invoked `ocr_pipeline.py:7514`).
- Sequential `1..N` is an **invariant at persistence** (`checksheet_models.py:220-225`; DB `UNIQUE(revision_id, balloon_number)`, `CHECK(balloon_number>=1)` `checksheet_storage.py:241,259`). **Numbering itself is client-side.**

### Vector PDF path (`pdf_text_layer.py` 87 KB, pypdfium2)
- "~3 orders of magnitude faster than OCR (5 ms vs 30 s)… an accelerator, not a replacement" (`:1-22`). CAD symbol fonts handled (`SYMBOL_FONTS={AIGDT,GDT,AMGDT,ISOGDT}`, glyph remaps). Searchable-scan OCR layers rejected.
- "Two-phase fast/refine" = fast vector-run read + per-region OCR fallback only for note/image areas lacking usable text (`_native_note_regions :1575`, `_ocr_line_text :1555`). Endpoint `/ocr/text-layer`.

### Exports (backend)
- **Backend emits JSON only.** Grep for `openpyxl|xlsxwriter|csv|ElementTree|workbook|to_csv` → **zero** hits. (Excel/CSV/XML/PDF are all frontend — see below.)
- `checksheet_converter.py`: `convert_ts2_json_to_checksheet(...)` (`:655`) → bilingual `{en,hi}` checksheet template JSON with range-validated inputs (`parse_range`, tolerance→min/max). Atomic `save_json` (`:100-132`).
- Scan results are JSON over FastAPI routes (`main.py`); training labels at `/training/export-labels`.

### GPU vs CPU
- **Installed paddle is CPU-only** (verified by executing venv interpreter: `is_compiled_with_cuda()==False`, `get_device()=='cpu'`; wheel is `paddlepaddle`, not `-gpu`).
- Device logic exists and is ready (`ocr_runtime.py`): `configured_ocr_device()` reads `OCR_DEVICE` (default `auto`→None→paddle chooses); `is_gpu_device()`; `validate_configured_device` **hard-fails** a `gpu…` request on a CPU build with "installed PaddlePaddle build has no CUDA support" (`:86-101`, checked `ocr_pipeline.py:521-527`). So forcing GPU today refuses to start rather than silently falling back. **Swapping to a GPU wheel is the unlock.**

### No AI/VLM/LLM
- No `anthropic`/`openai`/`transformers`/`torch`/`ultralytics`/`yolo`/grounding imports anywhere. `import torch` appears **nowhere**. TrOCR is aspirational only (`"trocr": False`, `ocr_pipeline.py:692`). "Symbol vision" (`symbol_vision.py`, `phi_detector.py`) is **classical CV** (template match / Hough / pixel scoring). Entire stack = PaddleOCR + OpenCV heuristics.

### Memory / bottlenecks
- **No "8 GB RAM" reference exists** in code or docs. Only hardware memory note: `OCR_MODEL_POOL.md:18` "Keep the value at 1 on the current 4 GB RTX 2050" (GPU VRAM, deployment doc; local is CPU).
- Single-process: 1 model bundle default (`OCR_MODEL_BUNDLE_COUNT=1`, range 1–8), 1 concurrent inference/bundle (`OCR_CONCURRENT_SCANS_PER_BUNDLE=1`). Scan workers `ThreadPoolExecutor` default 2 (`OCR_SCAN_WORKERS`). Effective slots = `min(bundle_slots, worker_threads)`.
- Work caps: `PAGE_SCAN_MAX_TILES`, `PAGE_SCAN_MAX_DETECTOR_CALLS`, `PAGE_SCAN_MAX_SLANT_NEIGHBOURHOODS`, `TILE_MAX_INPUT_EDGE=4000`.
- Timing: `run_report.py` per-scan plain-text report with per-stage timings + `ResourceSample` (`cpu_seconds`, `rss_bytes`, `available_bytes`), rewrites `.running.log` each stage so an OOM still leaves timings.

> **Caveat:** global `/opt/anaconda3` has paddleocr 2.7.3 / paddlepaddle 2.6.1 — if the app ever runs under that interpreter it hits the degraded 2.x path (no standalone detector/recognizer, no batch recognition). Always run under `.venv`.

## Frontend (`src/`, Next.js + React + zustand; no AI SDK)

### Balloon numbering (`src/lib/annotationNumbers.ts`, `src/store/annotationStore.ts`)
- `renumberValueAnnotations` (`:10-45`): contiguous 1..N over value balloons without touching ids/order. **Primary sort key is a note flag** `note: isNoteAnnotation(a)?1:0` (`:17`) → **notes always get the last numbers**; within a group, sort by existing `number` then array index. Returns original reference if unchanged.
- `moveValueAnnotationToNumber` (`:52-95`): manual reorder; does NOT itself re-apply notes-last — the store wraps it.
- Store funnels **every** mutation through `renumberValueAnnotations` (`setAnnotations`, `addAnnotation(s)`, `updateAnnotation` "an edit can turn a value into a notes block", `removeAnnotation`, `moveAnnotationToNumber` "notes stay after every dimension even when moved by hand").

### Note detection (`src/lib/notes.ts`)
- `isNoteAnnotation` = `NOTE_TYPES.has(type) || splitNotePoints(value).length>=2` where `NOTE_TYPES={"General Note","Note"}`. A block that splits into ≥2 numbered points is a note regardless of type. `splitNotePoints` handles numbered lists and inline sequences.

### Exports (frontend)
- **Excel** (`src/lib/excelExport.ts`, ExcelJS): "Checksheet" worksheet, company header, metadata, frozen header row 7, inspection rows, Part 1..N columns, embedded ballooned + reference PNGs, autofilter; separate "References" sheet.
- **Ballooned PDF** (`src/lib/balloonedPdf.ts`, jsPDF): raster per page + vector balloons/leaders/numbers, header band, A4-landscape "Inspection values" autoTable, optional orphan-labels table.
- **CSV/JSON/XML** (`src/lib/export.ts`): shared table from `buildInspectionSheet`. JSON `{metadata, data:[{header:value}], extra_columns}` (excludes bbox/rotation). CSV = metadata + quoted table (UTF-8 BOM). XML `<inspection><metadata><columns><rows><cell name="Header">`. `findMalformedToleranceAnnotations` blocks export of un-parseable tolerances.
- Shared sheet (`src/lib/project.ts` `buildInspectionSheet :180-232`): headers `["S.no","Label","Value","Tolerance",...extras,"Method","Tool"]`; one row/value sorted by number; then reference-table rows, title-block field rows (after gap), **NOTES rows** (after gap + "NOTES" heading, one row/note point). `toleranceForExport` completes one-sided tolerances else `deriveRange(value)`.
- Project bundle `.docbox.json` (`PROJECT_VERSION=6`), optional `VerificationPayload` POST to `NEXT_PUBLIC_VERIFY_API_URL`.

### Value/tolerance parsing (`src/lib/valueFields.ts`, `dimensionClassifier.ts`)
- `pointDecimals`/`localDecimals` gate European-decimal comma↔dot between digits. `deriveRange = localDecimals(deriveDecimalRange(pointDecimals(raw)))`. `deriveDecimalRange` handles ±, asymmetric `+a,-b`, stacked `+u/-l`, one-sided, angular DMS.
- `classifyDimension` = text-only mirror of backend `feature_classifier.py`; priority regex → `DimensionType` (22-value union kept in sync with `backend/feature_dictionary.py`).

### Frontend ↔ backend (`src/lib/paddleOcrClient.ts`, `scanJobClient.ts`)
- Base URL `NEXT_PUBLIC_OCR_API_URL` → host/port → `http://localhost:8000`. Endpoints: `GET /health`; `POST /ocr/recognize`, `/ocr/segment`, `/ocr/classify`, `/ocr/title-fields`, `/ocr/reference-points`; async `POST /ocr/scan-jobs` + poll `GET /ocr/scan-jobs/{id}` every 400 ms + cancel.
- `runScanJob` sends full-page PNG, optional `source_pdf` + `pdf_render_scale`, `scope_kind`, `page`, `gdt`/`slanted` flags (from `scanSettings`), scope box + `existing_value_boxes` scaled to crop px.
- `SegmentRegion` (frontend) ↔ `ApiSegmentRegion` (snake_case wire): text, confidence, category/subtype/label (rule engine), orientation, rotation, needsReview, recognized, valueBox, orientedBox, page-filter metadata.
- `annotationsFromRegions` (`scanAnnotations.ts`) maps region → `Annotation` (type prefers backend `category` else `classifyDimension`; `range: deriveRange(value)`; `needsReview = region.needsReview || !region.recognized`). Shared by whole-page, section, and vector-PDF paths.

### Settings (`src/lib/scanSettings.ts`, `WorkspaceSettingsPanel.tsx`)
- Browser-local (localStorage + event). Three toggles: **GD&T scan** (default on), **slanted callouts** (default on), **European decimals** (default off). GD&T/slanted sent to backend per scan; European decimals drives `pointDecimals`/`localDecimals`.

### No AI/VLM in frontend
- Grep for `anthropic|openai|claude|vlm|llm` → zero. Deps: dexie, exceljs, jspdf, konva, next, pdfjs-dist, react, zustand. All recognition delegated to the local Python backend.
