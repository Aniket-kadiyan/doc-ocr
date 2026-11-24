# Data Structures

## Ours — `[VERIFIED]` from code

### `Annotation` (`src/types/annotation.ts:82-125`)
`id, number, label, value, type (DimensionType, 22-value union), confidence, bbox{x,y,width,height}, rotation, orientedBox?{...,rotation}, page, createdAt, kind?("dimension"|"label"), needsReview?, hidden?, method?, tool?, titleKeyword?, range?, extras?`

### `SegmentRegion` (wire `ApiSegmentRegion`, snake_case) — `src/lib/paddleOcrClient.ts:151-213`
`text, raw_text?, confidence, type?, category?(rule engine), subtype?, label?, orientation, rotation, needs_review, recognized, page_filter_rule?, page_filter_reason?, bbox, oriented_box?`. Response adds `coordinate_space:"scope"|"page"`, counts, `review_candidates`, `candidate_outcomes`.

### Inspection sheet (`src/lib/project.ts buildInspectionSheet:180-232`)
Headers `["S.no","Label","Value","Tolerance", ...extraColumns, "Method","Tool"]`. Row order: value rows (by number) → reference-table rows → title-block field rows → NOTES rows (notes always last; mirrors `renumberValueAnnotations`).

### Inspection JSON (`src/lib/export.ts buildInspectionJSON:52-85`)
`{ metadata: DocumentMetadata, data: Array<Record<header,string>>, extra_columns: string[] }`. Excludes bbox/rotation by design.

### Inspection XML (`src/lib/export.ts exportXML:128-172`)
`<inspection><metadata>(partName/documentNumber/revisionNumber)<columns><rows>(<row><cell name="Header">value</cell>…)`.

### Checksheet template JSON (`backend/checksheet_converter.py:655-691`)
`{ template_id, template_name:{en,hi}, description, version, created_by, items:[ header_row, …data_rows ] }`; cells `label_node`/`input_node`/`section_cell`, bilingual labels, range-validated inputs (tolerance→min/max via `parse_range`).

### Project bundle (`src/lib/project.ts`, `PROJECT_VERSION=6`)
`{ format:"doc-ocr-box.project", version:6, projectName, savedAt, source(dataURL), annotations[], scanCandidates[], metadata, referenceTables[], balloonStyle, pageRotations, verification? }`.

### Scan-job snapshot (`src/lib/scanJobClient.ts:62-126`)
Progress: `stage, percent, pass/tile/object/batch counters, queue stats, liveness, overlay`. Result: `regions[] + detected/recognized/eligible/excluded/reviewRequired/unread/skippedExisting counts + review/other candidates + filterRuleCounts`.

## Pre6 Lens — `[UNKNOWN]` until you export from your own account
Fill from a real export you download (`pre6_evidence/`). Capture:
- [ ] Export file format(s) actually offered (xlsx? json? pdf? csv?)
- [ ] If JSON: top-level keys, per-characteristic object fields
- [ ] Bounding boxes present? Coordinate system / origin / units?
- [ ] Balloon numbering convention (order, gaps, how notes/GD&T are numbered)
- [ ] Per-characteristic attributes: nominal, +tol, −tol, GD&T frame representation, feature type, zone/sheet, method/gauge
- [ ] Confidence values exposed?
- [ ] Relationships (dimension↔view, leader↔feature) represented?
- [ ] Metadata block (part no, revision, standard)

### Field-mapping worksheet (ours ↔ theirs) — fill when evidence exists
| Our field | Pre6 field (observed) | Same meaning? | Notes |
|-----------|------------------------|---------------|-------|
| `number` | | | |
| `value` | | | |
| `range`/Tolerance | | | |
| `type` (DimensionType) | | | |
| `bbox` | | | |
| GD&T (FCF) | | | |
