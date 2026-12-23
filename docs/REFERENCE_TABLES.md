# Reference tables read with a vision model

Tabulated drawings print a letter where a dimension would be (`K±0.5`) and give
its value per part number in a table on the sheet. With
`OCR_VLM_REFERENCE_ENABLED=1` the reference pass finds that table, reads it,
and links the drawing's letter labels to the selected part's cells.

## Switching it on

Backend environment (for example `.env.local`):

```
OCR_VLM_REFERENCE_ENABLED=1
OCR_VLM_API_KEY=...                       # the model endpoint's key
OCR_VLM_BASE_URL=http://localhost:8765/v1 # any OpenAI-compatible endpoint
OCR_VLM_MODEL=qwen3vl-8b-gdt2
OCR_VLM_CONCURRENCY=16
OCR_VLM_REFERENCE_CACHE=...               # optional; default backend/data/reference_vlm_cache.sqlite
```

This switch is separate from `OCR_VLM_READ_ENABLED` (the scan's value
reader). With it off, `/ocr/reference-points` is the PaddleOCR
coordinate-table pass exactly as before and the client shows nothing new.
Without a reachable model the pass still runs: cells are read by PaddleOCR
and the panel says why.

## What runs

`backend/reference_vlm.py`, called from `/ocr/reference-points`:

1. **Detect** ruled tables (no column limit) and closed frames that continue
   a table's own edges.
2. **Classify** each with the model: dimension table, coordinate table,
   parts list, revision table, title block, other. Replies are held to a
   schema.
3. **Extract**: the ruled lines decide rows, columns and merged cells; the
   model reads one cell at a time. Nothing is placed by the model's sense of
   column order.
4. **Validate**: non-numeric or unread values, missing or duplicate part
   numbers, duplicate headers and a value column with no readable heading
   send the table to review.
5. **Letters**: the page's bare-letter detections are judged against the
   geometry around them (`dimension_line`, `section_marker`,
   `several_characters`, `not_a_letter`, `no_dimension_line`).
6. **Label search** (`find_labels`): the selected table's headings say which
   labels to look for, and the page is searched for them directly — the
   scan's boxes are not needed. Upright and turned words must sit on their
   own dimension line (line below upright text, right of text turned to read
   upward); letters in running text, in ruled cells (frame datums) or
   enclosed marks (©, note triangles) are skipped. Labels set along slanted
   leaders (`D_DR`, `D_ISO`) are read twice, with and without the label
   list, and kept only if both name the same subscripted label. Each word is
   read by the model with the sheet's labels listed; this font's square C
   (read `[`) counts as C. Returned as `foundLabels`.

**One dimension per row** (`extract_parameter_table`): forging and turning
sheets list `D1 (outer Dia.) | 218.90 | ± 0.25` down a column for a single
part. Each labelled row becomes a column of the result and the value column
its one part row, so linking is unchanged; the tolerance printed beside the
value is used unless the view prints its own. Rows with no label
("Eccentricity", "Slug weight") are left out, and a blank value stays in
review. When the table is ruled into the same frame as the view, the
candidate is cut down to the table. Numbered labels are searched for with
looser geometry than lone letters: up to 2.5 text heights off their line, or
in a break in it.

Coordinate tables stay with the PaddleOCR pass: whenever it finds one, its
reading is the one returned. A model reading of a coordinate table is used
only where that pass finds none.

The client (`src/lib/referenceLinks.ts`) links detections to cells. A found
label nothing on the page covers becomes a review candidate ("R-" balloon,
rule `label_search`); one that overlaps a detection whose letter was lost
(`±0.3`), misread or missing its tolerance replaces that detection's
reading. Both link as `label_search` and wait in review until the inspector
confirms them. Selecting a link highlights its whole column — every part's
value — with the selected part's cell strongest, and every label on the
page that names the same column. A link
enters exports and check sheets only when it is fully matched: the selected
part's numeric value **and** a tolerance from the drawing or from the
title-block general tolerance the inspector entered. Everything else stays in
the panel's review list.

## Regression checks

- `backend/test_reference_vlm.py` — synthetic tables, the route with the flag
  on and off, the real 430011664806 geometry and its scanned letters.
- With the model server reachable:
  `OCR_VLM_REFERENCE_TEST_URL=http://localhost:8765/v1 OCR_VLM_API_KEY=... pytest backend/test_reference_vlm.py -k crimp`
  compares all 352 values of 430011664806 with
  `backend/benchmarks/reference_tables/430011664806.json`.
- `src/lib/referenceLinks.test.ts`, `referenceAnalysis.test.ts`,
  `referenceExport.test.ts` — linking, review state, exports, project files.

## Known limits

- Borderless tables are not detected automatically; the inspector draws
  them, and a region with no ruled structure is reported, never guessed at.
- Coordinate-table reading by the model has no real-drawing benchmark yet.
- 430011664806: the label search finds all 23 labels on pdfium and PDF.js
  renders, with or without the scan's detections (~3 s cold). On six sheets
  without a reference table, given a pretend A–K table, it still takes a
  letter above a plain leader line (3015-100-2232F's "C ─▶") for a label:
  those come up as review balloons.
- A lone letter written along a slanted leader is not found (only
  subscripted or toleranced labels are trusted there).
