import type { BBox } from "@/types/annotation";

/**
 * A sheet's coordinate reference table and the places its point names are
 * printed in the views.
 *
 * A reference table names points — `a`, `b`, `c` … — and gives each one its
 * X/Y/Z coordinates. The views then print the bare name beside the feature it
 * belongs to, with nothing to say what the letter means. Pairing the two is
 * what this record is for.
 *
 * These are not ballooned values. They carry no tolerance, no inspection
 * method, and no balloon number, so they live beside {@link Annotation}
 * rather than becoming one.
 */

export interface ReferenceCoordinate {
  /** "X", "Y" or "Z". */
  axis: string;
  value: string;
}

/** One place in the drawing where a point name is printed. */
export interface ReferenceMarker {
  /** The printed glyph, in the drawing's own annotation coordinates. */
  bbox: BBox;
  /** Template-match score, 0–1. */
  score: number;
  /** How far that score beat the next-best reading. */
  margin: number;
}

export interface ReferencePoint {
  /** The name as the table prints it, e.g. "a". */
  symbol: string;
  coordinates: ReferenceCoordinate[];
  /** The point-name cell in the table. */
  nameBox: BBox;
  /** The whole table row, for highlighting it on the sheet. */
  rowBox: BBox;
  /** Empty when the name was never located in the views. */
  markers: ReferenceMarker[];
}

export interface ReferenceTable {
  bbox: BBox;
  headerBox: BBox;
  /** The axes the table actually has, in X/Y/Z order. */
  axes: string[];
  /** Whatever headed the name column — "POINT", "SYM", or "" for none. */
  nameHeader: string;
  points: ReferencePoint[];
}

export interface ReferencePointsResult {
  found: boolean;
  /** Ruled tables seen on the sheet, whether or not one was a point table. */
  tableCount: number;
  table: ReferenceTable | null;
  /** Named in the table but not found in any view. */
  unmatchedSymbols: string[];
  /** Only when the server runs the model-backed pass (see below). */
  analysis?: ReferenceAnalysis;
}

/** A located table bound to the page it was read from. */
export interface PageReferenceTable extends ReferenceTable {
  page: number;
}

/*
 * ---------------------------------------------------------------------------
 * Model-backed reference tables (server flag OCR_VLM_REFERENCE_ENABLED).
 *
 * Present on a ReferencePointsResult only when the server runs that pass. The
 * coordinate-table fields above keep their meaning either way; `analysis`
 * adds every candidate table the page holds, what each was classified as,
 * and any dimension table read from it — a table whose columns are headed
 * by the letters the views print as dimension labels (`K±0.5`), with one row
 * per part number.
 * ---------------------------------------------------------------------------
 */

export type ReferenceTableKind =
  | "coordinate_table"
  | "dimension_table"
  | "parts_list"
  | "revision_table"
  | "title_block"
  | "other";

/** What the inspector may call a region they drew. */
export type InspectorTableKind =
  | "dimension_table"
  | "coordinate_table"
  | "parts_list"
  | "other";

export interface ReferenceTableCandidate {
  /** "T1", "T2" … largest first; "M1" for a region the inspector drew. */
  id: string;
  bbox: BBox;
  source: "ruled_grid" | "outer_frame" | "manual";
  geometricConfidence: number;
  kind: ReferenceTableKind;
  confidence: number;
  classifiedBy: "vlm" | "geometry" | "inspector" | "none";
  headers: string[];
  observations: string;
  classificationError: string;
  extraction: "valid" | "needs_review" | "not_read" | "no_structure";
}

export interface ReferenceValidationIssue {
  code: string;
  severity: "error" | "warning";
  message: string;
  cellId: string | null;
  columnId: string | null;
  rowId: string | null;
}

/** One ruled cell; a merged value spans `row`…`rowEnd - 1`. */
export interface DimensionTableCell {
  id: string;
  bbox: BBox;
  row: number;
  rowEnd: number;
  column: number;
  columnEnd: number;
  /** The reader's text, as read. */
  text: string;
}

export interface DimensionTableColumn {
  id: string;
  /** "A", "K", "D_DR" … */
  label: string;
  headerCellId: string;
}

export interface DimensionTableRow {
  id: string;
  partNumber: string;
  rawText: string;
  cellId: string;
}

export type DimensionValueStatus =
  | "ok"
  | "blank"
  | "missing"
  | "unread"
  | "non_numeric";

export interface DimensionTableValue {
  rowId: string;
  columnId: string;
  cellId: string | null;
  text: string;
  value: string | null;
  status: DimensionValueStatus;
  /** The tolerance the table prints beside the value ("±0.25"), when it
   * lists one dimension per row with a tolerance column. */
  tolerance?: string | null;
}

export interface DimensionTable {
  candidateId: string;
  bbox: BBox;
  keyHeader: string;
  columns: DimensionTableColumn[];
  rows: DimensionTableRow[];
  values: DimensionTableValue[];
  cells: DimensionTableCell[];
  validation: {
    status: "valid" | "needs_review";
    issues: ReferenceValidationIssue[];
  };
}

export type ReferenceAnalysisStatus =
  | "found"
  | "ambiguous"
  | "needs_selection"
  | "no_structure"
  | "classified_only";

/** The server's judgement of one bare-letter detection (see letter_evidence). */
export interface LetterEvidence {
  /** The detection id the client sent. */
  id: string;
  letter: string;
  verdict:
    | "dimension_line"
    | "several_characters"
    | "section_marker"
    | "not_a_letter"
    | "no_dimension_line";
  evidence: string;
  glyphBox: BBox | null;
}

/** A label printed in a view, found and read by the server from the table's
 * headings (find_labels), whether or not the scan boxed it. */
export interface FoundLabel {
  id: string;
  /** Normalised: "C±0.3", "D_DR". */
  text: string;
  /** What the model replied, before normalising ("[ ±0.3"). */
  reading: string;
  /** The column heading it names, as the table prints it. */
  label: string;
  tolerance: string | null;
  box: BBox;
  /** Degrees that set the text level: 0, -90 for turned text, or a leader's slant. */
  angle: number;
  evidence: string;
}

export interface ReferenceAnalysis {
  enabled: true;
  status: ReferenceAnalysisStatus;
  message: string;
  /** "vlm:<model>" or "paddleocr". */
  engine: string;
  fallbackReason: string;
  candidates: ReferenceTableCandidate[];
  selectedCandidateId: string | null;
  coordinateCandidateId: string | null;
  coordinateSource: string;
  dimensionTables: DimensionTable[];
  /** Absent on analyses stored before bare letters were judged. */
  letterEvidence?: LetterEvidence[];
  /** Absent on analyses stored before the label search. */
  foundLabels?: FoundLabel[];
  usage: {
    modelCalls: number;
    cachedReads: number;
    failedCalls: number;
    seconds: Record<string, number>;
  };
}

/** How the inspector asks for a reference table to be read. */
export interface ReferenceReadRequest {
  /** A region drawn on the sheet, in annotation coordinates. */
  region?: BBox;
  tableKind?: InspectorTableKind;
  /** A detected candidate the inspector picked. */
  candidateId?: string;
  /** The page's letter-label detections, for the server to judge. */
  detections?: { id: string; text: string; bbox: BBox }[];
}
