import { emptyReview, type PageReferenceAnalysis } from "@/lib/referenceAnalysis";
import type {
  DimensionTable,
  ReferenceAnalysis,
  ReferenceTableCandidate,
} from "@/types/referencePoint";

/**
 * A two-group crimp-style dimension table: parts 1-100-1 and 1-100-2 share
 * one merged value cell per column, 1-200-1 has its own.
 */
export function dimensionTable(
  overrides: Partial<DimensionTable> = {}
): DimensionTable {
  const box = (x: number, y: number) => ({ x, y, width: 20, height: 10 });
  return {
    candidateId: "T1",
    bbox: { x: 0, y: 0, width: 200, height: 100 },
    keyHeader: "ORDER-NO.",
    columns: [
      { id: "col1", label: "A", headerCellId: "h1" },
      { id: "col2", label: "D_DR", headerCellId: "h2" },
      { id: "col3", label: "K", headerCellId: "h3" },
    ],
    rows: [
      { id: "row0", partNumber: "1-100-1", rawText: "1-100-1", cellId: "p0" },
      { id: "row1", partNumber: "1-100-2", rawText: "1-100-2", cellId: "p1" },
      { id: "row2", partNumber: "1-200-1", rawText: "8 1-200-1", cellId: "p2" },
    ],
    values: [
      { rowId: "row0", columnId: "col1", cellId: "a01", text: "4.0", value: "4.0", status: "ok" },
      { rowId: "row1", columnId: "col1", cellId: "a01", text: "4.0", value: "4.0", status: "ok" },
      { rowId: "row2", columnId: "col1", cellId: "a2", text: "4.5", value: "4.5", status: "ok" },
      { rowId: "row0", columnId: "col2", cellId: "d01", text: "2.0", value: "2.0", status: "ok" },
      { rowId: "row1", columnId: "col2", cellId: "d01", text: "2.0", value: "2.0", status: "ok" },
      { rowId: "row2", columnId: "col2", cellId: "d2", text: "-", value: null, status: "blank" },
      { rowId: "row0", columnId: "col3", cellId: "k01", text: "21.0", value: "21.0", status: "ok" },
      { rowId: "row1", columnId: "col3", cellId: "k01", text: "21.0", value: "21.0", status: "ok" },
      { rowId: "row2", columnId: "col3", cellId: "k2", text: "2.6", value: null, status: "non_numeric" },
    ],
    cells: [
      { id: "a01", bbox: box(30, 0), row: 0, rowEnd: 2, column: 1, columnEnd: 2, text: "4.0" },
      { id: "a2", bbox: box(30, 20), row: 2, rowEnd: 3, column: 1, columnEnd: 2, text: "4.5" },
      { id: "d01", bbox: box(60, 0), row: 0, rowEnd: 2, column: 2, columnEnd: 3, text: "2.0" },
      { id: "d2", bbox: box(60, 20), row: 2, rowEnd: 3, column: 2, columnEnd: 3, text: "-" },
      { id: "k01", bbox: box(90, 0), row: 0, rowEnd: 2, column: 3, columnEnd: 4, text: "21.0" },
      { id: "k2", bbox: box(90, 20), row: 2, rowEnd: 3, column: 3, columnEnd: 4, text: "2.6" },
    ],
    validation: {
      status: "needs_review",
      issues: [
        {
          code: "non_numeric_value",
          severity: "error",
          message: "K for 1-200-1 reads '2.6'",
          cellId: "k2",
          columnId: "col3",
          rowId: "row2",
        },
      ],
    },
    ...overrides,
  };
}

export function candidate(
  overrides: Partial<ReferenceTableCandidate> = {}
): ReferenceTableCandidate {
  return {
    id: "T1",
    bbox: { x: 0, y: 0, width: 200, height: 100 },
    source: "ruled_grid",
    geometricConfidence: 1,
    kind: "dimension_table",
    confidence: 0.95,
    classifiedBy: "vlm",
    headers: [],
    observations: "",
    classificationError: "",
    extraction: "needs_review",
    ...overrides,
  };
}

export function analysis(
  overrides: Partial<ReferenceAnalysis> = {}
): ReferenceAnalysis {
  return {
    enabled: true,
    status: "found",
    message: "",
    engine: "vlm:qwen3vl-8b-gdt2",
    fallbackReason: "",
    candidates: [
      candidate(),
      candidate({
        id: "T2",
        kind: "title_block",
        bbox: { x: 500, y: 500, width: 100, height: 40 },
        extraction: "not_read",
      }),
    ],
    selectedCandidateId: "T1",
    coordinateCandidateId: null,
    coordinateSource: "",
    dimensionTables: [dimensionTable()],
    usage: { modelCalls: 10, cachedReads: 0, failedCalls: 0, seconds: {} },
    ...overrides,
  };
}

export function pageRecord(
  overrides: Partial<PageReferenceAnalysis> = {}
): PageReferenceAnalysis {
  const read = overrides.analysis ?? analysis();
  return {
    page: 1,
    analysis: read,
    review: emptyReview(read),
    updatedAt: 1,
    ...overrides,
  };
}
