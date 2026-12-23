import type {
  DimensionTable,
  DimensionTableValue,
  ReferenceAnalysis,
  ReferenceTableCandidate,
} from "@/types/referencePoint";

/**
 * One page's model-backed reference analysis, as the project keeps it: what
 * the server read, and every decision the inspector made about it. The two
 * are stored apart on purpose — a rescan replaces the reading, never a
 * correction or a confirmation silently.
 */

export interface ReferenceCellCorrection {
  cellId: string;
  /** The inspector's value. */
  value: string;
  /** What the reader returned, kept for audit. */
  original: string;
  at: number;
}

export interface ReferenceManualLink {
  /** Annotation or scan-candidate id. */
  detectionId: string;
  columnId: string;
  at: number;
}

export interface ReferenceReviewEvent {
  at: number;
  action:
    | "select_table"
    | "confirm_table"
    | "reject_table"
    | "irrelevant_table"
    | "select_part"
    | "correct_cell"
    | "revert_cell"
    | "link"
    | "unlink"
    | "general_tolerance";
  detail: string;
}

export interface ReferenceReviewState {
  /** The dimension or coordinate table the drawing's labels refer to. */
  activeCandidateId: string | null;
  /** Whether the inspector confirmed {@link activeCandidateId}. */
  confirmed: boolean;
  rejectedCandidateIds: string[];
  irrelevantCandidateIds: string[];
  selectedPartRowId: string | null;
  /** Kept with the row id so a rescan can find the same part again. */
  selectedPartNumber: string | null;
  corrections: Record<string, ReferenceCellCorrection>;
  manualLinks: Record<string, ReferenceManualLink>;
  /** A general tolerance the inspector read off the title block, e.g. "±0.2". */
  generalTolerance: string;
  history: ReferenceReviewEvent[];
}

export interface PageReferenceAnalysis {
  page: number;
  analysis: ReferenceAnalysis;
  review: ReferenceReviewState;
  updatedAt: number;
}

const HISTORY_LIMIT = 200;

export function emptyReview(analysis: ReferenceAnalysis): ReferenceReviewState {
  const table = analysis.dimensionTables.find(
    (candidate) => candidate.candidateId === analysis.selectedCandidateId
  );
  const onlyRow = table && table.rows.length === 1 ? table.rows[0] : null;
  return {
    activeCandidateId: analysis.selectedCandidateId,
    confirmed: false,
    rejectedCandidateIds: [],
    irrelevantCandidateIds: [],
    selectedPartRowId: onlyRow?.id ?? null,
    selectedPartNumber: onlyRow?.partNumber ?? null,
    corrections: {},
    manualLinks: {},
    generalTolerance: "",
    history: [],
  };
}

function withEvent(
  review: ReferenceReviewState,
  action: ReferenceReviewEvent["action"],
  detail: string,
  at: number
): ReferenceReviewState {
  return {
    ...review,
    history: [...review.history, { at, action, detail }].slice(-HISTORY_LIMIT),
  };
}

export function activeDimensionTable(
  record: PageReferenceAnalysis | null | undefined
): DimensionTable | null {
  if (!record?.review.activeCandidateId) return null;
  return (
    record.analysis.dimensionTables.find(
      (table) => table.candidateId === record.review.activeCandidateId
    ) ?? null
  );
}

export interface EffectiveValue {
  value: string | null;
  status: DimensionTableValue["status"];
  corrected: boolean;
  original: string;
}

const NUMBER = /^[+-]?\d+(?:\.\d+)?$/;

/** A table value with the inspector's correction applied. */
export function effectiveValue(
  entry: DimensionTableValue,
  review: ReferenceReviewState
): EffectiveValue {
  const correction = entry.cellId ? review.corrections[entry.cellId] : undefined;
  if (correction) {
    const compact = correction.value.trim().replace(",", ".");
    return {
      value: NUMBER.test(compact) ? compact : null,
      status: NUMBER.test(compact) ? "ok" : compact ? "non_numeric" : "blank",
      corrected: true,
      original: correction.original,
    };
  }
  return {
    value: entry.value,
    status: entry.status,
    corrected: false,
    original: entry.text,
  };
}

/**
 * Whether the active table still needs the inspector: a validation error on
 * a value the corrections have not fixed, or a structural error.
 */
export function unresolvedIssues(
  table: DimensionTable,
  review: ReferenceReviewState
) {
  return table.validation.issues.filter((issue) => {
    if (issue.severity !== "error") return false;
    if (!issue.cellId || !issue.rowId || !issue.columnId) return true;
    const entry = table.values.find(
      (value) => value.rowId === issue.rowId && value.columnId === issue.columnId
    );
    return !entry || effectiveValue(entry, review).status !== "ok";
  });
}

function sameBox(
  left: ReferenceTableCandidate,
  right: ReferenceTableCandidate
): boolean {
  const tolerance = 4;
  return (
    Math.abs(left.bbox.x - right.bbox.x) <= tolerance &&
    Math.abs(left.bbox.y - right.bbox.y) <= tolerance &&
    Math.abs(left.bbox.width - right.bbox.width) <= tolerance &&
    Math.abs(left.bbox.height - right.bbox.height) <= tolerance
  );
}

/**
 * Carry the inspector's decisions onto a fresh reading of the same page.
 *
 * Decisions follow the table, not its id: candidate ids are reassigned on
 * every read, so a rejected or active table is matched by position. A part
 * is matched by its number. A correction survives only where the reader
 * still returns the very text it corrected — a changed reading means the
 * cell is a different reading now and deserves a fresh look.
 */
function carryReview(
  previous: PageReferenceAnalysis,
  next: ReferenceAnalysis
): ReferenceReviewState {
  const base = emptyReview(next);
  const idFor = (oldId: string | null): string | null => {
    if (!oldId) return null;
    const old = previous.analysis.candidates.find((c) => c.id === oldId);
    if (!old) return null;
    return next.candidates.find((c) => sameBox(c, old))?.id ?? null;
  };
  const review = previous.review;
  const activeCandidateId = idFor(review.activeCandidateId) ?? base.activeCandidateId;
  const table = next.dimensionTables.find(
    (candidate) => candidate.candidateId === activeCandidateId
  );
  const part = table?.rows.find(
    (row) => row.partNumber === review.selectedPartNumber
  );
  // Cell ids are per table; only the same table's cells can carry over.
  const sameTable = activeCandidateId === idFor(review.activeCandidateId);
  const texts = new Map(table?.cells.map((cell) => [cell.id, cell.text]) ?? []);
  const corrections = Object.fromEntries(
    Object.entries(review.corrections).filter(
      ([cellId, correction]) =>
        sameTable && texts.get(cellId) === correction.original
    )
  );
  const columnIds = new Set(table?.columns.map((column) => column.id) ?? []);
  const manualLinks = Object.fromEntries(
    Object.entries(review.manualLinks).filter(
      ([, link]) => sameTable && columnIds.has(link.columnId)
    )
  );
  return {
    ...base,
    activeCandidateId,
    confirmed: review.confirmed && sameTable,
    rejectedCandidateIds: review.rejectedCandidateIds
      .map(idFor)
      .filter((id): id is string => id !== null),
    irrelevantCandidateIds: review.irrelevantCandidateIds
      .map(idFor)
      .filter((id): id is string => id !== null),
    selectedPartRowId: part?.id ?? base.selectedPartRowId,
    selectedPartNumber: part?.partNumber ?? base.selectedPartNumber,
    corrections,
    manualLinks,
    generalTolerance: review.generalTolerance,
    history: review.history,
  };
}

/**
 * The inspector's corrections and manual links, moved onto another reading
 * of the table: a link by its column's label, a correction where the new
 * table has the same cell with the very text the inspector corrected.
 * Anything with no counterpart is dropped — it was about a different table.
 */
function carryDecisions(
  review: ReferenceReviewState,
  from: DimensionTable | null | undefined,
  to: DimensionTable | null | undefined
): Pick<ReferenceReviewState, "corrections" | "manualLinks"> {
  if (!from || !to) return { corrections: {}, manualLinks: {} };
  const labelOf = new Map(from.columns.map((column) => [column.id, column.label]));
  const idOf = new Map(to.columns.map((column) => [column.label, column.id]));
  const manualLinks = Object.fromEntries(
    Object.entries(review.manualLinks).flatMap(([detectionId, link]) => {
      const columnId = idOf.get(labelOf.get(link.columnId) ?? "");
      return columnId ? [[detectionId, { ...link, columnId }]] : [];
    })
  );
  const texts = new Map(to.cells.map((cell) => [cell.id, cell.text]));
  const corrections = Object.fromEntries(
    Object.entries(review.corrections).filter(
      ([cellId, correction]) => texts.get(cellId) === correction.original
    )
  );
  return { corrections, manualLinks };
}

export type ReferenceReadKind = "automatic" | "region" | "candidate";

/**
 * The page's record after a read.
 *
 * An automatic read (after a scan) is the whole page again and replaces the
 * reading. A drawn region or a picked candidate is one table: it is added to
 * the page's candidates, replaces the earlier reading of that table, and
 * becomes the active table when it read as one.
 */
export function mergeReferenceAnalysis(
  previous: PageReferenceAnalysis | undefined,
  page: number,
  next: ReferenceAnalysis,
  kind: ReferenceReadKind,
  now: number = Date.now()
): PageReferenceAnalysis {
  if (kind === "automatic" || !previous) {
    const review = previous ? carryReview(previous, next) : emptyReview(next);
    return { page, analysis: next, review, updatedAt: now };
  }

  const readIds = new Set(next.candidates.map((candidate) => candidate.id));
  const keptCandidates = previous.analysis.candidates.filter((candidate) =>
    kind === "region" ? candidate.source !== "manual" : !readIds.has(candidate.id)
  );
  const candidates =
    kind === "region"
      ? [...keptCandidates, ...next.candidates]
      : previous.analysis.candidates.map(
          (candidate) =>
            next.candidates.find((fresh) => fresh.id === candidate.id) ?? candidate
        );
  const replaced = new Set(next.dimensionTables.map((table) => table.candidateId));
  const dropManual = kind === "region";
  const dimensionTables = [
    ...previous.analysis.dimensionTables.filter(
      (table) =>
        !replaced.has(table.candidateId) &&
        !(dropManual && table.candidateId.startsWith("M"))
    ),
    ...next.dimensionTables,
  ];
  const readTable = next.dimensionTables[0] ?? null;
  const coordinateHere = next.coordinateCandidateId;
  const activeCandidateId =
    readTable?.candidateId ?? coordinateHere ?? previous.review.activeCandidateId;
  const analysis: ReferenceAnalysis = {
    ...previous.analysis,
    status: next.status,
    message: next.message,
    engine: next.engine,
    fallbackReason: next.fallbackReason,
    candidates,
    selectedCandidateId: readTable?.candidateId ?? coordinateHere ?? null,
    coordinateCandidateId: coordinateHere ?? previous.analysis.coordinateCandidateId,
    coordinateSource: next.coordinateSource || previous.analysis.coordinateSource,
    dimensionTables,
    usage: next.usage,
  };
  const switched = activeCandidateId !== previous.review.activeCandidateId;
  const onlyRow = readTable && readTable.rows.length === 1 ? readTable.rows[0] : null;
  const part = readTable?.rows.find(
    (row) => row.partNumber === previous.review.selectedPartNumber
  );
  let review: ReferenceReviewState = {
    ...previous.review,
    activeCandidateId,
    // An inspector who drew or picked the table has chosen it.
    confirmed: readTable !== null || coordinateHere !== null,
    selectedPartRowId: switched
      ? (part?.id ?? onlyRow?.id ?? null)
      : previous.review.selectedPartRowId,
    selectedPartNumber: switched
      ? (part?.partNumber ?? onlyRow?.partNumber ?? null)
      : previous.review.selectedPartNumber,
    ...(switched
      ? carryDecisions(
          previous.review,
          activeDimensionTable(previous),
          readTable
        )
      : {
          corrections: previous.review.corrections,
          manualLinks: previous.review.manualLinks,
        }),
  };
  review = withEvent(
    review,
    "select_table",
    kind === "region"
      ? `Drew the reference table (${next.status})`
      : `Picked candidate ${next.candidates[0]?.id ?? ""} (${next.status})`,
    now
  );
  return { page, analysis, review, updatedAt: now };
}

/* ------------------------------------------------------------------------
 * Inspector actions. Each returns a new record and logs what changed.
 */

export function setActiveTable(
  record: PageReferenceAnalysis,
  candidateId: string,
  now: number = Date.now()
): PageReferenceAnalysis {
  const table = record.analysis.dimensionTables.find(
    (candidate) => candidate.candidateId === candidateId
  );
  const part = table?.rows.find(
    (row) => row.partNumber === record.review.selectedPartNumber
  );
  const onlyRow = table && table.rows.length === 1 ? table.rows[0] : null;
  const switched = candidateId !== record.review.activeCandidateId;
  return {
    ...record,
    review: withEvent(
      {
        ...record.review,
        activeCandidateId: candidateId,
        confirmed: true,
        rejectedCandidateIds: record.review.rejectedCandidateIds.filter(
          (id) => id !== candidateId
        ),
        irrelevantCandidateIds: record.review.irrelevantCandidateIds.filter(
          (id) => id !== candidateId
        ),
        selectedPartRowId: switched
          ? (part?.id ?? onlyRow?.id ?? null)
          : record.review.selectedPartRowId,
        selectedPartNumber: switched
          ? (part?.partNumber ?? onlyRow?.partNumber ?? null)
          : record.review.selectedPartNumber,
        ...(switched
          ? carryDecisions(record.review, activeDimensionTable(record), table)
          : {
              corrections: record.review.corrections,
              manualLinks: record.review.manualLinks,
            }),
      },
      "confirm_table",
      `Confirmed ${candidateId} as the reference table`,
      now
    ),
    updatedAt: now,
  };
}

export function dismissCandidate(
  record: PageReferenceAnalysis,
  candidateId: string,
  reason: "reject" | "irrelevant",
  now: number = Date.now()
): PageReferenceAnalysis {
  const active = record.review.activeCandidateId === candidateId;
  const review: ReferenceReviewState = {
    ...record.review,
    activeCandidateId: active ? null : record.review.activeCandidateId,
    confirmed: active ? false : record.review.confirmed,
    selectedPartRowId: active ? null : record.review.selectedPartRowId,
    selectedPartNumber: active ? null : record.review.selectedPartNumber,
    corrections: active ? {} : record.review.corrections,
    manualLinks: active ? {} : record.review.manualLinks,
    rejectedCandidateIds:
      reason === "reject"
        ? [...new Set([...record.review.rejectedCandidateIds, candidateId])]
        : record.review.rejectedCandidateIds,
    irrelevantCandidateIds:
      reason === "irrelevant"
        ? [...new Set([...record.review.irrelevantCandidateIds, candidateId])]
        : record.review.irrelevantCandidateIds,
  };
  return {
    ...record,
    review: withEvent(
      review,
      reason === "reject" ? "reject_table" : "irrelevant_table",
      `${reason === "reject" ? "Rejected" : "Marked irrelevant"} ${candidateId}`,
      now
    ),
    updatedAt: now,
  };
}

export function selectPart(
  record: PageReferenceAnalysis,
  rowId: string | null,
  now: number = Date.now()
): PageReferenceAnalysis {
  const table = activeDimensionTable(record);
  const row = table?.rows.find((candidate) => candidate.id === rowId) ?? null;
  return {
    ...record,
    review: withEvent(
      {
        ...record.review,
        selectedPartRowId: row?.id ?? null,
        selectedPartNumber: row?.partNumber ?? null,
      },
      "select_part",
      row ? `Selected part ${row.partNumber}` : "Cleared the part selection",
      now
    ),
    updatedAt: now,
  };
}

export function correctCell(
  record: PageReferenceAnalysis,
  cellId: string,
  value: string,
  now: number = Date.now()
): PageReferenceAnalysis {
  const table = activeDimensionTable(record);
  const original = table?.cells.find((cell) => cell.id === cellId)?.text ?? "";
  const corrections = { ...record.review.corrections };
  const trimmed = value.trim();
  const reverting = trimmed === original.trim();
  if (reverting) {
    delete corrections[cellId];
  } else {
    corrections[cellId] = { cellId, value: trimmed, original, at: now };
  }
  return {
    ...record,
    review: withEvent(
      { ...record.review, corrections },
      reverting ? "revert_cell" : "correct_cell",
      reverting
        ? `Restored ${cellId} to the reader's "${original}"`
        : `Corrected ${cellId} from "${original}" to "${trimmed}"`,
      now
    ),
    updatedAt: now,
  };
}

export function setManualLink(
  record: PageReferenceAnalysis,
  detectionId: string,
  columnId: string | null,
  now: number = Date.now()
): PageReferenceAnalysis {
  const manualLinks = { ...record.review.manualLinks };
  if (columnId) {
    manualLinks[detectionId] = { detectionId, columnId, at: now };
  } else {
    delete manualLinks[detectionId];
  }
  return {
    ...record,
    review: withEvent(
      { ...record.review, manualLinks },
      columnId ? "link" : "unlink",
      columnId
        ? `Linked ${detectionId} to column ${columnId}`
        : `Removed the manual link of ${detectionId}`,
      now
    ),
    updatedAt: now,
  };
}

export function setGeneralTolerance(
  record: PageReferenceAnalysis,
  tolerance: string,
  now: number = Date.now()
): PageReferenceAnalysis {
  return {
    ...record,
    review: withEvent(
      { ...record.review, generalTolerance: tolerance.trim() },
      "general_tolerance",
      `General tolerance set to "${tolerance.trim()}"`,
      now
    ),
    updatedAt: now,
  };
}

/** One record per page, latest wins; anything malformed is dropped. */
export function normalizePageReferenceAnalyses(
  records: readonly PageReferenceAnalysis[] | undefined
): PageReferenceAnalysis[] {
  const byPage = new Map<number, PageReferenceAnalysis>();
  for (const record of records ?? []) {
    if (
      !record ||
      !Number.isInteger(record.page) ||
      record.page < 1 ||
      !record.analysis ||
      !Array.isArray(record.analysis.candidates) ||
      !Array.isArray(record.analysis.dimensionTables) ||
      !record.review
    ) {
      continue;
    }
    byPage.set(record.page, record);
  }
  return [...byPage.values()].sort((left, right) => left.page - right.page);
}

export function replacePageAnalysis(
  records: readonly PageReferenceAnalysis[],
  record: PageReferenceAnalysis
): PageReferenceAnalysis[] {
  return normalizePageReferenceAnalyses([
    ...records.filter((candidate) => candidate.page !== record.page),
    record,
  ]);
}

/**
 * The drawn region after the inspector dragged or resized its rectangle.
 *
 * Konva reports a resize as a scale on the node, in the stage's base
 * (unzoomed) coordinates — the coordinates annotations are stored in — so the
 * region is the node's position and its size times that scale, whatever the
 * viewer's zoom or scroll. The route multiplies by the render's display scale
 * to reach the submitted page's pixels.
 */
export function transformedRegion(
  node: {
    x: number;
    y: number;
    width: number;
    height: number;
    scaleX: number;
    scaleY: number;
  },
  minimum = 8
): { x: number; y: number; width: number; height: number } {
  const width = Math.abs(node.width * node.scaleX);
  const height = Math.abs(node.height * node.scaleY);
  // A flip (negative scale) moves the origin to the other corner.
  const x = node.scaleX < 0 ? node.x - width : node.x;
  const y = node.scaleY < 0 ? node.y - height : node.y;
  return {
    x,
    y,
    width: Math.max(minimum, width),
    height: Math.max(minimum, height),
  };
}

/**
 * Point the inspector's manual links at renamed detections. Importing a
 * project file gives every scan candidate a fresh id; a link keyed by the old
 * one would silently stop applying.
 */
export function remapDetectionIds(
  records: readonly PageReferenceAnalysis[],
  renamed: ReadonlyMap<string, string>
): PageReferenceAnalysis[] {
  return records.map((record) => ({
    ...record,
    review: {
      ...record.review,
      manualLinks: Object.fromEntries(
        Object.entries(record.review.manualLinks).map(([detectionId, link]) => {
          const next = renamed.get(detectionId) ?? detectionId;
          return [next, { ...link, detectionId: next }];
        })
      ),
    },
  }));
}
