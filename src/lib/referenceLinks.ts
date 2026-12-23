import {
  effectiveValue,
  type ReferenceReviewState,
} from "@/lib/referenceAnalysis";
import type { Annotation, BBox } from "@/types/annotation";
import type { ScanCandidate } from "@/types/scanCandidate";
import type {
  DimensionTable,
  FoundLabel,
  LetterEvidence,
} from "@/types/referencePoint";

/**
 * Drawing detection → dimension label → table column → selected part row →
 * the one cell that holds the value.
 *
 * A view on a tabulated drawing prints `K±0.5` where an ordinary drawing
 * prints `21.0±0.5`: the letter names a column of the reference table and
 * the inspector's part number names the row. Everything here is
 * deterministic and recomputed whenever the part, a correction or a
 * detection changes; nothing is stored but the inspector's manual links.
 */

export interface ReferenceDetection {
  id: string;
  kind: "annotation" | "candidate";
  text: string;
  bbox: BBox;
  page: number;
  /** A review candidate the label search added: the scan never boxed it. */
  fromLabelSearch?: boolean;
}

export interface ParsedDimensionLabel {
  /** As printed, normalised: "K", "D_DR". */
  label: string;
  /** For matching against a column: "DDR" matches "D_DR". */
  key: string;
  /** "±0.5", "+0.1/-0.2", or null when the view prints none. */
  tolerance: string | null;
  /** Only a letter: it may be a section or view letter, not a dimension. */
  bare: boolean;
}

// Lower-case labels too: some sheets letter their dimensions a, b, c.
// A numbered label (D1, L2) is written without the underscore.
const LETTER_LABEL =
  /^([A-Za-z])(?:_([A-Za-z0-9]{1,4})|(\d{1,2}))?\s*(?:±\s*(\d*[.,]?\d+)|\+\s*(\d*[.,]?\d+)\s*\/?\s*-\s*(\d*[.,]?\d+))?$/;

export function labelKey(label: string): string {
  return label.replace(/[_\s]/g, "").toUpperCase();
}

/** The dimension label a detection's text names, or null if it names none. */
export function parseDimensionLabel(text: string): ParsedDimensionLabel | null {
  const compact = text
    .trim()
    .replace(/\+\s*\/\s*-|\+\s*-(?=\s*\d)/g, "±")
    .replace(/\s+/g, " ");
  const match = LETTER_LABEL.exec(compact);
  if (!match) return null;
  const [, letter, subscript, number, plusMinus, upper, lower] = match;
  const label = subscript ? `${letter}_${subscript}` : `${letter}${number ?? ""}`;
  let tolerance: string | null = null;
  if (plusMinus) tolerance = `±${plusMinus.replace(",", ".")}`;
  else if (upper && lower)
    tolerance = `+${upper.replace(",", ".")}/-${lower.replace(",", ".")}`;
  return { label, key: labelKey(label), tolerance, bare: tolerance === null };
}

const SECTION_TITLE = /^([A-Z])\s*[-–]\s*\1$/;
const TOLERANCE_ONLY = /^(?:±|\+\s*\/?\s*-)\s*\d*[.,]?\d+$/;
const MERGED_LABELS = /^[A-Z]{2,3}$/;

/**
 * The page's detections the server should judge for letter labels: bare
 * letters, toleranced labels (they give the sheet's lettering height) and
 * section-view titles (they name the section-cut letters).
 */
export function letterDetectionsToJudge(
  detections: readonly ReferenceDetection[]
): { id: string; text: string; bbox: BBox }[] {
  return detections
    .filter((detection) => {
      const text = detection.text.trim();
      return parseDimensionLabel(text) !== null || SECTION_TITLE.test(text);
    })
    .map((detection) => ({
      id: detection.id,
      text: detection.text.trim(),
      bbox: detection.bbox,
    }));
}

// Read-alike characters in a subscript: "Diso" is D_ISO, "DOR" is D_DR read
// with its D as an O. Matches through these are suggestions, never verified.
const SUBSCRIPT_READ = /^([A-Z])\s*([A-Za-z0-9|]{2,4})\s*(?:±\s*(\d*[.,]?\d+))?$/;
const READ_ALIKE: Record<string, string> = { "|": "I", "1": "I", "0": "O", "5": "S" };

function readAlikeKey(text: string): string {
  return [...text.toUpperCase()].map((ch) => READ_ALIKE[ch] ?? ch).join("");
}

/** Same letter, same length, at most one other character misread: "DOR"
 * for D_DR, "Dise" for D_ISO. Only ever a suggestion. */
function oneConfusionApart(left: string, right: string): boolean {
  if (left.length !== right.length || left.length < 3 || left[0] !== right[0]) {
    return false;
  }
  let differences = 0;
  for (let index = 1; index < left.length; index += 1) {
    if (left[index] !== right[index]) differences += 1;
  }
  return differences <= 1;
}

/** A subscripted label the reader ran together ("Diso", "DOR"), matched to a
 * column only by read-alike characters. */
function subscriptSuggestion(
  text: string,
  columns: DimensionTable["columns"]
): { column: DimensionTable["columns"][number]; tolerance: string | null } | null {
  const match = SUBSCRIPT_READ.exec(text.trim());
  if (!match) return null;
  const key = readAlikeKey(match[1] + match[2]);
  const found = columns.filter((column) => {
    const columnKey = readAlikeKey(labelKey(column.label));
    return columnKey.length > 1 && (key === columnKey || oneConfusionApart(key, columnKey));
  });
  if (found.length !== 1) return null;
  return {
    column: found[0],
    tolerance: match[3] ? `±${match[3].replace(",", ".")}` : null,
  };
}

export type ReferenceLinkStatus = "matched" | "review" | "unmatched";

export interface ReferenceLink {
  id: string;
  detectionId: string;
  detectionKind: ReferenceDetection["kind"];
  detectionText: string;
  detectionBox: BBox;
  page: number;
  label: string;
  columnId: string | null;
  columnLabel: string | null;
  cellId: string | null;
  cellBox: BBox | null;
  rowId: string | null;
  partNumber: string | null;
  value: string | null;
  corrected: boolean;
  tolerance: string | null;
  toleranceSource: "drawing" | "table" | "title_block" | "none";
  method: "exact_label" | "bare_letter" | "subscript_reading" | "label_search" | "manual";
  status: ReferenceLinkStatus;
  reason: string;
  /** Why a bare letter was taken for a label: the geometry the server saw. */
  evidence: string;
}

/** A letter detection judged not to be a dimension label, kept visible. */
export interface SetAsideLetter {
  detectionId: string;
  text: string;
  verdict: LetterEvidence["verdict"];
  evidence: string;
}

export type UnresolvedKind =
  | "missing_column"
  | "missing_value"
  | "ambiguous"
  | "conflict"
  | "no_part"
  | "label_lost"
  | "merged_labels";

export interface UnresolvedReference {
  kind: UnresolvedKind;
  message: string;
  detectionIds: string[];
  columnId: string | null;
}

export interface ReferenceLinkResult {
  links: ReferenceLink[];
  unresolved: UnresolvedReference[];
  /** Section letters and fragments that read as a letter: not linked. */
  setAside: SetAsideLetter[];
}

/** The page's detections in the form the linker reads. */
export function referenceDetections(
  annotations: readonly Annotation[],
  candidates: readonly ScanCandidate[],
  page: number
): ReferenceDetection[] {
  return [
    ...annotations
      .filter((annotation) => annotation.page === page && annotation.kind !== "label")
      .map((annotation) => ({
        id: annotation.id,
        kind: "annotation" as const,
        text: annotation.value,
        bbox: annotation.bbox,
        page,
      })),
    ...candidates
      .filter((candidate) => candidate.page === page && candidate.state !== "ignored")
      .map((candidate) => ({
        id: candidate.id,
        kind: "candidate" as const,
        text: candidate.text,
        bbox: candidate.valueBox,
        page,
        ...(candidate.rule === LABEL_SEARCH_RULE ? { fromLabelSearch: true } : {}),
      })),
  ];
}

export const LABEL_SEARCH_RULE = "label_search";

/** Share of the smaller box the two boxes have in common. */
function overlapShare(a: BBox, b: BBox): number {
  const width = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x);
  const height = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
  if (width <= 0 || height <= 0) return 0;
  return (width * height) / Math.max(1, Math.min(a.width * a.height, b.width * b.height));
}

/** The found label printed where a detection is, if any. */
function foundLabelAt(box: BBox, foundLabels: readonly FoundLabel[]): FoundLabel | null {
  return foundLabels.find((found) => overlapShare(found.box, box) >= 0.5) ?? null;
}

/**
 * The page's found labels the scan has nothing for, as review candidates
 * ("R-" balloons) the linker then reads like any other detection. A label
 * already boxed — however the scan read it, and even if the inspector
 * ignored it — is left alone.
 */
export function foundLabelCandidates({
  foundLabels,
  occupied,
  page,
  idPrefix,
  firstOrder,
  now,
}: {
  foundLabels: readonly FoundLabel[];
  /** The page's balloons and candidates, ignored ones included. */
  occupied: readonly BBox[];
  page: number;
  idPrefix: string;
  firstOrder: number;
  now: number;
}): ScanCandidate[] {
  return foundLabels
    .filter((found) => !occupied.some((box) => overlapShare(found.box, box) >= 0.5))
    .map((found, index) => ({
      id: `${idPrefix}:${found.id}`,
      sourceCandidateId: found.id,
      page,
      order: firstOrder + index,
      state: "review" as const,
      text: found.text,
      rawText: found.reading,
      confidence: 1,
      recognized: true,
      reason: `Found by the reference-table label search: ${found.evidence.toLowerCase()}`,
      rule: LABEL_SEARCH_RULE,
      label: found.label,
      orientation:
        found.angle === 0 ? ("horizontal" as const) : Math.abs(found.angle) === 90 ? ("vertical" as const) : ("rotated" as const),
      rotation: found.angle,
      valueBox: found.box,
      createdAt: now,
      updatedAt: now,
    }));
}

/** Every cell of a column, once each (a merged cell serves several parts). */
export function columnCellBoxes(table: DimensionTable, columnId: string): BBox[] {
  const cells = new Map(table.cells.map((cell) => [cell.id, cell]));
  const ids = new Set(
    table.values
      .filter((value) => value.columnId === columnId && value.cellId)
      .map((value) => value.cellId as string)
  );
  return [...ids].flatMap((id) => {
    const cell = cells.get(id);
    return cell ? [cell.bbox] : [];
  });
}

export function linkDetections({
  table,
  review,
  detections,
  letterEvidence = [],
  tableRegions = [],
  foundLabels = [],
}: {
  table: DimensionTable;
  review: ReferenceReviewState;
  detections: readonly ReferenceDetection[];
  letterEvidence?: readonly LetterEvidence[];
  /** Labels the server read where they are printed (find_labels): they
   * stand in for a detection whose letter the scan lost or misread. */
  foundLabels?: readonly FoundLabel[];
  /** The sheet's tables. A detection inside one is a table cell — a REV
   * column's "A", a value the scan boxed — never a label in a view. */
  tableRegions?: readonly BBox[];
}): ReferenceLinkResult {
  const judged = new Map(letterEvidence.map((entry) => [entry.id, entry]));
  const setAside: SetAsideLetter[] = [];
  const columnsByKey = new Map<string, DimensionTable["columns"]>();
  for (const column of table.columns) {
    const key = labelKey(column.label);
    columnsByKey.set(key, [...(columnsByKey.get(key) ?? []), column]);
  }
  const row = table.rows.find((candidate) => candidate.id === review.selectedPartRowId) ?? null;
  const cells = new Map(table.cells.map((cell) => [cell.id, cell]));
  const general = review.generalTolerance.trim();

  const links: ReferenceLink[] = [];
  const unresolved: UnresolvedReference[] = [];

  const inTable = (box: BBox) => {
    const cx = box.x + box.width / 2;
    const cy = box.y + box.height / 2;
    return [table.bbox, ...tableRegions].some(
      (region) =>
        cx >= region.x &&
        cx <= region.x + region.width &&
        cy >= region.y &&
        cy <= region.y + region.height
    );
  };

  for (const detection of detections) {
    const manual = review.manualLinks[detection.id];
    if (!manual && inTable(detection.bbox)) continue;
    const scanned = parseDimensionLabel(detection.text);
    // The label search read the word printed here. It decides when the
    // scan's reading names no column, another column ("F" for C±0.3), or
    // drops the tolerance printed with the letter.
    const found = manual ? null : foundLabelAt(detection.bbox, foundLabels);
    const searched =
      found !== null &&
      (!scanned ||
        !columnsByKey.has(scanned.key) ||
        scanned.key !== labelKey(found.label) ||
        (found.tolerance !== null && scanned.tolerance === null))
        ? found
        : null;
    const parsed = searched ? parseDimensionLabel(searched.text) : scanned;
    const suggestion =
      !manual && !searched && (!parsed || !columnsByKey.has(parsed.key))
        ? subscriptSuggestion(detection.text, table.columns)
        : null;
    if (!manual && !parsed && !suggestion) {
      const text = detection.text.trim();
      if (TOLERANCE_ONLY.test(text)) {
        // "±0.3" with no nominal on a sheet whose dimensions are lettered:
        // a label whose letter the scan did not read.
        unresolved.push({
          kind: "label_lost",
          message: `"${text}" is a tolerance with no value or letter: the label's letter was probably not read. Link it to its column by hand.`,
          detectionIds: [detection.id],
          columnId: null,
        });
      } else if (MERGED_LABELS.test(text)) {
        const letters = [...text].filter((letter) => columnsByKey.has(letter));
        if (letters.length === text.length) {
          unresolved.push({
            kind: "merged_labels",
            message: `"${text}" is ${letters.join(" and ")} read as one detection. Draw each with Manual Balloon, or link it by hand.`,
            detectionIds: [detection.id],
            columnId: null,
          });
        }
      }
      continue;
    }

    const evidence = judged.get(detection.id);
    if (
      !manual &&
      !suggestion &&
      !searched &&
      parsed?.bare &&
      (evidence?.verdict === "section_marker" || evidence?.verdict === "not_a_letter")
    ) {
      setAside.push({
        detectionId: detection.id,
        text: detection.text,
        verdict: evidence.verdict,
        evidence: evidence.evidence,
      });
      continue;
    }

    let columns = manual
      ? table.columns.filter((column) => column.id === manual.columnId)
      : suggestion
        ? [suggestion.column]
        : (columnsByKey.get(parsed!.key) ?? []);
    const label = manual
      ? (columns[0]?.label ?? parsed?.label ?? "?")
      : suggestion
        ? suggestion.column.label
        : parsed!.label;
    const method: ReferenceLink["method"] = manual
      ? "manual"
      : searched || detection.fromLabelSearch || (found && parsed?.bare && !evidence)
        ? "label_search"
        : suggestion
          ? "subscript_reading"
          : parsed!.bare
            ? "bare_letter"
            : "exact_label";

    const base = {
      id: `link:${detection.id}`,
      detectionId: detection.id,
      detectionKind: detection.kind,
      detectionText: detection.text,
      detectionBox: detection.bbox,
      page: detection.page,
      label,
      rowId: row?.id ?? null,
      partNumber: row?.partNumber ?? null,
      method,
      evidence: searched?.evidence ?? evidence?.evidence ?? "",
    };

    // A tolerance printed without its letter ("±0.3", linked by hand) is
    // still the drawing's own tolerance for that dimension.
    const printedAlone = TOLERANCE_ONLY.test(detection.text.trim())
      ? `±${detection.text.trim().replace(/^(?:±|\+\s*\/?\s*-)\s*/, "").replace(",", ".")}`
      : null;
    const drawn = suggestion
      ? suggestion.tolerance
      : (parsed?.tolerance ?? (searched ? null : printedAlone));
    const tolerance = drawn ?? (general || null);
    const toleranceSource: ReferenceLink["toleranceSource"] = drawn
      ? "drawing"
      : general
        ? "title_block"
        : "none";

    if (columns.length === 0) {
      // A bare letter with no column of its name is almost always a section
      // or view letter; it is not a reference at all.
      if (method === "bare_letter") continue;
      links.push({
        ...base,
        columnId: null,
        columnLabel: null,
        cellId: null,
        cellBox: null,
        value: null,
        corrected: false,
        tolerance,
        toleranceSource,
        status: "unmatched",
        reason: `The table has no ${label} column`,
      });
      unresolved.push({
        kind: "missing_column",
        message: `${detection.text} names ${label}, which is not a column of the reference table.`,
        detectionIds: [detection.id],
        columnId: null,
      });
      continue;
    }
    if (columns.length > 1) {
      links.push({
        ...base,
        columnId: null,
        columnLabel: label,
        cellId: null,
        cellBox: null,
        value: null,
        corrected: false,
        tolerance,
        toleranceSource,
        status: "review",
        reason: `The table has ${columns.length} ${label} columns`,
      });
      unresolved.push({
        kind: "ambiguous",
        message: `${detection.text}: the table has ${columns.length} columns headed ${label}. Link it to one by hand.`,
        detectionIds: [detection.id],
        columnId: null,
      });
      continue;
    }

    const column = columns[0];
    columns = [column];
    if (!row) {
      links.push({
        ...base,
        columnId: column.id,
        columnLabel: column.label,
        cellId: null,
        cellBox: null,
        value: null,
        corrected: false,
        tolerance,
        toleranceSource,
        status: "review",
        reason: "Select the part number to take the value from",
      });
      continue;
    }

    const entry = table.values.find(
      (value) => value.rowId === row.id && value.columnId === column.id
    );
    const effective = entry ? effectiveValue(entry, review) : null;
    const cell = entry?.cellId ? (cells.get(entry.cellId) ?? null) : null;
    const value = effective?.status === "ok" ? effective.value : null;

    // A table that lists a tolerance beside each value gives the
    // dimension's own tolerance; only one printed in the view outranks it.
    const tabled = drawn ? null : (entry?.tolerance ?? null);
    const linkTolerance = tabled ?? tolerance;
    const linkSource: ReferenceLink["toleranceSource"] = tabled ? "table" : toleranceSource;

    let status: ReferenceLinkStatus = "matched";
    let reason = "";
    if (value === null) {
      status = "review";
      reason =
        effective?.status === "blank"
          ? `The table gives no ${column.label} for ${row.partNumber}`
          : `The ${column.label} value for ${row.partNumber} needs checking (${effective?.status ?? "missing"})`;
      unresolved.push({
        kind: "missing_value",
        message: `${detection.text}: ${reason}.`,
        detectionIds: [detection.id],
        columnId: column.id,
      });
    } else if (method === "label_search") {
      status = "review";
      reason = searched
        ? `Read as "${searched.text}" where the scan read "${detection.text.trim()}": confirm it`
        : detection.fromLabelSearch
          ? "Found by the label search, not the scan: confirm it labels this dimension"
          : "Read by the scan and the label search: confirm it labels this dimension";
    } else if (method === "subscript_reading") {
      status = "review";
      reason = `Read as "${detection.text.trim()}": confirm it is ${column.label}`;
    } else if (method === "bare_letter" && evidence?.verdict === "several_characters") {
      status = "review";
      reason = `${evidence.evidence}: confirm it is ${column.label} before it is used`;
    } else if (method === "bare_letter" && evidence?.verdict !== "dimension_line") {
      status = "review";
      reason = evidence
        ? `A lone letter: ${evidence.evidence.toLowerCase()}. Confirm it labels this dimension`
        : "A lone letter the geometry was not checked for: confirm it labels this dimension";
    } else if (method === "bare_letter") {
      reason = evidence!.evidence;
    }
    // A value with no tolerance from the drawing or the title block is not a
    // characteristic anyone can pass or fail: it waits for the inspector,
    // never goes out with a made-up "0".
    if (status === "matched" && linkSource === "none") {
      status = "review";
      reason = `${reason ? `${reason}; ` : ""}no tolerance on the drawing: enter the title-block general tolerance`;
    }

    links.push({
      ...base,
      columnId: column.id,
      columnLabel: column.label,
      cellId: cell?.id ?? null,
      cellBox: cell?.bbox ?? null,
      value,
      corrected: effective?.corrected ?? false,
      tolerance: linkTolerance,
      toleranceSource: linkSource,
      status,
      reason,
    });
  }

  // One column printed with two different tolerances is a conflict the
  // inspector settles; neither link is trusted until then.
  const byColumn = new Map<string, ReferenceLink[]>();
  for (const link of links) {
    if (link.columnId && link.toleranceSource === "drawing") {
      byColumn.set(link.columnId, [...(byColumn.get(link.columnId) ?? []), link]);
    }
  }
  for (const [columnId, group] of byColumn) {
    const tolerances = new Set(group.map((link) => link.tolerance));
    if (tolerances.size < 2) continue;
    for (const link of group) {
      link.status = link.status === "unmatched" ? link.status : "review";
      link.reason = `${link.label} is printed with different tolerances: ${[...tolerances].join(", ")}`;
    }
    unresolved.push({
      kind: "conflict",
      message: `${group[0].label} is printed with different tolerances (${[...tolerances].join(", ")}).`,
      detectionIds: group.map((link) => link.detectionId),
      columnId,
    });
  }

  if (!row && links.some((link) => link.columnId)) {
    unresolved.push({
      kind: "no_part",
      message: "Select the part number (ORDER-NO) the inspection is for.",
      detectionIds: links.filter((link) => link.columnId).map((link) => link.detectionId),
      columnId: null,
    });
  }

  return { links, unresolved, setAside };
}

/** A link's tolerance in the "+upper, -lower" form check sheets read. */
export function checksheetTolerance(tolerance: string | null): string {
  if (!tolerance) return "";
  const symmetric = /^±\s*(\d*\.?\d+)$/.exec(tolerance);
  if (symmetric) return `+${symmetric[1]}, -${symmetric[1]}`;
  const asymmetric = /^\+(\d*\.?\d+)\/-(\d*\.?\d+)$/.exec(tolerance);
  if (asymmetric) return `+${asymmetric[1]}, -${asymmetric[2]}`;
  return tolerance;
}

/** Every page's links, for exports and check sheets. */
export function allReferenceLinks(
  records: readonly {
    page: number;
    analysis: {
      dimensionTables: DimensionTable[];
      letterEvidence?: LetterEvidence[];
      candidates?: { bbox: BBox }[];
    };
    review: ReferenceReviewState;
  }[],
  annotations: readonly Annotation[],
  candidates: readonly ScanCandidate[]
): ReferenceLink[] {
  return records.flatMap((record) => {
    const table = record.analysis.dimensionTables.find(
      (candidate) => candidate.candidateId === record.review.activeCandidateId
    );
    if (!table) return [];
    return linkDetections({
      table,
      review: record.review,
      detections: referenceDetections(annotations, candidates, record.page),
      letterEvidence: record.analysis.letterEvidence ?? [],
      tableRegions: (record.analysis.candidates ?? []).map((candidate) => candidate.bbox),
    }).links;
  });
}

/** Links the inspector has nothing left to resolve on. */
export function verifiedLinks(links: readonly ReferenceLink[]): ReferenceLink[] {
  return links.filter(
    (link) => link.status === "matched" && link.value !== null && link.partNumber !== null
  );
}

/**
 * The project's values as every export and check sheet reads them.
 *
 * A letter dimension is an ordinary characteristic once linked: the table
 * gives its value, the view its tolerance, and the label says which column
 * of which part number it came from. An accepted balloon whose printed text
 * is the label ("K±0.5") takes the table value in place — never a second row
 * — and a label still waiting as a scan candidate becomes a value row at the
 * end. Links that are not fully matched change nothing.
 */
export function withDimensionReferences(
  annotations: readonly Annotation[],
  links: readonly ReferenceLink[]
): Annotation[] {
  const verified = verifiedLinks(links);
  if (verified.length === 0) return [...annotations];
  const byAnnotation = new Map(
    verified
      .filter((link) => link.detectionKind === "annotation")
      .map((link) => [link.detectionId, link])
  );
  const updated = annotations.map((annotation) => {
    const link = byAnnotation.get(annotation.id);
    if (!link) return annotation;
    return {
      ...annotation,
      // The letter and the part say where the value came from.
      label: `${link.label} · ${link.partNumber}`,
      value: link.value as string,
      range: checksheetTolerance(link.tolerance) || undefined,
    };
  });
  let next = annotations.reduce(
    (largest, annotation) =>
      annotation.kind === "label" ? largest : Math.max(largest, annotation.number),
    0
  );
  const added: Annotation[] = verified
    .filter((link) => link.detectionKind === "candidate")
    .map((link) => ({
      id: `dimension-reference:${link.detectionId}`,
      number: ++next,
      label: `${link.label} · ${link.partNumber}`,
      value: link.value as string,
      type: "Linear",
      confidence: 1,
      bbox: { ...link.detectionBox },
      rotation: 0,
      page: link.page,
      createdAt: 0,
      kind: "dimension",
      range: checksheetTolerance(link.tolerance) || undefined,
    }));
  return [...updated, ...added];
}
