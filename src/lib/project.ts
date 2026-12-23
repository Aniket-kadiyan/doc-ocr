import {
  normalizePageReferenceAnalyses,
  type PageReferenceAnalysis,
} from "@/lib/referenceAnalysis";
import type { Annotation } from "@/types/annotation";
import type { ScanCandidate } from "@/types/scanCandidate";
import { collectNotePoints } from "@/lib/notes";
import { getTitleKeywords } from "@/lib/titleKeywords";
import { titleFieldFor } from "@/lib/labelRules";
import { renumberValueAnnotations } from "@/lib/annotationNumbers";
import { deriveRange, limitValues, pointDecimals } from "@/lib/valueFields";
import {
  normalizeDocumentMetadata,
  type DocumentMetadata,
} from "@/types/documentMetadata";
import {
  buildReferenceValueRows,
  normalizePageReferenceTables,
} from "@/lib/referenceValues";
import type { PageReferenceTable } from "@/types/referencePoint";
import { normalizeBalloonStyleSelection } from "@/lib/balloonStyle";
import type { BalloonStyleSelection } from "@/types/balloonStyle";
import { normalizePageRotations } from "@/lib/pageRotation";
import type { PageRotations } from "@/types/pageRotation";

/**
 * Self-contained project bundle: the source drawing (embedded as a data URL so
 * the file is portable), every annotation, and document metadata. Saving
 * produces one `.docbox.json` file; loading restores the drawing and its saved
 * project data.
 */
export const PROJECT_FORMAT = "doc-ocr-box.project";
export const PROJECT_VERSION = 7;
/** Version of the `referenceAnalysis` block inside a project file. */
export const REFERENCE_ANALYSIS_SCHEMA_VERSION = 1;

export interface ProjectSource {
  fileName: string;
  mimeType: string;
  fileType: "pdf" | "image" | "cad";
  /** data:<mime>;base64,... — the original bytes, so the bundle is portable. */
  dataUrl: string;
}

/** Minimal {value,label} view sent to a remote server for checking. */
export interface VerificationItem {
  number: number;
  label: string;
  value: string;
  type: Annotation["type"];
  kind: NonNullable<Annotation["kind"]>;
  method: string;
  tool: string;
  range: string;
  /** A limit dimension's bounds; empty for a toleranced value. */
  min: string;
  max: string;
  /** id of the mapped label annotation (dimensions only). */
  labelId: string;
  page: number;
  confidence: number;
  bbox: Annotation["bbox"];
}

/**
 * Inspection table laid out for the shop floor: one row per dimension with
 * columns S.no, Label, Method, tool, value+range, then one empty column per
 * physical part (part1…partN) for measured readings.
 */
export interface InspectionSheet {
  /** Names of the extra, inspector-filled columns inserted before Method/Tool. */
  extraColumns: string[];
  headers: string[];
  rows: string[][];
}

export interface VerificationPayload {
  projectName: string;
  metadata: DocumentMetadata;
  /** Optional remote endpoint baked into the file for reference. */
  endpoint: string;
  items: VerificationItem[];
  /** Present when the user supplied a part count for inspection. */
  sheet?: InspectionSheet;
}

/** A limit dimension's Min and Max for export: as saved, else as written in
 * its value; empty for every other value. */
export function limitsForExport(a: Annotation): [string, string] {
  if (a.min != null && a.max != null) return [a.min, a.max];
  const limits = limitValues(a.value);
  return limits ? [limits.min, limits.max] : ["", ""];
}

/** The Tolerance cell: empty for a limit dimension, whose Min and Max stand
 * in for it. */
function exportedTolerance(a: Annotation): string {
  return limitsForExport(a)[0] ? "" : toleranceForExport(a.range, a.value);
}

/** Combine a dimension's value with its ± range, e.g. `5.27 +0.50, -0.50`. */
export function valueWithRange(a: Annotation): string {
  return a.range ? `${a.value} ${a.range}` : a.value;
}

const EXPORT_TOLERANCE_NUMBER = String.raw`(?:\d+(?:\.\d+)?|\.\d+)`;
const SINGLE_UPPER_TOLERANCE = new RegExp(
  String.raw`^\+\s*(${EXPORT_TOLERANCE_NUMBER})$`
);
const SINGLE_LOWER_TOLERANCE = new RegExp(
  String.raw`^-\s*(${EXPORT_TOLERANCE_NUMBER})$`
);

/**
 * Complete a one-sided tolerance for exported data without changing the
 * editable annotation. An explicit Range value always takes precedence over
 * tolerance text embedded at the end of Value.
 */
export function toleranceForExport(
  tolerance?: string,
  value?: string
): string {
  const original = tolerance ?? "";
  const trimmed = pointDecimals(original.trim());

  const upper = SINGLE_UPPER_TOLERANCE.exec(trimmed);
  if (upper) return `+${upper[1]}, -0`;

  const lower = SINGLE_LOWER_TOLERANCE.exec(trimmed);
  if (lower) return `+0, -${lower[1]}`;

  if (trimmed) return original;

  // Re-read older annotations using the current value grammar. This covers
  // stacked deviations, single deviations, counts and fit/thread notation.
  return deriveRange(value ?? "") || original;
}

/** New projects contain value annotations only. Older projects may still have
 * separate label annotations, which are merged into their mapped value here. */
export interface LegacyAnnotationMigration {
  annotations: Annotation[];
  orphanLabelCount: number;
}

export function normalizeLegacyAnnotations(
  annotations: Annotation[]
): LegacyAnnotationMigration {
  const legacyLabels = new Map(
    annotations
      .filter((annotation) => annotation.kind === "label")
      .map((annotation) => [annotation.id, annotation])
  );
  const values = annotations.filter(
    (annotation) => annotation.kind !== "label"
  );
  const usedLabelIds = new Set(
    values
      .map((annotation) => annotation.labelId)
      .filter((id): id is string => Boolean(id && legacyLabels.has(id)))
  );

  const normalized = values.map((annotation) => {
    const parent = annotation.labelId
      ? legacyLabels.get(annotation.labelId)
      : undefined;
    const {
      labelId: _labelId,
      labelSource: _labelSource,
      ...valueAnnotation
    } = annotation;
    void _labelId;
    void _labelSource;

    return {
      ...valueAnnotation,
      kind: "dimension" as const,
      // The old parent was the editable source of truth for label text.
      label: parent ? parent.value : annotation.label ?? "",
      method: annotation.method || parent?.method || undefined,
      tool: annotation.tool || parent?.tool || undefined,
    };
  });

  return {
    annotations: renumberValueAnnotations(normalized),
    orphanLabelCount: [...legacyLabels.keys()].filter(
      (id) => !usedLabelIds.has(id)
    ).length,
  };
}

/** Values only, including old records where kind was omitted. */
export function valueAnnotations(annotations: Annotation[]): Annotation[] {
  return normalizeLegacyAnnotations(annotations).annotations.sort(
    (left, right) => left.number - right.number
  );
}

/** Build the inspection table. Columns: S.no, Label, Value, Tolerance, Min, Max, then any
 * inspector-filled `extraColumns` (left blank), then Method and Tool. One row
 * per value (dimension). */
export function buildInspectionSheet(
  annotations: Annotation[],
  extraColumns: string[] = [],
  referenceTables: readonly PageReferenceTable[] = []
): InspectionSheet {
  const headers = [
    "S.no",
    "Label",
    "Value",
    "Tolerance",
    "Min",
    "Max",
    ...extraColumns,
    "Method",
    "Tool",
  ];
  const valueRows = valueAnnotations(annotations)
    .sort((a, b) => a.number - b.number)
    .map((a) => [
      String(a.number),
      oneLine(a.label ?? ""),
      oneLine(a.value),
      exportedTolerance(a),
      ...limitsForExport(a),
      ...extraColumns.map((col) => a.extras?.[col] ?? ""),
      a.method ?? "",
      a.tool ?? "",
    ]);
  const nextNumber =
    valueRows.reduce(
      (largest, row) => Math.max(largest, Number(row[0]) || 0),
      0
    ) + 1;
  const referenceRows = buildReferenceValueRows(referenceTables).map(
    (reference, index) => [
      String(nextNumber + index),
      reference.label,
      reference.value,
      "",
      "",
      "",
      ...extraColumns.map(() => ""),
      "",
      "",
    ]
  );
  return {
    extraColumns,
    headers,
    rows: [
      ...valueRows,
      ...referenceRows,
      // Title-block fields first, then the notes paragraph below them.
      ...titleFieldRows(annotations, headers.length),
      ...notesRows(annotations, headers.length),
    ],
  };
}

/** Blank rows separating the dimension table from the title-block fields. */
const TITLE_GAP_ROWS = 3;

/**
 * The configured "Keywords to look for" and the value read for each, written
 * under the dimension rows: keyword in the Label column, value in the Value
 * column.
 *
 * Every configured keyword gets a row, including ones the OCR could not find —
 * a blank value is a prompt to fill the field in by hand, where dropping the
 * row would hide the miss entirely.
 */
function titleFieldRows(annotations: Annotation[], width: number): string[][] {
  const keywords = getTitleKeywords();
  if (keywords.length === 0) return [];

  const blank = () => Array<string>(width).fill("");
  const rows = keywords.map((keyword) => {
    // Matched by the keyword the field was read for, not by re-matching its
    // read label: "DWG NO." never matched a field read as "DWG: 47630", so
    // the export showed it blank while the drawing had it.
    const match = titleFieldFor(annotations, keyword);
    const row = blank();
    row[1] = match ? oneLine(match.label) : keyword; // Label column
    row[2] = match ? oneLine(match.value) : ""; // Value column
    return row;
  });

  return [...Array.from({ length: TITLE_GAP_ROWS }, blank), ...rows];
}

/** Flatten a multi-line read onto one sheet line. A dimension never contains a
 * newline; a notes block kept inline does, and it renders as one very tall cell
 * in Excel if left as-is. */
function oneLine(s: string): string {
  return s.replace(/\s*\n\s*/g, " ").trim();
}

/** Blank rows separating the dimension table from the NOTES block below it. */
const NOTES_GAP_ROWS = 6;

/**
 * The NOTES block appended under the dimension rows: a gap, a "NOTES" heading,
 * then one row per numbered point with the drawing's own numbering kept in the
 * text. Returns [] when the drawing has no notes, so sheets without a notes
 * block are unchanged.
 *
 * Notes are additive: the note annotation keeps its balloon and its ordinary
 * dimension row above, and is expanded point-by-point here.
 */
function notesRows(annotations: Annotation[], width: number): string[][] {
  const points = collectNotePoints(annotations);
  if (points.length === 0) return [];

  const blank = () => Array<string>(width).fill("");
  const textRow = (text: string) => {
    const row = blank();
    row[1] = text; // Label column
    return row;
  };

  return [
    ...Array.from({ length: NOTES_GAP_ROWS }, blank),
    textRow("NOTES"),
    ...points.map(textRow),
  ];
}

export interface ProjectBundle {
  format: typeof PROJECT_FORMAT;
  version: number;
  projectName: string;
  savedAt: number;
  source: ProjectSource;
  annotations: Annotation[];
  /** Unaccepted detector outcomes; never included in inspection rows. */
  scanCandidates: ScanCandidate[];
  metadata: DocumentMetadata;
  /** One detected coordinate-reference table per page. */
  referenceTables: PageReferenceTable[];
  /**
   * Model-backed reference analyses with the inspector's review of each
   * (project version 7+). Versioned on its own, so the shape can change
   * without breaking older readers; absent from older files.
   */
  referenceAnalysis?: {
    schemaVersion: typeof REFERENCE_ANALYSIS_SCHEMA_VERSION;
    pages: PageReferenceAnalysis[];
  };
  /** Registry key only. SVG artwork remains deployment-owned. */
  balloonStyle: BalloonStyleSelection;
  /** Clockwise rotation per 1-based page; omitted pages are 0 degrees. */
  pageRotations: PageRotations;
  /** Optional/legacy: older project files embedded a verification payload that
   * just mirrored `annotations`. New saves omit it; "Send for Verification"
   * rebuilds it on demand. */
  verification?: VerificationPayload;
}

/** Reduce annotations to the value/label view a checking server needs. When
 * `extraColumns` is given, attach the inspection sheet with those columns. */
export function buildVerificationPayload(
  annotations: Annotation[],
  projectName: string,
  endpoint = verificationEndpoint(),
  extraColumns?: string[],
  metadata?: Partial<DocumentMetadata> | null,
  referenceTables: readonly PageReferenceTable[] = []
): VerificationPayload {
  const values = valueAnnotations(annotations);
  const nextNumber =
    values.reduce(
      (largest, annotation) => Math.max(largest, annotation.number),
      0
    ) + 1;
  const referenceItems: VerificationItem[] = buildReferenceValueRows(
    referenceTables
  ).map((reference, index) => ({
    number: nextNumber + index,
    label: reference.label,
    value: reference.value,
    type: "Reference",
    kind: "dimension",
    method: "",
    tool: "",
    range: "",
    min: "",
    max: "",
    labelId: "",
    page: reference.page,
    confidence: Math.max(0, ...reference.markers.map((marker) => marker.score)),
    bbox: { ...(reference.markers[0]?.bbox ?? reference.nameBox) },
  }));
  return {
    projectName,
    metadata: normalizeDocumentMetadata(metadata),
    endpoint,
    ...(extraColumns != null
      ? { sheet: buildInspectionSheet(annotations, extraColumns, referenceTables) }
      : {}),
    items: [
      ...values.map((a) => ({
        number: a.number,
        label: a.label ?? "",
        value: a.value,
        type: a.type,
        kind: "dimension" as const,
        method: a.method ?? "",
        tool: a.tool ?? "",
        range: exportedTolerance(a),
        min: limitsForExport(a)[0],
        max: limitsForExport(a)[1],
        labelId: "",
        page: a.page,
        confidence: a.confidence,
        bbox: a.bbox,
      })),
      ...referenceItems,
    ],
  };
}

/** Configured verification server, if any (NEXT_PUBLIC_VERIFY_API_URL). */
export function verificationEndpoint(): string {
  return process.env.NEXT_PUBLIC_VERIFY_API_URL ?? "";
}

/** Serialize a full project (drawing + annotations + verification) to JSON. */
export function buildProjectBundle(args: {
  projectName: string;
  source: ProjectSource;
  annotations: Annotation[];
  scanCandidates?: ScanCandidate[];
  metadata?: Partial<DocumentMetadata> | null;
  referenceTables?: readonly PageReferenceTable[];
  referenceAnalyses?: readonly PageReferenceAnalysis[];
  balloonStyle?: Partial<BalloonStyleSelection> | null;
  pageRotations?: PageRotations;
  savedAt: number;
}): string {
  const bundle: ProjectBundle = {
    format: PROJECT_FORMAT,
    version: PROJECT_VERSION,
    projectName: args.projectName,
    savedAt: args.savedAt,
    source: args.source,
    annotations: normalizeLegacyAnnotations(args.annotations).annotations,
    scanCandidates: args.scanCandidates ?? [],
    metadata: normalizeDocumentMetadata(args.metadata),
    referenceTables: normalizePageReferenceTables(args.referenceTables ?? []),
    referenceAnalysis: {
      schemaVersion: REFERENCE_ANALYSIS_SCHEMA_VERSION,
      pages: normalizePageReferenceAnalyses(args.referenceAnalyses ?? []),
    },
    balloonStyle: normalizeBalloonStyleSelection(args.balloonStyle),
    pageRotations: normalizePageRotations(args.pageRotations),
  };
  return JSON.stringify(bundle, null, 2);
}

/** Parse and validate a `.docbox.json` bundle. Throws on malformed input. */
export function parseProjectBundle(text: string): ProjectBundle {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error("Not a valid project file (invalid JSON).");
  }
  const b = raw as Partial<ProjectBundle>;
  if (b?.format !== PROJECT_FORMAT) {
    throw new Error("Not a doc-ocr-box project file.");
  }
  if (!b.source?.dataUrl || !b.source.fileType) {
    throw new Error("Project file is missing its embedded drawing.");
  }
  if (!Array.isArray(b.annotations)) {
    throw new Error("Project file is missing its annotations.");
  }
  return {
    ...(b as ProjectBundle),
    version: Number(b.version) || 1,
    scanCandidates: Array.isArray(b.scanCandidates) ? b.scanCandidates : [],
    metadata: normalizeDocumentMetadata(b.metadata),
    referenceTables: normalizePageReferenceTables(
      Array.isArray(b.referenceTables) ? b.referenceTables : []
    ),
    referenceAnalysis: {
      schemaVersion: REFERENCE_ANALYSIS_SCHEMA_VERSION,
      // A shape this build does not know is left out, not misread; the rest
      // of the project still opens.
      pages:
        b.referenceAnalysis?.schemaVersion === REFERENCE_ANALYSIS_SCHEMA_VERSION &&
        Array.isArray(b.referenceAnalysis.pages)
          ? normalizePageReferenceAnalyses(b.referenceAnalysis.pages)
          : [],
    },
    balloonStyle: normalizeBalloonStyleSelection(b.balloonStyle),
    pageRotations: normalizePageRotations(b.pageRotations),
  };
}

/** POST the value/label payload to a remote server for checking. */
export async function sendForVerification(
  url: string,
  payload: VerificationPayload
): Promise<unknown> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Server responded ${res.status} ${res.statusText}`);
  }
  const ct = res.headers.get("content-type") ?? "";
  return ct.includes("application/json") ? res.json() : res.text();
}

/** Read a File as a base64 data URL (for embedding the source drawing). */
export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = () => reject(reader.error ?? new Error("File read failed"));
    reader.readAsDataURL(file);
  });
}

/** Reconstruct a File from a stored data URL (for re-rendering on load). */
export function dataUrlToFile(
  dataUrl: string,
  fileName: string,
  mimeType: string
): File {
  const comma = dataUrl.indexOf(",");
  const base64 = dataUrl.slice(comma + 1);
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new File([bytes], fileName, {
    type: mimeType || dataUrl.slice(5, comma).split(";")[0],
  });
}
