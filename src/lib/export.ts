import type { Annotation } from "@/types/annotation";
import {
  buildInspectionSheet,
  hasInspectionLimits,
  limitsForExport,
  toleranceForExport,
  type InspectionSheet,
} from "@/lib/project";
import { parseChecksheetReading } from "@/lib/checksheetRange";
import {
  normalizeDocumentMetadata,
  type DocumentMetadata,
} from "@/types/documentMetadata";
import {
  deriveRange,
  hasToleranceIntent,
  pointDecimals,
} from "@/lib/valueFields";
import type { PageReferenceTable } from "@/types/referencePoint";

const TOLERANCE_NUMBER = String.raw`(?:\d+(?:\.\d+)?|\.\d+)`;
const VALID_TOLERANCE = new RegExp(
  String.raw`^(?:${TOLERANCE_NUMBER}|±\s*${TOLERANCE_NUMBER}|[+-]\s*${TOLERANCE_NUMBER}\s*,?\s*[+-]\s*${TOLERANCE_NUMBER})$`
);

const SIGNED_PAIR = new RegExp(
  String.raw`^([+-]\s*${TOLERANCE_NUMBER})\s*,?\s*([+-]\s*${TOLERANCE_NUMBER})$`
);

/** A signed pair may sit on one side of nominal, but upper must not be below lower. */
function isValidTolerance(tolerance: string): boolean {
  if (!VALID_TOLERANCE.test(tolerance)) return false;
  const pair = SIGNED_PAIR.exec(tolerance);
  if (!pair) return true;
  const limit = (text: string) => Number(text.replace(/\s+/g, ""));
  return limit(pair[1]) >= limit(pair[2]);
}

/**
 * Return dimensions containing tolerance-like text that cannot be interpreted.
 * The annotations remain untouched and editable; callers use this only to
 * prevent saving/exporting an ambiguous checksheet.
 */
export function findMalformedToleranceAnnotations(
  annotations: Annotation[]
): Annotation[] {
  return annotations.filter((annotation) => {
    if ((annotation.kind ?? "dimension") !== "dimension") return false;

    // A limit dimension has Min and Max instead of a tolerance.
    if (hasInspectionLimits(annotation)) {
      const [min, max] = limitsForExport(annotation).map(parseChecksheetReading);
      return min == null || max == null || min > max;
    }

    const tolerance = toleranceForExport(
      annotation.range,
      annotation.value
    ).trim();
    if (tolerance) return !isValidTolerance(pointDecimals(tolerance));

    return deriveRange(annotation.value) === "" &&
      hasToleranceIntent(annotation.value);
  });
}
/** In-memory form of the inspection JSON export. */
export interface InspectionJSON {
  metadata: DocumentMetadata;
  data: Array<Record<string, string>>;
  extra_columns: string[];
}

/** Build the inspection JSON object for downloads and backend conversion. */
export function buildInspectionJSON(
  annotations: Annotation[],
  extraColumns: string[] = [],
  metadata?: Partial<DocumentMetadata> | null,
  referenceTables: readonly PageReferenceTable[] = []
): InspectionJSON {
  const sheet = buildInspectionSheet(annotations, extraColumns, referenceTables);
  const data = sheet.rows.map((row) =>
    Object.fromEntries(sheet.headers.map((header, i) => [header, row[i]]))
  );
  return {
    metadata: normalizeDocumentMetadata(metadata),
    data,
    extra_columns: sheet.extraColumns,
  };
}

/**
 * Inspection JSON: document metadata plus one object per inspection row under
 * `data`, with the inspector-filled `extra_columns` names listed separately.
 * No bbox/rotation/etc. is included — use Save Project for a reloadable file.
 */
export function exportInspectionJSON(
  annotations: Annotation[],
  extraColumns: string[] = [],
  metadata?: Partial<DocumentMetadata> | null,
  referenceTables: readonly PageReferenceTable[] = []
): string {
  return JSON.stringify(
    buildInspectionJSON(annotations, extraColumns, metadata, referenceTables),
    null,
    2
  );
}

/** Serialize an inspection sheet (S.no, Label, Value, Tolerance, extra columns,
 * Method, Tool) to CSV. */
export function inspectionSheetCSV(sheet: InspectionSheet): string {
  const csv = (s: string) => `"${String(s).replace(/"/g, '""')}"`;
  return [sheet.headers, ...sheet.rows]
    .map((row) => row.map(csv).join(","))
    .join("\n");
}

/** Build and serialize the inspection sheet with the given extra columns. */
export function exportInspectionCSV(
  annotations: Annotation[],
  extraColumns: string[] = [],
  metadata?: Partial<DocumentMetadata> | null,
  referenceTables: readonly PageReferenceTable[] = []
): string {
  const normalized = normalizeDocumentMetadata(metadata);
  const csv = (s: string) => `"${String(s).replace(/"/g, '""')}"`;
  const metadataRows = [
    ["Metadata Field", "Value"],
    ["Part Name", normalized.partName],
    ["Document Number", normalized.documentNumber],
    ["Revision Number", normalized.revisionNumber],
  ];
  return [
    ...metadataRows.map((row) => row.map(csv).join(",")),
    "",
    inspectionSheetCSV(
      buildInspectionSheet(annotations, extraColumns, referenceTables)
    ),
  ].join("\n");
}

/**
 * Annotations as XML, carrying the SAME table as the CSV and JSON exports:
 * S.no, Label, Value, Tolerance, the inspector's extra columns, Method, Tool.
 *
 * Column names are carried in a `name` attribute rather than as element names
 * because the extra columns are typed by the user and may contain spaces or
 * other characters that are not valid in an XML element name.
 */
export function exportXML(
  annotations: Annotation[],
  extraColumns: string[] = [],
  metadata?: Partial<DocumentMetadata> | null,
  referenceTables: readonly PageReferenceTable[] = []
): string {
  const sheet = buildInspectionSheet(annotations, extraColumns, referenceTables);
  const normalizedMetadata = normalizeDocumentMetadata(metadata);

  const columns = sheet.headers
    .map((h) => `    <column>${escapeXml(h)}</column>`)
    .join("\n");

  const rows = sheet.rows
    .map((row) => {
      const cells = row
        .map(
          (cell, i) =>
            `      <cell name="${escapeXml(sheet.headers[i])}">${escapeXml(
              cell
            )}</cell>`
        )
        .join("\n");
      return `    <row>\n${cells}\n    </row>`;
    })
    .join("\n");

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    "<inspection>",
    "  <metadata>",
    `    <partName>${escapeXml(normalizedMetadata.partName)}</partName>`,
    `    <documentNumber>${escapeXml(normalizedMetadata.documentNumber)}</documentNumber>`,
    `    <revisionNumber>${escapeXml(normalizedMetadata.revisionNumber)}</revisionNumber>`,
    "  </metadata>",
    "  <columns>",
    columns,
    "  </columns>",
    "  <rows>",
    rows,
    "  </rows>",
    "</inspection>",
    "",
  ].join("\n");
}

function escapeXml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/** Excel (notably on macOS) reads a BOM-less .csv as legacy Mac Roman/ANSI,
 * which mangles Ø, ° and en dashes. A UTF-8 BOM makes it detect UTF-8.
 * Deliberately CSV-only: a BOM breaks strict JSON/XML parsers. */
export const UTF8_BOM = "\ufeff";

export function downloadFile(
  content: string,
  filename: string,
  mime: string
): void {
  const body = mime.includes("csv") ? UTF8_BOM + content : content;
  downloadBlob(new Blob([body], { type: mime }), filename);
}

/** Save an already-built Blob (e.g. a rendered PNG) to the user's downloads. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  // Give the browser a tick to start the download before dropping the URL —
  // a ballooned page PNG is large enough for an immediate revoke to race it.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
