import type ExcelJS from "exceljs";
import { checksheetNumericRange, parseChecksheetReading } from "@/lib/checksheetRange";
import { EXCEL_MIME_TYPE, excelDownloadName } from "@/lib/excelExport";
import { downloadBlob, findMalformedToleranceAnnotations } from "@/lib/export";
import { isNoteAnnotation } from "@/lib/notes";
import {
  hasInspectionLimits,
  limitsForExport,
  toleranceForExport,
} from "@/lib/project";
import { deriveRange, toleranceSpecification } from "@/lib/valueFields";
import { TOOL_OPTIONS, type Annotation } from "@/types/annotation";
import type { DocumentMetadata } from "@/types/documentMetadata";

const columns = [
  { header: "S.No", width: 5.19921875 },
  { header: "Part Code", width: 9.7734375 },
  { header: "Description", width: 11.265625 },
  { header: "Inspection Item", width: 14.984375 },
  { header: "Criteria", width: 7.6484375 },
  { header: "Min", width: 4.59765625 },
  { header: "Max", width: 4.96484375 },
  { header: "Inspection Method", width: 18.01171875 },
  { header: "Inspection. Tool", width: 15.31640625 },
  { header: "Sampling Plan", width: 13.62890625 },
];

const border = { style: "thin" } as const;
const cellStyle: Partial<ExcelJS.Style> = {
  font: { name: "Calibri", size: 12, bold: true },
  border: { top: border, left: border, bottom: border, right: border },
};

function excelBound(value?: number): number | null {
  return value == null || !Number.isFinite(value)
    ? null
    : Number(value.toPrecision(15));
}

function inspectionCriteria(
  annotation: Annotation
): [criteria: string, min: number | null, max: number | null] {
  const value = annotation.value.trim();
  if (annotation.type === "GD&T" || isNoteAnnotation(annotation)) {
    return [value, null, null];
  }

  if (hasInspectionLimits(annotation)) {
    const [min, max] = limitsForExport(annotation).map(parseChecksheetReading);
    return min != null && max != null && min > max
      ? [value, null, null]
      : [value, min, max];
  }

  const tolerance = toleranceForExport(annotation.range, value).trim();
  if (!tolerance || tolerance === "0") return [value, null, null];

  const embedded = deriveRange(value);
  const criteria = embedded === tolerance ? value : `${value} (${tolerance})`;
  if (findMalformedToleranceAnnotations([annotation]).length) {
    return [criteria, null, null];
  }

  const range = checksheetNumericRange(toleranceSpecification(value), tolerance);
  return [criteria, excelBound(range?.min), excelBound(range?.max)];
}

export async function buildMispWorkbook(
  annotations: Annotation[],
  metadata: DocumentMetadata
): Promise<ExcelJS.Workbook> {
  const excel = await import("exceljs");
  const workbook = new (excel.default ?? excel).Workbook();
  const sheet = workbook.addWorksheet("MIS-P Master");
  sheet.columns = columns;

  const balloons = annotations
    .filter(({ kind }) => kind !== "label")
    .sort((left, right) => left.number - right.number);

  for (const annotation of balloons) {
    const [criteria, min, max] = inspectionCriteria(annotation);
    sheet.addRow([
      annotation.number,
      metadata.partCode ?? "",
      metadata.partName,
      annotation.label,
      criteria,
      min,
      max,
      annotation.method ?? "",
      annotation.tool ?? "",
      annotation.samplingPlan ?? "",
    ]);
  }

  const styledRows = Math.max(21, sheet.rowCount);
  for (let row = 1; row <= styledRows; row += 1) {
    for (let column = 1; column <= columns.length; column += 1) {
      sheet.getCell(row, column).style = cellStyle;
    }
  }

  // ExcelJS supports range validation at runtime, although its types omit it.
  const { dataValidations } = sheet as ExcelJS.Worksheet & {
    dataValidations: { add(range: string, rule: ExcelJS.DataValidation): void };
  };
  dataValidations.add(`I2:I${Math.max(1001, styledRows)}`, {
    type: "list",
    allowBlank: true,
    formulae: ['"' + TOOL_OPTIONS.join(",") + '"'],
  });
  return workbook;
}

export async function downloadMispWorkbook(
  annotations: Annotation[],
  metadata: DocumentMetadata,
  fileName: string
): Promise<string> {
  const name = excelDownloadName(fileName);
  const workbook = await buildMispWorkbook(annotations, metadata);
  const buffer = await workbook.xlsx.writeBuffer();
  downloadBlob(new Blob([new Uint8Array(buffer)], { type: EXCEL_MIME_TYPE }), name);
  return name;
}
