import { describe, expect, it } from "vitest";
import {
  buildInspectionSheet,
  buildProjectBundle,
  buildVerificationPayload,
  normalizeLegacyAnnotations,
  parseProjectBundle,
  toleranceForExport,
} from "@/lib/project";
import { makeAnnotation } from "@/test/annotationFixture";
import type { PageReferenceTable } from "@/types/referencePoint";
import type { ScanCandidate } from "@/types/scanCandidate";

const retainedCandidate: ScanCandidate = {
  id: "candidate-1",
  sourceCandidateId: "C0007",
  page: 1,
  order: 0,
  state: "other",
  text: "REV A",
  rawText: "REV A",
  confidence: 0.91,
  recognized: true,
  reason: "Title-block text is not a drawing value",
  rule: "title_block",
  orientation: "horizontal",
  rotation: 0,
  valueBox: { x: 100, y: 200, width: 40, height: 12 },
  createdAt: 10,
  updatedAt: 10,
};

const referenceBox = { x: 10, y: 20, width: 30, height: 12 };
const referenceTables: PageReferenceTable[] = [
  {
    page: 1,
    bbox: referenceBox,
    headerBox: referenceBox,
    axes: ["X", "Y", "Z"],
    nameHeader: "POINT",
    points: [
      {
        symbol: "A",
        coordinates: [
          { axis: "X", value: "12.5" },
          { axis: "Z", value: "8" },
        ],
        nameBox: referenceBox,
        rowBox: referenceBox,
        markers: [{ bbox: referenceBox, score: 0.95, margin: 0.2 }],
      },
    ],
  },
];

describe("legacy annotation migration", () => {
  it("merges a mapped label into its value and reports orphan labels", () => {
    const mappedLabel = makeAnnotation({
      id: "label-mapped",
      number: 1,
      kind: "label",
      value: "Shaft diameter",
      method: "Inherited method",
      tool: "Micrometer",
    });
    const orphanLabel = makeAnnotation({
      id: "label-orphan",
      number: 2,
      kind: "label",
      value: "Unused label",
    });
    const value = makeAnnotation({
      id: "value",
      number: 7,
      label: "Stale child label",
      labelId: mappedLabel.id,
      labelSource: "ocr",
      method: "Value method",
      tool: undefined,
    });

    const migration = normalizeLegacyAnnotations([
      mappedLabel,
      orphanLabel,
      value,
    ]);

    expect(migration.orphanLabelCount).toBe(1);
    expect(migration.annotations).toHaveLength(1);
    expect(migration.annotations[0]).toMatchObject({
      id: "value",
      number: 1,
      kind: "dimension",
      label: "Shaft diameter",
      method: "Value method",
      tool: "Micrometer",
    });
    expect(migration.annotations[0]).not.toHaveProperty("labelId");
    expect(migration.annotations[0]).not.toHaveProperty("labelSource");
  });
});

describe("project and integration exports", () => {
  const values = [
    makeAnnotation({ id: "a", number: 1, value: "25", range: "0" }),
    makeAnnotation({
      id: "b",
      number: 2,
      value: "58.21±0.05",
      range: "+0.05, -0.05",
      label: "Outer diameter",
      method: "Measure",
      tool: "Micrometer",
      extras: { part1: "58.2" },
    }),
  ];

  it("builds one row per value with optional metadata and extra columns", () => {
    const sheet = buildInspectionSheet(values, ["part1", "part2"]);

    expect(sheet.headers).toEqual([
      "S.no",
      "Label",
      "Value",
      "Tolerance",
      "Min",
      "Max",
      "part1",
      "part2",
      "Method",
      "Tool",
    ]);
    // The value rows come first; the title-block section (a gap, then one row
    // per configured keyword) is appended under them and asserted separately.
    expect(sheet.rows.slice(0, values.length)).toEqual([
      ["1", "", "25", "0", "", "", "", "", "", ""],
      [
        "2",
        "Outer diameter",
        "58.21±0.05",
        "+0.05, -0.05",
        "",
        "",
        "58.2",
        "",
        "Measure",
        "Micrometer",
      ],
    ]);
  });

  it("completes one-sided tolerances only in exported data", () => {
    const upperOnly = makeAnnotation({
      id: "upper-only",
      number: 1,
      value: "25",
      range: "+0.1",
    });
    const lowerOnly = makeAnnotation({
      id: "lower-only",
      number: 2,
      value: "30",
      range: "-.5",
    });

    expect(toleranceForExport(upperOnly.range)).toBe("+0.1, -0");
    expect(toleranceForExport(lowerOnly.range)).toBe("+0, -.5");
    expect(toleranceForExport("+0.1, -0.2")).toBe("+0.1, -0.2");
    expect(toleranceForExport(undefined, "R0.6-0")).toBe("+0, -0");
    expect(toleranceForExport(undefined, "0.1+0.1")).toBe("+0.1, -0");
    expect(toleranceForExport(undefined, "R0.3+0.05")).toBe("+0.05, -0");
    expect(toleranceForExport(undefined, "65-0.01")).toBe("+0, -0.01");
    expect(toleranceForExport("0", "2N9")).toBe("0");
    expect(toleranceForExport(undefined, "R-5")).toBe("");

    const sheet = buildInspectionSheet([upperOnly, lowerOnly]);
    expect(sheet.rows[0][3]).toBe("+0.1, -0");
    expect(sheet.rows[1][3]).toBe("+0, -.5");

    expect(upperOnly.range).toBe("+0.1");
    expect(lowerOnly.range).toBe("-.5");
  });

  it("exports a limit dimension's Min and Max instead of a tolerance", () => {
    const limit = makeAnnotation({ number: 1, value: "Ø.501/.498" });
    const edited = makeAnnotation({
      id: "edited",
      number: 2,
      value: "66.16/65.41",
      min: "65.40",
      max: "66.16",
    });

    const sheet = buildInspectionSheet([limit, edited]);
    expect(sheet.rows[0].slice(2, 6)).toEqual(["Ø.501/.498", "", "0.498", "0.501"]);
    expect(sheet.rows[1].slice(2, 6)).toEqual(["66.16/65.41", "", "65.40", "66.16"]);
  });

  it("appends the configured title-block keywords under the value rows", () => {
    const sheet = buildInspectionSheet(values, []);
    const labels = sheet.rows
      .slice(values.length)
      .map((row) => row[1])
      .filter(Boolean);

    expect(labels).toEqual(["DWG", "REV"]);
    // Every row is the sheet's full width, so the columns stay aligned.
    expect(sheet.rows.every((row) => row.length === sheet.headers.length)).toBe(
      true
    );
  });

  it("places X/Y/Z reference values immediately after balloon values", () => {
    const sheet = buildInspectionSheet(values, [], referenceTables);

    expect(sheet.rows.slice(0, 5).map((row) => row.slice(0, 4))).toEqual([
      ["1", "", "25", "0"],
      ["2", "Outer diameter", "58.21±0.05", "+0.05, -0.05"],
      ["3", "A_X", "12.5", ""],
      ["4", "A_Y", "", ""],
      ["5", "A_Z", "8", ""],
    ]);
  });

  it("saves the balloon registry key without embedding SVG artwork", () => {
    const serialized = buildProjectBundle({
      projectName: "Test drawing",
      source: {
        fileName: "drawing.png",
        mimeType: "image/png",
        fileType: "image",
        dataUrl: "data:image/png;base64,AA==",
      },
      annotations: values,
      metadata: {
        partName: "Drive Bracket",
        documentNumber: "DB-1042",
        revisionNumber: "C",
      },
      referenceTables,
      savedAt: 123,
    });
    const bundle = parseProjectBundle(serialized);

    expect(bundle.annotations).toHaveLength(2);
    expect(bundle.metadata).toEqual({
      partName: "Drive Bracket",
      documentNumber: "DB-1042",
      revisionNumber: "C",
    });
    expect(bundle.referenceTables).toEqual(referenceTables);
    expect(bundle.balloonStyle).toEqual({
      styleId: "circle",
      styleVersion: 1,
      size: "medium",
    });
    expect(bundle.pageRotations).toEqual({});
    expect(serialized).toContain('"balloonStyle"');
    expect(serialized).not.toContain("artwork");
  });

  it("loads older project files with blank metadata", () => {
    const serialized = JSON.stringify({
      format: "doc-ocr-box.project",
      version: 1,
      projectName: "Legacy drawing",
      savedAt: 123,
      source: {
        fileName: "drawing.png",
        mimeType: "image/png",
        fileType: "image",
        dataUrl: "data:image/png;base64,AA==",
      },
      annotations: values,
    });

    expect(parseProjectBundle(serialized).metadata).toEqual({
      partName: "",
      documentNumber: "",
      revisionNumber: "",
    });
    expect(parseProjectBundle(serialized).referenceTables).toEqual([]);
    expect(parseProjectBundle(serialized).scanCandidates).toEqual([]);
    expect(parseProjectBundle(serialized).balloonStyle).toEqual({
      styleId: "circle",
      styleVersion: 1,
      size: "medium",
    });
    expect(parseProjectBundle(serialized).pageRotations).toEqual({});
  });

  it("round-trips unresolved candidates without adding them to exports", () => {
    const serialized = buildProjectBundle({
      projectName: "Candidate lifecycle",
      source: {
        fileName: "drawing.png",
        mimeType: "image/png",
        fileType: "image",
        dataUrl: "data:image/png;base64,AA==",
      },
      annotations: values,
      scanCandidates: [retainedCandidate],
      savedAt: 123,
    });
    const bundle = parseProjectBundle(serialized);
    const exported = buildVerificationPayload(
      bundle.annotations,
      bundle.projectName
    );

    expect(bundle.version).toBe(6);
    expect(bundle.scanCandidates).toEqual([retainedCandidate]);
    expect(exported.items).toHaveLength(values.length);
    expect(JSON.stringify(exported)).not.toContain("candidate-1");
  });

  it("round-trips per-page clockwise rotations", () => {
    const serialized = buildProjectBundle({
      projectName: "Rotated pages",
      source: {
        fileName: "drawing.pdf",
        mimeType: "application/pdf",
        fileType: "pdf",
        dataUrl: "data:application/pdf;base64,AA==",
      },
      annotations: values,
      pageRotations: { 1: 90, 3: 270 },
      savedAt: 123,
    });

    expect(parseProjectBundle(serialized).pageRotations).toEqual({
      1: 90,
      3: 270,
    });
  });

  it("persists individual visibility without removing hidden values from exports", () => {
    const hiddenValue = makeAnnotation({
      id: "hidden",
      number: 1,
      hidden: true,
    });
    const serialized = buildProjectBundle({
      projectName: "Visibility test",
      source: {
        fileName: "drawing.png",
        mimeType: "image/png",
        fileType: "image",
        dataUrl: "data:image/png;base64,AA==",
      },
      annotations: [hiddenValue],
      savedAt: 123,
    });
    const bundle = parseProjectBundle(serialized);
    const payload = buildVerificationPayload(
      bundle.annotations,
      "Visibility test"
    );

    expect(bundle.annotations[0].hidden).toBe(true);
    expect(payload.items).toHaveLength(1);
    expect(payload.items[0].value).toBe(hiddenValue.value);
  });

  it("builds a verification payload with no separate label items", () => {
    const payload = buildVerificationPayload(
      values,
      "Test drawing",
      "https://example.invalid/verify",
      ["part1"],
      {
        partName: "Drive Bracket",
        documentNumber: "DB-1042",
        revisionNumber: "C",
      }
    );

    expect(payload.items).toHaveLength(2);
    expect(payload.items.every(({ kind }) => kind === "dimension")).toBe(true);
    expect(payload.items[1]).toMatchObject({
      number: 2,
      label: "Outer diameter",
      value: "58.21±0.05",
      range: "+0.05, -0.05",
    });
    expect(payload.sheet?.extraColumns).toEqual(["part1"]);
    expect(payload.metadata.documentNumber).toBe("DB-1042");
  });

  it("appends three reference items after the balloon items", () => {
    const payload = buildVerificationPayload(
      values,
      "Test drawing",
      "https://example.invalid/verify",
      [],
      undefined,
      referenceTables
    );

    expect(payload.items.slice(2).map(({ number, label, value }) => ({
      number,
      label,
      value,
    }))).toEqual([
      { number: 3, label: "A_X", value: "12.5" },
      { number: 4, label: "A_Y", value: "" },
      { number: 5, label: "A_Z", value: "8" },
    ]);
  });
});
