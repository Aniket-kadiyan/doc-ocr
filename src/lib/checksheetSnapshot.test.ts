import { describe, expect, it } from "vitest";
import { buildChecksheetCreationSnapshot } from "@/lib/checksheetSnapshot";
import type { ProjectRecord } from "@/lib/db";
import { makeAnnotation } from "@/test/annotationFixture";
import type { PageReferenceTable } from "@/types/referencePoint";
import type { ScanCandidate } from "@/types/scanCandidate";
import type { ReferenceLink } from "@/lib/referenceLinks";

const project: ProjectRecord = {
  id: "project-1",
  name: "bracket.png",
  fileName: "bracket.png",
  fileType: "image",
  fileBlob: new Blob(["drawing"], { type: "image/png" }),
  mimeType: "image/png",
  updatedAt: 1,
};

const otherCandidate: ScanCandidate = {
  id: "candidate-1",
  sourceCandidateId: "C0012",
  page: 1,
  order: 2,
  state: "other",
  text: "REV B",
  rawText: "REV B",
  preliminaryText: "REV 8",
  confidence: 0.72,
  recognized: true,
  reason: "Title-block text is not a dimension",
  rule: "title_block",
  orientation: "horizontal",
  rotation: 0,
  valueBox: { x: 90, y: 120, width: 40, height: 10 },
  duplicateCount: 1,
  duplicateSourceIds: ["C0012", "C0013"],
  createdAt: 100,
  updatedAt: 200,
};

const box = { x: 10, y: 20, width: 30, height: 12 };
const referenceTables: PageReferenceTable[] = [
  {
    page: 1,
    bbox: box,
    headerBox: box,
    axes: ["X", "Y", "Z"],
    nameHeader: "POINT",
    points: [
      {
        symbol: "A",
        coordinates: [
          { axis: "X", value: "1" },
          { axis: "Z", value: "3" },
        ],
        nameBox: box,
        rowBox: box,
        markers: [{ bbox: box, score: 0.9, margin: 0.2 }],
      },
    ],
  },
];

describe("checksheet creation snapshot", () => {
  it("includes the current document metadata", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Bracket inspection",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation()],
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: {
        partName: "Drive Bracket",
        documentNumber: "DB-1042",
        revisionNumber: "C",
      },
    });

    expect(creation.payload.metadata).toEqual({
      partName: "Drive Bracket",
      documentNumber: "DB-1042",
      revisionNumber: "C",
    });
  });

  it("refuses CAD drawings, which the checksheet service cannot render", () => {
    expect(() =>
      buildChecksheetCreationSnapshot({
        checksheetName: "Layout inspection",
        readingColumns: ["Part 1"],
        annotations: [makeAnnotation()],
        projectId: project.id,
        projectName: "Layout",
        project: { ...project, fileType: "cad", fileName: "layout.dwg" },
        metadata: { partName: "", documentNumber: "", revisionNumber: "" },
      })
    ).toThrow("CAD drawings");
  });

  it("snapshots the per-page drawing rotations", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Rotated bracket",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation()],
      projectId: project.id,
      projectName: "Bracket drawing",
      project: { ...project, pageRotations: { 1: 90, 3: 270 } },
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });

    expect(creation.payload.page_rotations).toEqual({ 1: 90, 3: 270 });
  });

  it("allows a checksheet snapshot with blank metadata", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Blank metadata",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation()],
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: {
        partName: "",
        documentNumber: "",
        revisionNumber: "",
      },
    });

    expect(Object.values(creation.payload.metadata)).toEqual(["", "", ""]);
  });

  it("sends candidates separately from accepted checksheet rows", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Candidate snapshot",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation()],
      scanCandidates: [otherCandidate],
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });

    expect(creation.payload.items).toHaveLength(1);
    expect(creation.payload.scan_candidates).toHaveLength(1);
    expect(creation.payload.scan_candidates[0]).toMatchObject({
      candidate_id: "candidate-1",
      source_candidate_id: "C0012",
      state: "other",
      raw_text: "REV B",
      bbox: otherCandidate.valueBox,
      duplicate_count: 1,
    });
    expect(JSON.stringify(creation.payload.items)).not.toContain("candidate-1");
  });

  it("completes a one-sided tolerance in the exported snapshot", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Tolerance export",
      readingColumns: ["Part 1"],
      annotations: [
        makeAnnotation({ value: "25", range: "+0.1" }),
        makeAnnotation({ id: "embedded", number: 2, value: "R0.3+0.05", range: undefined }),
      ],
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });

    expect(creation.payload.items.map((item) => item.tolerance)).toEqual([
      "+0.1, -0",
      "+0.05, -0",
    ]);
  });

  it("appends reference axes with their geometry and keeps blank axes", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "References",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation({ number: 1 })],
      referenceTables,
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });

    expect(creation.payload.items.slice(1).map((item) => ({
      number: item.balloon_number,
      kind: item.item_kind,
      label: item.label,
      value: item.specification,
      axis: item.reference?.axis,
    }))).toEqual([
      { number: 2, kind: "reference", label: "A_X", value: "1", axis: "X" },
      { number: 3, kind: "reference", label: "A_Y", value: "", axis: "Y" },
      { number: 4, kind: "reference", label: "A_Z", value: "3", axis: "Z" },
    ]);
  });

  it("allows a references-only checksheet", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "References only",
      readingColumns: ["Part 1"],
      annotations: [],
      referenceTables,
      projectId: project.id,
      projectName: "Bracket drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });

    expect(creation.payload.items).toHaveLength(3);
    expect(creation.payload.items[0].balloon_number).toBe(1);
  });

  const dimensionLink = (overrides: Partial<ReferenceLink> = {}): ReferenceLink => ({
    id: "link:c1",
    detectionId: "c1",
    detectionKind: "candidate",
    detectionText: "K±0.5",
    detectionBox: { x: 5, y: 6, width: 30, height: 10 },
    page: 1,
    label: "K",
    columnId: "col3",
    columnLabel: "K",
    cellId: "k01",
    cellBox: { x: 90, y: 0, width: 20, height: 10 },
    rowId: "row0",
    partNumber: "1-968859-3",
    value: "22.6",
    corrected: false,
    tolerance: "±0.5",
    toleranceSource: "drawing",
    method: "exact_label",
    status: "matched",
    reason: "",
    evidence: "",
    ...overrides,
  });

  it("adds a matched letter dimension as a characteristic of the selected part", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Crimp",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation({ number: 1 })],
      dimensionReferences: [
        dimensionLink(),
        dimensionLink({ id: "link:c2", detectionId: "c2", status: "review", value: null }),
      ],
      projectId: project.id,
      projectName: "Crimp drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });
    const items = creation.payload.items;
    expect(items).toHaveLength(2);
    expect(items[1]).toMatchObject({
      annotation_id: "dimension-reference:c1",
      balloon_number: 2,
      item_kind: "balloon",
      reference: null,
      label: "K · 1-968859-3",
      specification: "22.6",
      tolerance: "+0.5, -0.5",
      bbox: { x: 5, y: 6, width: 30, height: 10 },
    });
  });

  it("gives an accepted letter balloon its table value instead of a second row", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Crimp",
      readingColumns: ["Part 1"],
      annotations: [makeAnnotation({ id: "ann-k", number: 4, value: "K±0.5" })],
      dimensionReferences: [dimensionLink({ detectionId: "ann-k", detectionKind: "annotation" })],
      projectId: project.id,
      projectName: "Crimp drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });
    expect(creation.payload.items).toHaveLength(1);
    expect(creation.payload.items[0]).toMatchObject({
      annotation_id: "ann-k",
      specification: "22.6",
      tolerance: "+0.5, -0.5",
      label: "K · 1-968859-3",
    });
  });

  it("allows a checksheet of linked dimensions only", () => {
    const creation = buildChecksheetCreationSnapshot({
      checksheetName: "Crimp",
      readingColumns: ["Part 1"],
      annotations: [],
      dimensionReferences: [dimensionLink()],
      projectId: project.id,
      projectName: "Crimp drawing",
      project,
      metadata: { partName: "", documentNumber: "", revisionNumber: "" },
    });
    expect(creation.payload.items.map((item) => item.balloon_number)).toEqual([1]);
  });
});
