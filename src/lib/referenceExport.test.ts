import { describe, expect, it } from "vitest";
import {
  buildInspectionSheet,
  buildProjectBundle,
  parseProjectBundle,
  REFERENCE_ANALYSIS_SCHEMA_VERSION,
} from "@/lib/project";
import {
  correctCell,
  mergeReferenceAnalysis,
  remapDetectionIds,
  selectPart,
  setGeneralTolerance,
  setManualLink,
} from "@/lib/referenceAnalysis";
import {
  letterDetectionsToJudge,
  linkDetections,
  withDimensionReferences,
  type ReferenceDetection,
} from "@/lib/referenceLinks";
import { makeAnnotation } from "@/test/annotationFixture";
import { analysis, dimensionTable, pageRecord } from "@/test/referenceAnalysisFixture";
import type { LetterEvidence } from "@/types/referencePoint";

const source = {
  fileName: "drawing.png",
  mimeType: "image/png",
  fileType: "image" as const,
  dataUrl: "data:image/png;base64,AA==",
};

const detection = (id: string, text: string, kind: ReferenceDetection["kind"] = "candidate"): ReferenceDetection => ({
  id,
  kind,
  text,
  bbox: { x: 300, y: 300, width: 20, height: 10 },
  page: 1,
});

const evidence = (id: string, verdict: LetterEvidence["verdict"]): LetterEvidence => ({
  id,
  letter: "K",
  verdict,
  evidence: verdict === "dimension_line" ? "On a dimension line (horizontal line +8 px below)" : "No dimension line",
  glyphBox: null,
});

describe("bare letters judged by geometry", () => {
  const review = selectPart(pageRecord(), "row0").review;

  it("links a lone letter on its dimension line once it has a tolerance", () => {
    const untoleranced = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "K")],
      letterEvidence: [evidence("d1", "dimension_line")],
    }).links[0];
    expect(untoleranced).toMatchObject({ method: "bare_letter", status: "review", value: "21.0", tolerance: null });
    expect(untoleranced.reason).toContain("dimension line");
    expect(untoleranced.reason).toContain("general tolerance");
    const withGeneral = linkDetections({
      table: dimensionTable(),
      review: setGeneralTolerance(selectPart(pageRecord(), "row0"), "±0.2").review,
      detections: [detection("d1", "K")],
      letterEvidence: [evidence("d1", "dimension_line")],
    }).links[0];
    expect(withGeneral).toMatchObject({ status: "matched", tolerance: "±0.2", toleranceSource: "title_block" });
  });

  it("sets section letters and fragments aside instead of linking them", () => {
    const result = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "A"), detection("d2", "K")],
      letterEvidence: [evidence("d1", "section_marker"), evidence("d2", "not_a_letter")],
    });
    expect(result.links).toEqual([]);
    expect(result.setAside.map((item) => [item.text, item.verdict])).toEqual([
      ["A", "section_marker"],
      ["K", "not_a_letter"],
    ]);
  });

  it("keeps a letter nothing settled in review, and the inspector can confirm it", () => {
    const first = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "K")],
      letterEvidence: [evidence("d1", "no_dimension_line")],
    }).links[0];
    expect(first.status).toBe("review");
    const confirmed = linkDetections({
      table: dimensionTable(),
      review: setGeneralTolerance(
        setManualLink(selectPart(pageRecord(), "row0"), "d1", "col3"),
        "±0.2"
      ).review,
      detections: [detection("d1", "K")],
      letterEvidence: [evidence("d1", "no_dimension_line")],
    }).links[0];
    expect(confirmed).toMatchObject({ method: "manual", status: "matched" });
  });

  it("suggests a subscript the reader ran together but never verifies it", () => {
    const { links } = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "DOR"), detection("d2", "Diso"), detection("d3", "REV")],
    });
    expect(links.map((link) => [link.detectionText, link.columnLabel, link.status, link.method])).toEqual([
      ["DOR", "D_DR", "review", "subscript_reading"],
    ]);
  });

  it("a tolerance printed without its letter keeps that tolerance when linked by hand", () => {
    const [link] = linkDetections({
      table: dimensionTable(),
      review: setManualLink(selectPart(pageRecord(), "row0"), "d1", "col1").review,
      detections: [detection("d1", "±0.3", "annotation")],
    }).links;
    expect(link).toMatchObject({ value: "4.0", tolerance: "±0.3", toleranceSource: "drawing", status: "matched" });
    const [balloon] = withDimensionReferences(
      [makeAnnotation({ id: "d1", number: 2, value: "±0.3", label: "Toleranced Dimension" })],
      [link]
    );
    expect([balloon.label, balloon.value, balloon.range]).toEqual(["A · 1-100-1", "4.0", "+0.3, -0.3"]);
  });

  it("never takes part of a longer reading for a lone letter", () => {
    const { links } = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "K")],
      letterEvidence: [{ ...evidence("d1", "dimension_line"), verdict: "several_characters", evidence: "The box holds 5 characters; the reading may be incomplete" }],
    });
    expect(links[0]).toMatchObject({ status: "review", value: "21.0" });
    expect(links[0].reason).toContain("5 characters");
  });

  it("flags a tolerance whose letter was lost and two labels read as one", () => {
    const result = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("d1", "±0.3", "annotation"), detection("d2", "AK"), detection("d3", "SS"), detection("d4", "4.2±0.3")],
    });
    expect(result.links).toEqual([]);
    expect(result.unresolved.map((item) => [item.kind, item.detectionIds])).toEqual([
      ["label_lost", ["d1"]],
      ["merged_labels", ["d2"]],
    ]);
  });

  it("suggests a subscript one character off, and nothing two off", () => {
    const table = dimensionTable({
      columns: [
        { id: "col1", label: "A", headerCellId: "h1" },
        { id: "col2", label: "D_ISO", headerCellId: "h2" },
      ],
    });
    const { links } = linkDetections({
      table,
      review,
      detections: [detection("d1", "Dise"), detection("d2", "DST0")],
    });
    expect(links.map((link) => [link.detectionText, link.columnLabel, link.status])).toEqual([["Dise", "D_ISO", "review"]]);
  });

  it("ignores letters and values inside the sheet's tables", () => {
    const inside = { ...detection("d1", "A"), bbox: { x: 50, y: 40, width: 8, height: 8 } };
    const titleBlock = { ...detection("d2", "K±0.5"), bbox: { x: 905, y: 905, width: 10, height: 5 } };
    const { links } = linkDetections({
      table: dimensionTable(),
      review,
      detections: [inside, titleBlock, detection("d3", "K±0.5")],
      tableRegions: [{ x: 900, y: 900, width: 100, height: 50 }],
    });
    expect(links.map((link) => link.detectionId)).toEqual(["d3"]);
  });

  it("sends only letters, toleranced labels and section titles to be judged", () => {
    const sent = letterDetectionsToJudge([
      detection("a", "H"),
      detection("b", "K±0.5"),
      detection("c", "B-B"),
      detection("d", "4.2±0.3"),
      detection("e", "LASER WELDED"),
    ]);
    expect(sent.map((item) => item.id)).toEqual(["a", "b", "c"]);
  });
});

describe("linked values in exports", () => {
  const review = selectPart(pageRecord(), "row0").review;

  it("updates a linked balloon in place and adds a candidate label as a row", () => {
    const annotations = [
      makeAnnotation({ id: "ann-1", number: 1, value: "4.2", page: 1 }),
      makeAnnotation({ id: "ann-k", number: 2, value: "K±0.5", page: 1, label: "" }),
    ];
    const { links } = linkDetections({
      table: dimensionTable(),
      review,
      detections: [detection("ann-k", "K±0.5", "annotation"), detection("cand-a", "A±0.3"), detection("cand-x", "C±0.2")],
    });
    const out = withDimensionReferences(annotations, links);
    expect(out.map((a) => [a.id, a.number, a.value, a.range, a.label])).toEqual([
      ["ann-1", 1, "4.2", "0", ""],
      ["ann-k", 2, "21.0", "+0.5, -0.5", "K · 1-100-1"],
      ["dimension-reference:cand-a", 3, "4.0", "+0.3, -0.3", "A · 1-100-1"],
    ]);
    const sheet = buildInspectionSheet(out);
    expect(sheet.rows.slice(0, 3).map((row) => row.slice(0, 4))).toEqual([
      ["1", "", "4.2", "0"],
      ["2", "K · 1-100-1", "21.0", "+0.5, -0.5"],
      ["3", "A · 1-100-1", "4.0", "+0.3, -0.3"],
    ]);
  });

  it("follows the selected part and the inspector's corrections", () => {
    const record = correctCell(selectPart(pageRecord(), "row2"), "k2", "22.6");
    const { links } = linkDetections({
      table: dimensionTable(),
      review: record.review,
      detections: [detection("cand-k", "K±0.5")],
    });
    const [row] = withDimensionReferences([], links);
    expect([row.value, row.label]).toEqual(["22.6", "K · 1-200-1"]);
  });

  it("leaves everything unresolved out", () => {
    const { links } = linkDetections({
      table: dimensionTable(),
      review: pageRecord().review, // no part selected
      detections: [detection("cand-k", "K±0.5")],
    });
    expect(withDimensionReferences([], links)).toEqual([]);
  });
});

describe("project files", () => {
  it("round-trips the analysis and every inspector decision", () => {
    let record = mergeReferenceAnalysis(undefined, 1, analysis(), "automatic", 1);
    record = selectPart(record, "row2", 2);
    record = correctCell(record, "k2", "22.6", 3);
    record = setManualLink(record, "cand-1", "col1", 4);
    const drawn = analysis({
      candidates: [
        {
          ...analysis().candidates[0],
          id: "M1",
          source: "manual",
          bbox: { x: 5, y: 6, width: 70, height: 80 },
          classifiedBy: "inspector",
        },
      ],
      selectedCandidateId: "M1",
      dimensionTables: [dimensionTable({ candidateId: "M1" })],
    });
    record = mergeReferenceAnalysis(record, 1, drawn, "region", 5);
    record = selectPart(record, "row2", 6);
    const serialized = buildProjectBundle({
      projectName: "Crimp",
      source,
      annotations: [],
      referenceAnalyses: [record],
      savedAt: 7,
    });
    const parsed = parseProjectBundle(serialized);
    expect(parsed.version).toBe(7);
    expect(parsed.referenceAnalysis?.schemaVersion).toBe(REFERENCE_ANALYSIS_SCHEMA_VERSION);
    const [restored] = parsed.referenceAnalysis!.pages;
    expect(restored).toEqual(record);
    expect(restored.analysis.candidates.find((c) => c.id === "M1")?.bbox).toEqual({ x: 5, y: 6, width: 70, height: 80 });
    expect(restored.review.selectedPartNumber).toBe("1-200-1");
    expect(restored.review.history.length).toBeGreaterThan(0);
  });

  it("opens older files, and files from a newer analysis format, without it", () => {
    const older = JSON.stringify({ format: "doc-ocr-box.project", version: 6, projectName: "Old", savedAt: 1, source, annotations: [] });
    expect(parseProjectBundle(older).referenceAnalysis?.pages).toEqual([]);
    const newer = JSON.stringify({
      format: "doc-ocr-box.project",
      version: 9,
      projectName: "New",
      savedAt: 1,
      source,
      annotations: [],
      referenceAnalysis: { schemaVersion: 99, pages: [pageRecord()] },
    });
    expect(parseProjectBundle(newer).referenceAnalysis?.pages).toEqual([]);
  });

  it("keeps manual links attached when imported candidates are renamed", () => {
    const record = setManualLink(pageRecord(), "old-id", "col1");
    const [moved] = remapDetectionIds([record], new Map([["old-id", "new-id"]]));
    expect(Object.keys(moved.review.manualLinks)).toEqual(["new-id"]);
    expect(moved.review.manualLinks["new-id"].detectionId).toBe("new-id");
  });
});
