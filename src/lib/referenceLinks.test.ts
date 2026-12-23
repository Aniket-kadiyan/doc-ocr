import { describe, expect, it } from "vitest";
import {
  correctCell,
  selectPart,
  setGeneralTolerance,
  setManualLink,
} from "@/lib/referenceAnalysis";
import {
  allReferenceLinks,
  checksheetTolerance,
  columnCellBoxes,
  foundLabelCandidates,
  LABEL_SEARCH_RULE,
  linkDetections,
  parseDimensionLabel,
  referenceDetections,
  type ReferenceDetection,
} from "@/lib/referenceLinks";
import type { FoundLabel } from "@/types/referencePoint";
import { makeAnnotation } from "@/test/annotationFixture";
import { dimensionTable, pageRecord } from "@/test/referenceAnalysisFixture";
import type { ScanCandidate } from "@/types/scanCandidate";

const detection = (id: string, text: string): ReferenceDetection => ({
  id,
  kind: "candidate",
  text,
  bbox: { x: 300, y: 300, width: 40, height: 12 },
  page: 1,
});

function link(text: string, part: string | null = "row0", extra: ReferenceDetection[] = []) {
  const record = selectPart(pageRecord(), part);
  return linkDetections({
    table: dimensionTable(),
    review: record.review,
    detections: [detection("d1", text), ...extra],
  });
}

describe("dimension label parsing", () => {
  it.each([
    ["K±0.5", "K", "±0.5", false],
    ["K ± 0.5", "K", "±0.5", false],
    ["K +/- 0.5", "K", "±0.5", false],
    ["A+0.1/-0.2", "A", "+0.1/-0.2", false],
    ["D_DR±0.05", "D_DR", "±0.05", false],
    ["H", "H", null, true],
    ["a±0.2", "a", "±0.2", false],
    ["D1", "D1", null, true],
    ["L2±0.25", "L2", "±0.25", false],
  ])("reads %s", (text, label, tolerance, bare) => {
    expect(parseDimensionLabel(text)).toMatchObject({ label, tolerance, bare });
  });

  it.each(["4.2±0.3", "REV", "SECTION B-B", "Ø12", "KK±0.5", ""])(
    "does not take %s for a label",
    (text) => {
      expect(parseDimensionLabel(text)).toBeNull();
    }
  );
});

describe("linking drawing labels to the table", () => {
  it("takes K's value from the selected part's cell and the tolerance from the view", () => {
    const [match] = link("K±0.5").links;
    expect(match).toMatchObject({
      label: "K",
      columnLabel: "K",
      partNumber: "1-100-1",
      value: "21.0",
      cellId: "k01",
      tolerance: "±0.5",
      toleranceSource: "drawing",
      method: "exact_label",
      status: "matched",
    });
    expect(match.cellBox).toEqual({ x: 90, y: 0, width: 20, height: 10 });
  });

  it("matches a subscript label however the drawing writes it", () => {
    const [match] = link("D_DR±0.05").links;
    expect(match).toMatchObject({ columnLabel: "D_DR", value: "2.0", status: "matched" });
  });

  it("follows a part-number change without mixing rows", () => {
    const record = pageRecord();
    const first = linkDetections({
      table: dimensionTable(),
      review: selectPart(record, "row1").review,
      detections: [detection("d1", "A±0.3")],
    }).links[0];
    const second = linkDetections({
      table: dimensionTable(),
      review: selectPart(record, "row2").review,
      detections: [detection("d1", "A±0.3")],
    }).links[0];
    expect([first.value, first.partNumber]).toEqual(["4.0", "1-100-2"]);
    expect([second.value, second.partNumber, second.cellId]).toEqual([
      "4.5",
      "1-200-1",
      "a2",
    ]);
  });

  it("asks for the part number before linking values", () => {
    const result = link("K±0.5", null);
    expect(result.links[0]).toMatchObject({ status: "review", value: null, columnLabel: "K" });
    expect(result.unresolved.map((item) => item.kind)).toContain("no_part");
  });

  it("reports a label the table has no column for", () => {
    const result = link("C±0.2");
    expect(result.links[0]).toMatchObject({ status: "unmatched", columnId: null });
    expect(result.unresolved[0]).toMatchObject({ kind: "missing_column" });
  });

  it("never verifies a value the table does not give", () => {
    const missing = link("K±0.5", "row2");
    expect(missing.links[0]).toMatchObject({ status: "review", value: null });
    expect(missing.unresolved[0].kind).toBe("missing_value");
    const blank = link("D_DR±0.05", "row2");
    expect(blank.links[0].reason).toContain("no D_DR for 1-200-1");
  });

  it("uses the inspector's correction, and says so", () => {
    const record = correctCell(selectPart(pageRecord(), "row2"), "k2", "22.6");
    const [match] = linkDetections({
      table: dimensionTable(),
      review: record.review,
      detections: [detection("d1", "K±0.5")],
    }).links;
    expect(match).toMatchObject({ value: "22.6", corrected: true, status: "matched" });
    expect(record.review.corrections.k2.original).toBe("2.6");
  });

  it("holds a bare letter for review and ignores one with no column", () => {
    const result = link("H", "row0", [detection("d2", "K")]);
    expect(result.links.map((item) => item.label)).toEqual(["K"]);
    expect(result.links[0]).toMatchObject({ method: "bare_letter", status: "review", value: "21.0" });
  });

  it("falls back to the title-block tolerance only when the view prints none", () => {
    const record = setGeneralTolerance(selectPart(pageRecord(), "row0"), "±0.2");
    const result = linkDetections({
      table: dimensionTable(),
      review: setManualLink(record, "d1", "col1").review,
      detections: [detection("d1", "something"), detection("d2", "K±0.5")],
    });
    const byId = Object.fromEntries(result.links.map((item) => [item.detectionId, item]));
    expect(byId.d1).toMatchObject({ method: "manual", tolerance: "±0.2", toleranceSource: "title_block", value: "4.0" });
    expect(byId.d2).toMatchObject({ tolerance: "±0.5", toleranceSource: "drawing" });
  });

  it("takes the tolerance a one-dimension-per-row table prints beside the value", () => {
    const table = dimensionTable({
      columns: [{ id: "col3", label: "D1", headerCellId: "h3" }],
      rows: [{ id: "row0", partNumber: "Value", rawText: "Value", cellId: "p0" }],
      values: [
        { rowId: "row0", columnId: "col3", cellId: "k01", text: "218.90", value: "218.90", status: "ok", tolerance: "±0.25" },
      ],
    });
    const review = setGeneralTolerance(selectPart(pageRecord(), "row0"), "±0.5").review;
    const linked = (text: string) =>
      linkDetections({ table, review, detections: [detection("d1", text)] }).links[0];
    expect(linked("D1")).toMatchObject({ value: "218.90", tolerance: "±0.25", toleranceSource: "table" });
    // One printed in the view still outranks the table's.
    expect(linked("D1±0.1")).toMatchObject({ tolerance: "±0.1", toleranceSource: "drawing" });
  });

  it("does not invent a tolerance", () => {
    const record = selectPart(pageRecord(), "row0");
    const [manual] = linkDetections({
      table: dimensionTable(),
      review: setManualLink(record, "d1", "col3").review,
      detections: [detection("d1", "unlabelled")],
    }).links;
    expect(manual).toMatchObject({ tolerance: null, toleranceSource: "none", status: "review" });
    expect(manual.reason).toContain("general tolerance");
  });

  it("flags one label printed with two tolerances", () => {
    const result = link("K±0.5", "row0", [detection("d2", "K±0.3")]);
    expect(result.links.every((item) => item.status === "review")).toBe(true);
    expect(result.unresolved.map((item) => item.kind)).toContain("conflict");
  });

  it("refuses to choose between two columns of the same label", () => {
    const table = dimensionTable({
      columns: [
        { id: "col1", label: "A", headerCellId: "h1" },
        { id: "col9", label: "A", headerCellId: "h9" },
      ],
    });
    const result = linkDetections({
      table,
      review: selectPart(pageRecord({}), "row0").review,
      detections: [detection("d1", "A±0.3")],
    });
    expect(result.links[0].status).toBe("review");
    expect(result.unresolved[0].kind).toBe("ambiguous");
  });
});

describe("detections and check-sheet values", () => {
  it("reads the page's balloons and live scan candidates", () => {
    const candidate = {
      id: "c1",
      page: 1,
      state: "review",
      text: "K±0.5",
      valueBox: { x: 1, y: 2, width: 3, height: 4 },
    } as ScanCandidate;
    const ignored = { ...candidate, id: "c2", state: "ignored" } as ScanCandidate;
    const elsewhere = { ...candidate, id: "c3", page: 2 } as ScanCandidate;
    const detections = referenceDetections(
      [makeAnnotation({ id: "a1", page: 1, value: "A±0.3" })],
      [candidate, ignored, elsewhere],
      1
    );
    expect(detections.map((item) => [item.id, item.kind])).toEqual([
      ["a1", "annotation"],
      ["c1", "candidate"],
    ]);
  });

  it("links every page with an active table", () => {
    const record = selectPart(pageRecord(), "row0");
    const links = allReferenceLinks(
      [record, { ...pageRecord({ page: 2 }), review: { ...record.review, activeCandidateId: null } }],
      [makeAnnotation({ id: "a1", page: 1, value: "K±0.5", bbox: { x: 400, y: 400, width: 30, height: 10 } })],
      []
    );
    expect(links.map((item) => [item.page, item.value])).toEqual([[1, "21.0"]]);
  });

  it("writes tolerances the way check sheets read them", () => {
    expect(checksheetTolerance("±0.5")).toBe("+0.5, -0.5");
    expect(checksheetTolerance("+0.1/-0.2")).toBe("+0.1, -0.2");
    expect(checksheetTolerance(null)).toBe("");
  });
});

const found = (text: string, label: string, tolerance: string | null): FoundLabel => ({
  id: "found:0",
  text,
  reading: text,
  label,
  tolerance,
  // Covers the detection fixture's box at (300, 300).
  box: { x: 290, y: 298, width: 56, height: 16 },
  angle: 0,
  evidence: "On a dimension line (horizontal line 7 px below)",
});

function linkWithFound(text: string, label: FoundLabel) {
  const record = selectPart(pageRecord(), "row0");
  return linkDetections({
    table: dimensionTable(),
    review: record.review,
    detections: [detection("d1", text)],
    foundLabels: [label],
  });
}

describe("labels found from the table's headings", () => {
  it("gives a tolerance whose letter the scan lost back its letter", () => {
    const result = linkWithFound("±0.3", found("A±0.3", "A", "±0.3"));
    expect(result.links).toHaveLength(1);
    expect(result.links[0]).toMatchObject({
      columnLabel: "A",
      value: "4.0",
      tolerance: "±0.3",
      method: "label_search",
      status: "review",
    });
    expect(result.unresolved.some((entry) => entry.kind === "label_lost")).toBe(false);
  });

  it("takes the label search's reading over a scan that read another letter", () => {
    const [match] = linkWithFound("D", found("K±0.5", "K", "±0.5")).links;
    expect(match).toMatchObject({ columnLabel: "K", value: "21.0", method: "label_search" });
    expect(match.reason).toContain('where the scan read "D"');
  });

  it("leaves a label the scan read the same way alone", () => {
    const [match] = linkWithFound("K±0.5", found("K±0.5", "K", "±0.5")).links;
    expect(match).toMatchObject({ method: "exact_label", status: "matched" });
  });

  it("adds only labels nothing on the page covers, as review candidates", () => {
    const covered = found("A±0.3", "A", "±0.3");
    const alone: FoundLabel = { ...found("K±0.5", "K", "±0.5"), id: "found:1", box: { x: 600, y: 80, width: 50, height: 14 } };
    const added = foundLabelCandidates({
      foundLabels: [covered, alone],
      occupied: [{ x: 300, y: 300, width: 40, height: 12 }],
      page: 1,
      idPrefix: "p:1:label:7",
      firstOrder: 4,
      now: 1,
    });
    expect(added).toHaveLength(1);
    expect(added[0]).toMatchObject({
      id: "p:1:label:7:found:1",
      state: "review",
      text: "K±0.5",
      rule: LABEL_SEARCH_RULE,
      order: 4,
      valueBox: alone.box,
    });
    // The linker reads it, and holds it for the inspector.
    const detections = referenceDetections([], added, 1);
    const [match] = linkDetections({
      table: dimensionTable(),
      review: selectPart(pageRecord(), "row0").review,
      detections,
    }).links;
    expect(match).toMatchObject({ columnLabel: "K", method: "label_search", status: "review" });
  });

  it("lists every cell of a column once, merged cells included", () => {
    expect(columnCellBoxes(dimensionTable(), "col1")).toEqual([
      { x: 30, y: 0, width: 20, height: 10 },
      { x: 30, y: 20, width: 20, height: 10 },
    ]);
  });
});
