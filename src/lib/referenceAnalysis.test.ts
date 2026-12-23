import { describe, expect, it } from "vitest";
import {
  activeDimensionTable,
  correctCell,
  dismissCandidate,
  effectiveValue,
  mergeReferenceAnalysis,
  normalizePageReferenceAnalyses,
  replacePageAnalysis,
  selectPart,
  setActiveTable,
  setManualLink,
  transformedRegion,
  unresolvedIssues,
} from "@/lib/referenceAnalysis";
import {
  analysis,
  candidate,
  dimensionTable,
  pageRecord,
} from "@/test/referenceAnalysisFixture";

describe("a fresh reading", () => {
  it("activates the table the server selected but asks for the part", () => {
    const record = mergeReferenceAnalysis(undefined, 1, analysis(), "automatic", 5);
    expect(record.review).toMatchObject({
      activeCandidateId: "T1",
      confirmed: false,
      selectedPartRowId: null,
    });
    expect(activeDimensionTable(record)?.candidateId).toBe("T1");
  });

  it("selects the only part of a one-row table", () => {
    const table = dimensionTable({ rows: [dimensionTable().rows[0]] });
    const record = mergeReferenceAnalysis(undefined, 1, analysis({ dimensionTables: [table] }), "automatic");
    expect(record.review.selectedPartNumber).toBe("1-100-1");
  });

  it("needs the inspector when nothing was identified", () => {
    const record = mergeReferenceAnalysis(
      undefined,
      1,
      analysis({ status: "needs_selection", selectedCandidateId: null, dimensionTables: [] }),
      "automatic"
    );
    expect(record.review.activeCandidateId).toBeNull();
    expect(activeDimensionTable(record)).toBeNull();
  });
});

describe("a rescan keeps the inspector's decisions", () => {
  it("by table position and part number, not by id", () => {
    let record = setActiveTable(pageRecord(), "T1", 2);
    record = selectPart(record, "row2", 3);
    record = correctCell(record, "k2", "22.6", 4);
    record = dismissCandidate(record, "T2", "irrelevant", 5);
    // The rescan numbers the tables the other way round.
    const rescan = analysis({
      candidates: [
        candidate({ id: "T1", kind: "title_block", bbox: { x: 500, y: 500, width: 100, height: 40 } }),
        candidate({ id: "T2" }),
      ],
      selectedCandidateId: "T2",
      dimensionTables: [dimensionTable({ candidateId: "T2" })],
    });
    const next = mergeReferenceAnalysis(record, 1, rescan, "automatic", 9);
    expect(next.review).toMatchObject({
      activeCandidateId: "T2",
      confirmed: true,
      selectedPartNumber: "1-200-1",
      irrelevantCandidateIds: ["T1"],
    });
    expect(next.review.corrections.k2.value).toBe("22.6");
  });

  it("drops a correction once the reader returns something else for the cell", () => {
    const record = correctCell(setActiveTable(pageRecord(), "T1"), "k2", "22.6");
    const table = dimensionTable();
    const reread = {
      ...table,
      cells: table.cells.map((cell) => (cell.id === "k2" ? { ...cell, text: "22.6" } : cell)),
    };
    const next = mergeReferenceAnalysis(record, 1, analysis({ dimensionTables: [reread] }), "automatic");
    expect(next.review.corrections).toEqual({});
  });
});

describe("tables the inspector chose", () => {
  it("adds a drawn region as a candidate and makes it the reference table", () => {
    const before = mergeReferenceAnalysis(
      undefined,
      1,
      analysis({ status: "needs_selection", selectedCandidateId: null, dimensionTables: [] }),
      "automatic"
    );
    const drawn = analysis({
      candidates: [candidate({ id: "M1", source: "manual", classifiedBy: "inspector", extraction: "valid" })],
      selectedCandidateId: "M1",
      dimensionTables: [dimensionTable({ candidateId: "M1" })],
    });
    const next = mergeReferenceAnalysis(before, 1, drawn, "region", 7);
    expect(next.analysis.candidates.map((item) => item.id)).toEqual(["T1", "T2", "M1"]);
    expect(next.review).toMatchObject({ activeCandidateId: "M1", confirmed: true });
    expect(next.review.history.at(-1)?.action).toBe("select_table");
    // Drawing again replaces the earlier region rather than piling them up.
    const again = mergeReferenceAnalysis(next, 1, drawn, "region", 8);
    expect(again.analysis.candidates.filter((item) => item.source === "manual")).toHaveLength(1);
    expect(again.analysis.dimensionTables.filter((t) => t.candidateId === "M1")).toHaveLength(1);
  });

  it("keeps manual links and matching corrections when a drawn table replaces the detected one", () => {
    let record = selectPart(setActiveTable(pageRecord(), "T1"), "row2");
    record = setManualLink(record, "det-1", "col3");
    record = correctCell(record, "k2", "22.6");
    const drawn = analysis({
      candidates: [candidate({ id: "M1", source: "manual", classifiedBy: "inspector" })],
      selectedCandidateId: "M1",
      // The drawn region's lattice numbers its K column differently.
      dimensionTables: [
        dimensionTable({
          candidateId: "M1",
          columns: [
            { id: "c1", label: "A", headerCellId: "h1" },
            { id: "c2", label: "D_DR", headerCellId: "h2" },
            { id: "c9", label: "K", headerCellId: "h3" },
          ],
        }),
      ],
    });
    const next = mergeReferenceAnalysis(record, 1, drawn, "region");
    expect(next.review.manualLinks["det-1"].columnId).toBe("c9");
    expect(next.review.corrections.k2.value).toBe("22.6");
    expect(next.review.selectedPartNumber).toBe("1-200-1");
  });

  it("reads a picked candidate into the page without losing the others", () => {
    const before = pageRecord({
      analysis: analysis({ selectedCandidateId: null, dimensionTables: [] }),
    });
    const picked = analysis({
      candidates: [candidate({ id: "T2", classifiedBy: "geometry", extraction: "valid" })],
      selectedCandidateId: "T2",
      dimensionTables: [dimensionTable({ candidateId: "T2" })],
    });
    const next = mergeReferenceAnalysis(before, 1, picked, "candidate");
    expect(next.analysis.candidates.map((item) => [item.id, item.classifiedBy])).toEqual([
      ["T1", "vlm"],
      ["T2", "geometry"],
    ]);
    expect(next.review.activeCandidateId).toBe("T2");
  });

  it("rejecting the active table clears what depended on it", () => {
    let record = selectPart(setActiveTable(pageRecord(), "T1"), "row0");
    record = dismissCandidate(record, "T1", "reject");
    expect(record.review).toMatchObject({
      activeCandidateId: null,
      selectedPartRowId: null,
      rejectedCandidateIds: ["T1"],
    });
  });
});

describe("values and validation", () => {
  it("applies a correction and keeps the original for audit", () => {
    const record = correctCell(pageRecord(), "k2", "22,6");
    const entry = dimensionTable().values.find((value) => value.cellId === "k2")!;
    expect(effectiveValue(entry, record.review)).toEqual({
      value: "22.6",
      status: "ok",
      corrected: true,
      original: "2.6",
    });
    // Typing the reader's own text back restores it.
    const restored = correctCell(record, "k2", "2.6");
    expect(restored.review.corrections).toEqual({});
    expect(restored.review.history.map((event) => event.action)).toEqual([
      "correct_cell",
      "revert_cell",
    ]);
  });

  it("an error stays unresolved until its value is fixed", () => {
    const table = dimensionTable();
    expect(unresolvedIssues(table, pageRecord().review)).toHaveLength(1);
    expect(unresolvedIssues(table, correctCell(pageRecord(), "k2", "22.6").review)).toHaveLength(0);
  });

  it("keeps one record per page", () => {
    const records = replacePageAnalysis([pageRecord(), pageRecord({ page: 2 })], pageRecord({ page: 1, updatedAt: 9 }));
    expect(records.map((record) => [record.page, record.updatedAt])).toEqual([
      [1, 9],
      [2, 1],
    ]);
    expect(normalizePageReferenceAnalyses([{ page: 0 } as never, pageRecord()])).toHaveLength(1);
  });
});

describe("drawn region geometry", () => {
  it("is the node's base coordinates times its resize, whatever the zoom", () => {
    // Konva reports positions in the stage's unzoomed coordinates.
    expect(
      transformedRegion({ x: 100, y: 50, width: 200, height: 80, scaleX: 1.5, scaleY: 0.5 })
    ).toEqual({ x: 100, y: 50, width: 300, height: 40 });
  });

  it("handles a resize dragged past the opposite edge", () => {
    expect(
      transformedRegion({ x: 300, y: 200, width: 100, height: 50, scaleX: -1, scaleY: -2 })
    ).toEqual({ x: 200, y: 100, width: 100, height: 100 });
  });

  it("never collapses below the minimum", () => {
    expect(transformedRegion({ x: 0, y: 0, width: 10, height: 10, scaleX: 0.1, scaleY: 0.1 }, 8)).toMatchObject({
      width: 8,
      height: 8,
    });
  });
});
