import { describe, expect, it } from "vitest";
import {
  ignoreScanCandidate,
  isNotAValue,
  mergeScanCandidates,
  normalizeReviewCandidateNumbers,
  restoreScanCandidate,
  withoutBlankBoxes,
} from "@/lib/scanCandidateLifecycle";
import { makeAnnotation } from "@/test/annotationFixture";
import type { ScanCandidate } from "@/types/scanCandidate";

const candidate = (
  id: string,
  x: number,
  state: ScanCandidate["state"] = "other"
): ScanCandidate => ({
  id,
  sourceCandidateId: id,
  page: 1,
  order: x,
  state,
  text: id,
  rawText: id,
  confidence: 0.5,
  recognized: true,
  reason: "filtered",
  orientation: "horizontal",
  rotation: 0,
  valueBox: { x, y: 10, width: 30, height: 12 },
  createdAt: 1,
  updatedAt: 1,
});

describe("durable scan candidate lifecycle", () => {
  it("restores an ignored candidate with no saved state into review", () => {
    const ignored = { ...candidate("old", 10, "ignored"), restoreState: undefined };
    expect(restoreScanCandidate([ignored], "old")[0].state).toBe("review");
  });

  it("merges a rescan into the existing record with an audit count", () => {
    const result = mergeScanCandidates({
      existing: [candidate("first", 10, "review")],
      incoming: [candidate("second", 11, "other")],
      acceptedAnnotations: [],
    });

    expect(result.candidates).toHaveLength(1);
    expect(result.candidates[0]).toMatchObject({
      id: "first",
      state: "review",
      reviewNumber: 1,
      duplicateCount: 1,
      duplicateSourceIds: ["first", "second"],
    });
    expect(result.mergedDuplicates).toBe(1);
  });

  it("keeps an ignored decision across a geometry-equivalent rescan", () => {
    const ignored = ignoreScanCandidate(
      [candidate("first", 10, "review")],
      "first"
    );
    const result = mergeScanCandidates({
      existing: ignored,
      incoming: [candidate("second", 11, "review")],
      acceptedAnnotations: [],
    });

    expect(result.candidates[0].state).toBe("ignored");
    expect(restoreScanCandidate(result.candidates, "first")[0].state).toBe(
      "review"
    );
  });

  it("removes candidates represented by an accepted balloon", () => {
    const result = mergeScanCandidates({
      existing: [candidate("old", 10)],
      incoming: [candidate("new", 11)],
      acceptedAnnotations: [
        makeAnnotation({ bbox: { x: 10, y: 10, width: 30, height: 12 } }),
      ],
    });

    expect(result.candidates).toEqual([]);
    expect(result.skippedAccepted).toBe(2);
  });

  it("numbers review candidates independently and preserves existing numbers", () => {
    const normalized = normalizeReviewCandidateNumbers([
      candidate("other", 5, "other"),
      { ...candidate("second", 20, "review"), reviewNumber: 4 },
      candidate("first", 10, "review"),
    ]);

    expect(normalized.find((item) => item.id === "other")?.reviewNumber).toBeUndefined();
    expect(normalized.find((item) => item.id === "first")?.reviewNumber).toBe(1);
    expect(normalized.find((item) => item.id === "second")?.reviewNumber).toBe(4);
  });

  it("keeps a review number while ignored and after restoration", () => {
    const [numbered] = normalizeReviewCandidateNumbers([
      candidate("review", 10, "review"),
    ]);
    const ignored = ignoreScanCandidate([numbered], "review");

    expect(ignored[0]).toMatchObject({
      state: "ignored",
      restoreState: "review",
      reviewNumber: 1,
    });
    expect(restoreScanCandidate(ignored, "review")[0]).toMatchObject({
      state: "review",
      reviewNumber: 1,
    });
  });
});

describe("withoutBlankBoxes", () => {
  it("drops only boxes with nothing in them to review", () => {
    const blank = { ...candidate("blank", 1), rule: "nothing_printed" };
    const letter = { ...candidate("C", 2), rule: "no_numeric_component" };
    const table = { ...candidate("table", 3), rule: "table_region" };
    const revealed = { ...candidate("revealed", 4), rule: "unsure_revealed" };

    expect(
      withoutBlankBoxes([blank, letter, table, revealed], (item) => item.rule).map(
        (item) => item.id
      )
    ).toEqual(["C", "table"]);
  });
});

describe("isNotAValue", () => {
  const read = (text: string, rule: string, confidence = 0.9) =>
    isNotAValue({ text, rule, confidence });

  it.each([
    ["B", "no_numeric_component"],
    ["C-C", "no_numeric_component"],
    ["NO BURRS バリなきこと", "no_numeric_component"],
    ["重量 WEIGHT", "table_region"],
    ["F(2:1)", "invalid_engineering_value"],
  ])("sets %s aside", (text, rule) => {
    expect(read(text, rule)).toBe(true);
  });

  it.each([
    // Real dimensions a table mask or a note rule covered.
    ["Ø45", "table_region"],
    ["10", "table_region"],
    ["ØC", "table_region"],
    ["0.40(NOTE-7) (TYP)", "note_information"],
    // A radius that lost its number, and a box that was not read.
    ["R*", "no_numeric_component"],
    ["", "no_numeric_component"],
    // A label the reference-table search found.
    ["B", "label_search"],
  ])("keeps %s in review", (text, rule) => {
    expect(read(text, rule)).toBe(false);
  });

  it("keeps an unsure read in review", () => {
    expect(read("市局", "no_numeric_component", 0.47)).toBe(false);
  });
});
