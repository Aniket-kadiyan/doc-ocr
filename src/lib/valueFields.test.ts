import { afterEach, describe, expect, it } from "vitest";
import {
  checksheetNumericRange,
  parseChecksheetReading,
} from "@/lib/checksheetRange";
import { findMalformedToleranceAnnotations } from "@/lib/export";
import { toleranceForExport } from "@/lib/project";
import { setEuropeanDecimalsEnabled } from "@/lib/scanSettings";
import { annotationsFromRegions } from "@/lib/scanAnnotations";
import type { SegmentRegion } from "@/lib/paddleOcrClient";
import { makeAnnotation } from "@/test/annotationFixture";
import {
  deriveRange,
  limitValues,
  singleDeviationRange,
  stackedDeviationRange,
} from "@/lib/valueFields";

describe("deriveRange", () => {
  it("defaults a plain numeric value to zero tolerance", () => {
    expect(deriveRange("0.02")).toBe("0");
    expect(deriveRange("R25")).toBe("0");
  });

  it("normalizes decimal and asymmetric tolerances", () => {
    expect(deriveRange("58.21±0.05")).toBe("+0.05, -0.05");
    expect(deriveRange("25 +0.1 -0.2")).toBe("+0.1, -0.2");
  });

  it("converts complete angular tolerances to decimal degrees", () => {
    expect(deriveRange("90°±0°30′")).toBe("+0.5, -0.5");
    expect(deriveRange("90°±0°30′15″")).toBe(
      "+0.504167, -0.504167"
    );
  });

  it("reads minutes whose mark the text layer dropped", () => {
    expect(deriveRange("60°±0°30")).toBe("+0.5, -0.5");
  });

  it("ignores counts, notes, dual units and thread classes", () => {
    expect(deriveRange("M54×1.5-6H")).toBe("0");
    expect(deriveRange("4X M5-6H")).toBe("0");
    expect(deriveRange("2-Ø6")).toBe("0");
    expect(deriveRange("10±0.1 (2X)")).toBe("+0.1, -0.1");
    expect(deriveRange("3.2 ±0.1 2PLCS")).toBe("+0.1, -0.1");
    expect(deriveRange("14.99±0.1[.590]")).toBe("+0.1, -0.1");
    expect(deriveRange("Ø10 H7 (+0.015/0)")).toBe("+0.015, -0");
  });

  it("leaves incomplete or malformed tolerance intent empty", () => {
    expect(deriveRange("25 ±")).toBe("");
    expect(deriveRange("25 +0.1 +0.2")).toBe("");
  });
});

describe("stackedDeviationRange", () => {
  it("reads an upper/lower pair after the nominal", () => {
    expect(stackedDeviationRange("Ø8+0.2/0")).toBe("+0.2, -0");
    expect(stackedDeviationRange("21+1/-0.5")).toBe("+1, -0.5");
    expect(stackedDeviationRange("Ø8+0.2/0.2")).toBe("+0.2, -0.2");
  });

  it("reads both deviations on one side of the nominal", () => {
    expect(stackedDeviationRange("Ø100 -0.012/-0.034")).toBe("-0.012, -0.034");
    expect(stackedDeviationRange("Ø100-0.012-0.034")).toBe("-0.012, -0.034");
    expect(stackedDeviationRange("Ø8+0.2/+0.1")).toBe("+0.2, +0.1");
    expect(stackedDeviationRange("Ø25.34 0 -0.02")).toBe("+0, -0.02");
  });

  it("does not reinterpret fractions or unsupported pairs", () => {
    expect(stackedDeviationRange("1/1")).toBe("");
    expect(stackedDeviationRange("1 3/8")).toBe("");
    expect(stackedDeviationRange("Ø8-0.2/-0.1")).toBe("");
    expect(stackedDeviationRange("Ø8+0.1/+0.2")).toBe("");
    expect(stackedDeviationRange("10 25")).toBe("");
  });
});

describe("limitValues", () => {
  it("reads a maximum written over its minimum", () => {
    expect(limitValues("Ø.501/.498")).toEqual({ max: "0.501", min: "0.498" });
    expect(limitValues("66.16/65.41")).toEqual({ max: "66.16", min: "65.41" });
    expect(limitValues("Ø.501/.498(AS HEADED,")).toEqual({ max: "0.501", min: "0.498" });
    expect(deriveRange("Ø.501/.498")).toBe("");
    expect(limitValues("2X Ø.501/.498")).toEqual({ max: "0.501", min: "0.498" });
    // A pair after a nominal is deviations whose signs were lost.
    expect(limitValues("Ø25 0.2/0.1")).toBeNull();
  });

  it("turns deviations on one side of the nominal into Min and Max", () => {
    expect(limitValues("Ø85-0.01/-0.03")).toEqual({ max: "84.99", min: "84.97" });
    expect(limitValues("Ø100-0.012-0.034")).toEqual({ max: "99.988", min: "99.966" });
    expect(limitValues("Ø8+0.2/+0.1")).toEqual({ max: "8.2", min: "8.1" });
    // The feature, not a leading count, and the dual unit is ignored.
    expect(limitValues("2X Ø18 -0.11/-0.12 [Ø.709]")).toEqual({ max: "17.89", min: "17.88" });
    expect(deriveRange("Ø85-0.01/-0.03")).toBe("");
    // Deviations either side of the nominal stay a Tolerance.
    expect(limitValues("Ø16.58+0/-0.01")).toBeNull();
    expect(limitValues("9.87+0.9/-0.20")).toBeNull();
    expect(limitValues("Ø4.94+0.02")).toBeNull();
  });

  it("gives a scanned one-sided pair Min and Max, and checksheet bounds", () => {
    setEuropeanDecimalsEnabled(true);
    const [annotation] = annotationsFromRegions(
      [
        {
          text: "Ø85 -0,01/-0,03",
          confidence: 0.9,
          rotation: 90,
          recognized: true,
          valueBox: { x: 0, y: 0, width: 10, height: 10 },
        } as SegmentRegion,
      ],
      1
    );
    setEuropeanDecimalsEnabled(false);
    expect([annotation.min, annotation.max, annotation.range]).toEqual(["84.97", "84.99", undefined]);
    expect(findMalformedToleranceAnnotations([annotation])).toEqual([]);
    const range = checksheetNumericRange(annotation.value, "84.97~84.99");
    expect([range?.min, range?.max]).toEqual([84.97, 84.99]);
  });

  it("leaves fractions and stacked deviations alone", () => {
    expect(limitValues("3/8")).toBeNull();
    expect(limitValues("1 3/8")).toBeNull();
    expect(limitValues("Ø8+0.3/0.2")).toBeNull();
    expect(limitValues("Ø8 + 0.3/0.2")).toBeNull();
    expect(deriveRange("Ø8 + 0.3/0.2")).toBe("+0.3, -0.2");
    expect(limitValues("65.41/66.16")).toBeNull();
    expect(limitValues("0.500/0")).toBeNull();
  });

  it("gives scanned limits Min and Max, and checksheet bounds", () => {
    const [annotation] = annotationsFromRegions(
      [
        {
          text: "66.16/65.41",
          confidence: 0.9,
          rotation: 0,
          recognized: true,
          valueBox: { x: 0, y: 0, width: 10, height: 10 },
        } as SegmentRegion,
      ],
      1
    );
    expect([annotation.min, annotation.max, annotation.range]).toEqual(["65.41", "66.16", undefined]);
    expect(findMalformedToleranceAnnotations([annotation])).toEqual([]);
    const range = checksheetNumericRange("66.16/65.41", "65.41~66.16");
    expect([range?.min, range?.max]).toEqual([65.41, 66.16]);
    expect(checksheetNumericRange("66.16/65.41", "66.16~65.41")).toBeNull();
    expect(checksheetNumericRange("25", "+ 0.2, - 0.1")).toEqual({ min: 24.9, max: 25.2 });
  });
});

describe("singleDeviationRange", () => {
  it("takes the nominal as the other limit", () => {
    expect(deriveRange("Ø37.65+0.01")).toBe("+0.01, -0");
    expect(deriveRange("*Ø33.21-0.01")).toBe("+0, -0.01");
    expect(deriveRange("R0.3+0.05(34x)")).toBe("+0.05, -0");
  });

  it("rejects signs that are not a single deviation", () => {
    expect(singleDeviationRange("+0.5")).toBe("");
    expect(singleDeviationRange("R-5")).toBe("");
    expect(deriveRange("R-5")).toBe("");
    expect(singleDeviationRange("25 +0.1 +0.2")).toBe("");
  });
});

describe("European decimals", () => {
  afterEach(() => setEuropeanDecimalsEnabled(false));

  it("reads comma decimals and writes the tolerance with points", () => {
    setEuropeanDecimalsEnabled(true);
    expect(deriveRange("78,9")).toBe("0");
    expect(deriveRange("78,9 ±0,1")).toBe("+0.1, -0.1");
    expect(deriveRange("45,25 +0,1 -0,05")).toBe("+0.1, -0.05");
    expect(deriveRange("12,5 +0,2/-0,1")).toBe("+0.2, -0.1");
    expect(deriveRange("Ø3,86 +0,01/0")).toBe("+0.01, -0");
    // Both deviations below nominal: Min and Max, not a Tolerance.
    expect(deriveRange("Ø100 -0,012/-0,034")).toBe("");
    expect(limitValues("Ø100 -0,012/-0,034")).toEqual({ max: "99.988", min: "99.966" });
    expect(toleranceForExport("+0,1", "78,9")).toBe("+0.1, -0");
    expect(
      findMalformedToleranceAnnotations([
        makeAnnotation({ value: "78,9 ±0,1", range: "+0,1, -0,1" }),
        makeAnnotation({ value: "Ø100 -0,012/-0,034", range: "-0.012, -0.034" }),
      ])
    ).toEqual([]);
  });

  it("checks checksheet readings against comma-decimal limits", () => {
    setEuropeanDecimalsEnabled(true);
    const range = checksheetNumericRange("78,9", "+0,1, -0,1");
    expect(range?.min).toBeCloseTo(78.8);
    expect(range?.max).toBeCloseTo(79);
    expect(parseChecksheetReading("78,85")).toBe(78.85);
    const hole = checksheetNumericRange("Ø100 -0,012/-0,034", "-0.012, -0.034");
    expect(hole?.min).toBeCloseTo(99.966);
    expect(hole?.max).toBeCloseTo(99.988);
  });

  it("stores scanned comma values with decimal points", () => {
    setEuropeanDecimalsEnabled(true);
    const [annotation] = annotationsFromRegions(
      [
        {
          text: "Ø3,86 +0,01/0",
          confidence: 0.9,
          valueBox: { x: 0, y: 0, width: 10, height: 5 },
        } as SegmentRegion,
      ],
      1,
      1
    );
    expect(annotation.value).toBe("Ø3.86 +0.01/0");
    expect(annotation.range).toBe("+0.01, -0");
  });

  it("leaves comma tolerances unresolved when the setting is off", () => {
    expect(deriveRange("78,9 ±0,1")).toBe("");
  });
});
