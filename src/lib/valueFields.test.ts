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

  it("does not reinterpret fractions or unsupported pairs", () => {
    expect(stackedDeviationRange("1/1")).toBe("");
    expect(stackedDeviationRange("1 3/8")).toBe("");
    expect(stackedDeviationRange("Ø8-0.1/-0.2")).toBe("");
    expect(stackedDeviationRange("Ø8+0.2/+0.1")).toBe("");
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
    expect(toleranceForExport("+0,1", "78,9")).toBe("+0.1, -0");
    expect(
      findMalformedToleranceAnnotations([
        makeAnnotation({ value: "78,9 ±0,1", range: "+0,1, -0,1" }),
      ])
    ).toEqual([]);
  });

  it("checks checksheet readings against comma-decimal limits", () => {
    setEuropeanDecimalsEnabled(true);
    const range = checksheetNumericRange("78,9", "+0,1, -0,1");
    expect(range?.min).toBeCloseTo(78.8);
    expect(range?.max).toBeCloseTo(79);
    expect(parseChecksheetReading("78,85")).toBe(78.85);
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
