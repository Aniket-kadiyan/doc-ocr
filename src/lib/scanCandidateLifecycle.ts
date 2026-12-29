import type { Annotation } from "@/types/annotation";
import type {
  RestorableScanCandidateState,
  ScanCandidate,
} from "@/types/scanCandidate";
import { bboxOverlapFraction } from "@/lib/scanCandidates";

/**
 * The backend's rules for detector boxes with nothing in them for a person to
 * review: a box with no text printed in it (a blank strip between extension
 * lines), and one found only with every other box whited out that was not
 * read surely as a value. They are never shown.
 */
const BLANK_BOX_RULES = new Set(["nothing_printed", "unsure_revealed"]);

/** ``items`` without the boxes that have nothing in them to review. */
export function withoutBlankBoxes<T>(
  items: readonly T[],
  ruleOf: (item: T) => string | undefined
): T[] {
  return items.filter((item) => !BLANK_BOX_RULES.has(ruleOf(item) ?? ""));
}

/** The backend's rules for printed text that is not a value. */
const PLAIN_TEXT_RULES = new Set([
  "no_numeric_component",
  "table_region",
  "document_metadata",
  "note_information",
  "detail_view_section",
]);
/** A read this sure of itself is right about holding no number. */
const SURE_TEXT_READ = 0.9;
/** A view's title: "F(2:1)". */
const VIEW_TITLE = /^[A-Z]\s*\(\d+:\d+\)$/;

/**
 * Whether a read is surely words or letters and not a value: a datum or
 * section letter, a view title, a table heading, a remark. Anything with a
 * number, a Ø or ° sign or only an R in it, or read unsurely, may be a value
 * the scan got wrong, so a person still reviews it.
 */
export function isNotAValue({
  text,
  confidence,
  rule,
}: Pick<ScanCandidate, "text" | "confidence" | "rule">): boolean {
  const read = text.trim();
  if (confidence < SURE_TEXT_READ) return false;
  if (VIEW_TITLE.test(read)) return true;
  return (
    PLAIN_TEXT_RULES.has(rule ?? "") &&
    /\p{L}/u.test(read) &&
    !/[\d?Ø⌀Φφ°±]/.test(read) &&
    !/^[^\p{L}]*R[^\p{L}]*$/u.test(read)
  );
}

export interface MergedScanCandidates {
  candidates: ScanCandidate[];
  mergedDuplicates: number;
  skippedAccepted: number;
}

const belongsToReviewSequence = (candidate: ScanCandidate) =>
  candidate.state === "review" ||
  (candidate.state === "ignored" && candidate.restoreState === "review");

const validReviewNumber = (value: unknown): value is number =>
  Number.isInteger(value) && Number(value) > 0;

/**
 * Give every review candidate a durable R-number without renumbering existing
 * candidates when an earlier candidate is accepted or ignored. Old projects
 * that predate review numbers are upgraded deterministically by scan order.
 */
export function normalizeReviewCandidateNumbers(
  candidates: readonly ScanCandidate[]
): ScanCandidate[] {
  const assigned = new Map<string, number>();
  const used = new Set<number>();
  let nextNumber = 1;

  for (const candidate of [...candidates].sort(
    (left, right) => left.order - right.order
  )) {
    if (!belongsToReviewSequence(candidate)) continue;

    const existing = candidate.reviewNumber;
    if (validReviewNumber(existing) && !used.has(existing)) {
      assigned.set(candidate.id, existing);
      used.add(existing);
      nextNumber = Math.max(nextNumber, existing + 1);
      continue;
    }

    while (used.has(nextNumber)) nextNumber += 1;
    assigned.set(candidate.id, nextNumber);
    used.add(nextNumber);
    nextNumber += 1;
  }

  return candidates.map((candidate) => {
    const reviewNumber = assigned.get(candidate.id);
    if (candidate.reviewNumber === reviewNumber) return candidate;
    return { ...candidate, reviewNumber };
  });
}

const overlapsAnnotation = (
  candidate: ScanCandidate,
  annotations: readonly Annotation[],
  overlapThreshold: number
) =>
  annotations.some(
    (annotation) =>
      annotation.kind !== "label" &&
      annotation.page === candidate.page &&
      bboxOverlapFraction(candidate.valueBox, annotation.bbox) >=
        overlapThreshold
  );

const matchingCandidateIndex = (
  candidate: ScanCandidate,
  candidates: readonly ScanCandidate[],
  overlapThreshold: number
) =>
  candidates.findIndex(
    (other) =>
      other.page === candidate.page &&
      bboxOverlapFraction(candidate.valueBox, other.valueBox) >=
        overlapThreshold
  );

const mergedSourceIds = (
  existing: ScanCandidate,
  incoming: ScanCandidate
): string[] =>
  Array.from(
    new Set(
      [
        ...(existing.duplicateSourceIds ?? []),
        existing.sourceCandidateId,
        ...(incoming.duplicateSourceIds ?? []),
        incoming.sourceCandidateId,
      ].filter((value): value is string => Boolean(value))
    )
  );

/**
 * Add one scan's unresolved outcomes without silently deleting older evidence.
 * Geometry-equivalent rescans are folded into the existing record and leave a
 * duplicate audit count. An explicit ignored decision always survives a rescan.
 */
export function mergeScanCandidates(args: {
  existing: readonly ScanCandidate[];
  incoming: readonly ScanCandidate[];
  acceptedAnnotations: readonly Annotation[];
  overlapThreshold?: number;
}): MergedScanCandidates {
  const overlapThreshold = args.overlapThreshold ?? 0.55;
  const candidates = normalizeReviewCandidateNumbers(args.existing).filter(
    (candidate) =>
      !overlapsAnnotation(candidate, args.acceptedAnnotations, overlapThreshold)
  );
  let skippedAccepted = args.existing.length - candidates.length;
  let mergedDuplicates = 0;

  for (const incoming of args.incoming) {
    if (
      overlapsAnnotation(incoming, args.acceptedAnnotations, overlapThreshold)
    ) {
      skippedAccepted += 1;
      continue;
    }

    const matchIndex = matchingCandidateIndex(
      incoming,
      candidates,
      overlapThreshold
    );
    if (matchIndex < 0) {
      candidates.push(incoming);
      continue;
    }

    const existing = candidates[matchIndex];
    const ignored = existing.state === "ignored";
    const state = ignored
      ? "ignored"
      : existing.state === "review" || incoming.state === "review"
        ? "review"
        : incoming.state;
    const restoreState = ignored
      ? existing.restoreState ?? "review"
      : undefined;
    const keepsReviewNumber =
      state === "review" ||
      (state === "ignored" && restoreState === "review");
    const sourceIds = mergedSourceIds(existing, incoming);
    candidates[matchIndex] = {
      ...existing,
      ...incoming,
      id: existing.id,
      order: existing.order,
      state,
      reviewNumber: keepsReviewNumber
        ? existing.reviewNumber ?? incoming.reviewNumber
        : undefined,
      restoreState,
      createdAt: existing.createdAt,
      updatedAt: Math.max(existing.updatedAt, incoming.updatedAt),
      duplicateSourceIds: sourceIds,
      duplicateCount: (existing.duplicateCount ?? 0) + 1,
    };
    mergedDuplicates += 1;
  }

  return {
    candidates: normalizeReviewCandidateNumbers(candidates).sort(
      (left, right) => left.order - right.order
    ),
    mergedDuplicates,
    skippedAccepted,
  };
}

export function ignoreScanCandidate(
  candidates: readonly ScanCandidate[],
  id: string,
  updatedAt = Date.now()
): ScanCandidate[] {
  return candidates.map((candidate) =>
    candidate.id === id && candidate.state !== "ignored"
      ? {
          ...candidate,
          state: "ignored",
          restoreState: candidate.state as RestorableScanCandidateState,
          updatedAt,
        }
      : candidate
  );
}

export function restoreScanCandidate(
  candidates: readonly ScanCandidate[],
  id: string,
  updatedAt = Date.now()
): ScanCandidate[] {
  return candidates.map((candidate) =>
    candidate.id === id && candidate.state === "ignored"
      ? {
          ...candidate,
          state: candidate.restoreState ?? "review",
          restoreState: undefined,
          updatedAt,
        }
      : candidate
  );
}
