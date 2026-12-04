import type { Annotation, BBox } from "@/types/annotation";
import type { ScanCandidate } from "@/types/scanCandidate";

export interface BalloonLocation {
  kind: "saved" | "review";
  id: string;
  page: number;
  box: BBox;
}

type BalloonSearchResult = { location: BalloonLocation } | { error: string };

export function findBalloon(
  query: string,
  annotations: readonly Annotation[],
  candidates: readonly ScanCandidate[],
  reviewBalloonsVisible: boolean
): BalloonSearchResult {
  const match = /^(r-?)?(\d+)$/i.exec(query.trim());
  const number = Number(match?.[2]);
  if (!Number.isSafeInteger(number) || number < 1) {
    return { error: "Enter a balloon number like 42 or R-42." };
  }

  if (match?.[1]) {
    const candidate = candidates.find(
      (item) => item.state === "review" && item.reviewNumber === number
    );
    if (!candidate) {
      return { error: `Review balloon R-${number} was not found.` };
    }
    if (!reviewBalloonsVisible) {
      return {
        error: `Review balloon R-${number} is hidden. Turn on Show review values.`,
      };
    }
    return {
      location: {
        kind: "review",
        id: candidate.id,
        page: candidate.page,
        box: candidate.valueBox,
      },
    };
  }

  const annotation = annotations.find(
    (item) => item.kind !== "label" && item.number === number
  );
  if (!annotation) return { error: `Balloon ${number} was not found.` };
  if (annotation.hidden) return { error: `Balloon ${number} is hidden.` };
  return {
    location: {
      kind: "saved",
      id: annotation.id,
      page: annotation.page,
      box: annotation.bbox,
    },
  };
}
