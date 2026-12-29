import Dexie, { type Table } from "dexie";
import type { Annotation } from "@/types/annotation";
import type { ScanCandidate } from "@/types/scanCandidate";
import type { CadFrame } from "@/lib/cadScan";
import {
  normalizeDocumentMetadata,
  type DocumentMetadata,
} from "@/types/documentMetadata";
import { normalizePageReferenceTables } from "@/lib/referenceValues";
import type { PageReferenceTable } from "@/types/referencePoint";
import {
  normalizePageReferenceAnalyses,
  type PageReferenceAnalysis,
} from "@/lib/referenceAnalysis";
import {
  normalizeBalloonStyleSelection,
} from "@/lib/balloonStyle";
import type { BalloonStyleSelection } from "@/types/balloonStyle";
import {
  isNotAValue,
  normalizeReviewCandidateNumbers,
  withoutBlankBoxes,
} from "@/lib/scanCandidateLifecycle";
import { normalizePageRotations } from "@/lib/pageRotation";
import type { PageRotations } from "@/types/pageRotation";

export interface ProjectRecord {
  id: string;
  name: string;
  fileName: string;
  fileType: "pdf" | "image" | "cad";
  /** Original drawing bytes, stored so the PDF/image reopens with its annotations. */
  fileBlob?: Blob;
  mimeType?: string;
  /** Optional for compatibility with projects saved before metadata support. */
  metadata?: DocumentMetadata;
  /** Optional for compatibility with projects saved before reference support. */
  referenceTables?: PageReferenceTable[];
  /**
   * Model-backed reference analyses (OCR_VLM_REFERENCE_ENABLED), one per page,
   * with the inspector's review of each. Optional: absent on every project
   * saved before them and on every project read with the flag off. Not an
   * indexed field, so no Dexie schema version is needed.
   */
  referenceAnalyses?: PageReferenceAnalysis[];
  /** Optional for compatibility with projects saved before selectable balloons. */
  balloonStyle?: BalloonStyleSelection;
  /** Optional for compatibility with projects saved before page rotation. */
  pageRotations?: PageRotations;
  /**
   * CAD drawings: the virtual page their balloons are stored in, fixed when
   * the drawing first opens so later converter versions cannot move them.
   */
  cadFrame?: CadFrame;
  updatedAt: number;
}

export interface StoredAnnotation extends Annotation {
  projectId: string;
}

export interface StoredScanCandidate extends ScanCandidate {
  projectId: string;
}

export class DrawingDB extends Dexie {
  annotations!: Table<StoredAnnotation, string>;
  scanCandidates!: Table<StoredScanCandidate, string>;
  projects!: Table<ProjectRecord, string>;

  constructor() {
    super("DrawingAnnotationDB");
    this.version(1).stores({
      annotations: "id, projectId, page, number, createdAt",
      projects: "id, name, updatedAt",
    });
    this.version(2).stores({
      annotations: "id, projectId, page, number, createdAt",
      scanCandidates: "id, projectId, page, state, order, updatedAt",
      projects: "id, name, updatedAt",
    });
  }
}

export const db = new DrawingDB();

export async function saveAnnotations(
  projectId: string,
  annotations: Annotation[]
): Promise<void> {
  await db.transaction("rw", db.annotations, async () => {
    const existing = await db.annotations
      .where("projectId")
      .equals(projectId)
      .toArray();
    await db.annotations.bulkDelete(existing.map((a) => a.id));
    await db.annotations.bulkPut(
      annotations.map((ann) => ({ ...ann, projectId }))
    );
  });
}

export async function loadAnnotations(
  projectId: string
): Promise<Annotation[]> {
  const stored = await db.annotations
    .where("projectId")
    .equals(projectId)
    .toArray();
  return stored.map(({ projectId, ...ann }) => {
    void projectId;
    return ann;
  });
}

export async function saveScanCandidates(
  projectId: string,
  candidates: ScanCandidate[]
): Promise<void> {
  const normalized = normalizeReviewCandidateNumbers(candidates);
  await db.transaction("rw", db.scanCandidates, async () => {
    const existing = await db.scanCandidates
      .where("projectId")
      .equals(projectId)
      .toArray();
    await db.scanCandidates.bulkDelete(
      existing.map((candidate) => candidate.id)
    );
    await db.scanCandidates.bulkPut(
      normalized.map((candidate) => ({ ...candidate, projectId }))
    );
  });
}

export async function loadScanCandidates(
  projectId: string
): Promise<ScanCandidate[]> {
  const stored = await db.scanCandidates
    .where("projectId")
    .equals(projectId)
    .toArray();
  return normalizeReviewCandidateNumbers(
    // Projects scanned before blank boxes were dropped still hold them.
    withoutBlankBoxes(stored, (candidate) => candidate.rule)
    .map(({ projectId: _projectId, ...candidate }): ScanCandidate => {
      void _projectId;
      // Older projects open with their "Other" candidates in review, except
      // the ones that are surely not values, and those leave the review.
      return {
        ...candidate,
        state:
          candidate.state === "ignored"
            ? "ignored"
            : isNotAValue(candidate)
              ? "other"
              : "review",
        restoreState:
          candidate.restoreState === "other" ? "review" : candidate.restoreState,
      };
    })
    .sort((left, right) => left.order - right.order)
  );
}

export async function saveProject(project: ProjectRecord): Promise<void> {
  await db.projects.put(project);
}

export async function saveProjectMetadata(
  projectId: string,
  metadata: DocumentMetadata
): Promise<void> {
  await db.projects.update(projectId, {
    metadata: normalizeDocumentMetadata(metadata),
    updatedAt: Date.now(),
  });
}

/** Replace the durable coordinate-reference result for every project page. */
export async function saveProjectReferenceTables(
  projectId: string,
  referenceTables: readonly PageReferenceTable[]
): Promise<void> {
  await db.projects.update(projectId, {
    referenceTables: normalizePageReferenceTables(referenceTables),
    updatedAt: Date.now(),
  });
}

/** Replace the model-backed reference analyses for every project page. */
export async function saveProjectReferenceAnalyses(
  projectId: string,
  referenceAnalyses: readonly PageReferenceAnalysis[]
): Promise<void> {
  await db.projects.update(projectId, {
    referenceAnalyses: normalizePageReferenceAnalyses(referenceAnalyses),
    updatedAt: Date.now(),
  });
}

export async function saveProjectBalloonStyle(
  projectId: string,
  balloonStyle: BalloonStyleSelection
): Promise<void> {
  await db.projects.update(projectId, {
    balloonStyle: normalizeBalloonStyleSelection(balloonStyle),
    updatedAt: Date.now(),
  });
}

export async function saveProjectPageRotations(
  projectId: string,
  pageRotations: PageRotations
): Promise<void> {
  await db.projects.update(projectId, {
    pageRotations: normalizePageRotations(pageRotations),
    updatedAt: Date.now(),
  });
}

export async function saveProjectCadFrame(
  projectId: string,
  cadFrame: CadFrame
): Promise<void> {
  await db.projects.update(projectId, { cadFrame, updatedAt: Date.now() });
}

export async function getProject(
  projectId: string
): Promise<ProjectRecord | undefined> {
  return db.projects.get(projectId);
}

/** Remove a project with its accepted annotations and candidate audit records. */
export async function deleteProject(projectId: string): Promise<void> {
  await db.transaction(
    "rw",
    db.projects,
    db.annotations,
    db.scanCandidates,
    async () => {
      await db.projects.delete(projectId);
      const owned = await db.annotations
        .where("projectId")
        .equals(projectId)
        .toArray();
      await db.annotations.bulkDelete(owned.map((a) => a.id));
      const ownedCandidates = await db.scanCandidates
        .where("projectId")
        .equals(projectId)
        .toArray();
      await db.scanCandidates.bulkDelete(
        ownedCandidates.map((candidate) => candidate.id)
      );
    }
  );
}

export async function listProjects(): Promise<ProjectRecord[]> {
  return db.projects.orderBy("updatedAt").reverse().toArray();
}

/** Most recently saved project — used to reopen the last drawing on app load. */
export async function getMostRecentProject(): Promise<
  ProjectRecord | undefined
> {
  return db.projects.orderBy("updatedAt").reverse().first();
}
