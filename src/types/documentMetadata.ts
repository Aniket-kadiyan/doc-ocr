export interface DocumentMetadata {
  partName: string;
  partCode?: string;
  documentNumber: string;
  revisionNumber: string;
}

export type DocumentMetadataField = keyof DocumentMetadata;

export const EMPTY_DOCUMENT_METADATA: Readonly<DocumentMetadata> =
  Object.freeze({
    partName: "",
    documentNumber: "",
    revisionNumber: "",
  });

/**
 * The display order and labels for document metadata. Keeping this in one
 * place makes adding fields later a deliberate schema change rather than a
 * collection of unrelated UI edits.
 */
export const DOCUMENT_METADATA_FIELDS: ReadonlyArray<{
  key: DocumentMetadataField;
  label: string;
}> = [
  { key: "partName", label: "Part Name" },
  { key: "documentNumber", label: "Document No." },
  { key: "revisionNumber", label: "Revision No." },
];

export const DRAWING_METADATA_FIELDS = [
  { key: "partCode", label: "Part Code" },
  ...DOCUMENT_METADATA_FIELDS,
] as const;

/** Keep persisted/imported metadata predictable while accepting old projects. */
export function normalizeDocumentMetadata(
  metadata?: Partial<DocumentMetadata> | null
): DocumentMetadata {
  const partCode = typeof metadata?.partCode === "string" ? metadata.partCode : "";
  return {
    ...(partCode ? { partCode } : {}),
    partName:
      typeof metadata?.partName === "string" ? metadata.partName : "",
    documentNumber:
      typeof metadata?.documentNumber === "string"
        ? metadata.documentNumber
        : "",
    revisionNumber:
      typeof metadata?.revisionNumber === "string"
        ? metadata.revisionNumber
        : "",
  };
}
