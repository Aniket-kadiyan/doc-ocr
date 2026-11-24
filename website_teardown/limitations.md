# Limitations & Failure Modes

## Our pipeline today `[VERIFIED]` / `[OUR IMPLEMENTATION]`

| Failure mode | Cause | Evidence |
|---|---|---|
| Slow on large rasters | CPU-only paddle + ~13-stage per-tile×variant fan-out | `existing_architecture.md`; CPU build confirmed |
| Degraded scans (blurry/old photo) | Otsu+CLAHE+digit-biased heuristics, no learned model | our stated pain point; no VLM in stack |
| Slanted values lost at dedupe | aspect gate / `_dedupe_angled` drop read values | memory `slanted-reads-lost-at-dedupe` |
| Values deleted by table masks | masked before detection → silent loss | memory `table-masks-delete-values-silently` |
| Frames erased by page despeckle | 2%-of-largest floor wipes frames | memory `page-level-despeckle-erases-frames` |
| Vector lone digits dropped | text-layer masking of grids/tables | memory `vector-lone-digits-and-tables` |
| GD&T letter-bowls parsed as frames | bowls look like compartments | memory `gdt-pipeline-glyph-frames` |
| No spatial association | no leader→dimension→feature graph | no such module exists |
| No AS9102 form mapping | export stops at generic inspection sheet | `export.ts`/`project.ts` |
| No critical-parameter ID | feature missing | grep: none |

## Where a single-pass VLM (likely Pre6's approach) predictably fails `[HYPOTHESIS]`

Useful because these are **where we can out-accuracy them** if we keep high-resolution CV for the hard parts:

1. **Small stacked tolerances at full-page scale.** A VLM that ingests a downsampled 24 MP drawing loses sub-pixel digits; limit dimensions ("4.15/3.97") and tiny ± values are exactly what get smeared. Our full-resolution detector + rec reads these natively.
2. **Dense GD&T feature control frames.** Emitting a correct multi-compartment FCF (symbol + tolerance + modifiers + ordered datums) as free text is error-prone; our `fcf_parse.py` produces a structured, auditable frame.
3. **Hallucination / silent substitution.** VLMs can produce plausible-but-wrong numbers with high confidence and no trace. A dimension on an inspection sheet must be auditable; our CV path leaves boxes + confidence.
4. **Exact coordinates & numbering stability.** Ballooning needs stable boxes and 1..N numbering; a generative model's box fidelity is weaker than a detector's.
5. **Determinism.** Same drawing, same output — required for re-scans and regulated FAIR. Pure-VLM output can drift between runs.

**Design consequence (already in blueprint):** detector + precise CV for localization and exact values; VLM only as a **confidence-gated verifier**. This targets their strength (robust reading of messy input) without inheriting their weaknesses (hallucination, lost small detail, non-determinism).

## Honest unknowns `[UNKNOWN]`
- Whether Pre6's "5 seconds" holds on dense/scanned drawings or only simple ones — measure from your own account.
- Their real accuracy vs ground truth on *our* hardest drawings.
- Whether they do full-res tiling (which would defeat point 1) — their export shape would hint at this.
