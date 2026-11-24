# Pre6 Lens — Public Product Analysis

All content here is `[PUBLIC CLAIM]` from Pre6's **public** marketing pages (not the login-gated app). Fetched 2026-11-16 from `https://pre6.ai/lens`, `https://pre6.ai/lens/` (identical), and `https://pre6.ai/`. No benchmark methodology is disclosed by Pre6 for any figure.

## Positioning

- Headline: **"Quality Management with Frontier Intelligence."**
- **"Lens is an agentic QMS that knows your shopfloor."**
- Pre6 Inc. ships four products: **Lens** (ballooning, inspection, SPC), **Costing**, **Machinist** (CAM), **PPAP**. Lens is "A QMS with Frontier Intelligence."

## Headline technical claims (verbatim)

- **"Lens's AI is a new foundation for reading drawings. It boasts near 100% accuracy on complex, scanned drawings."**
- **"Fast (5 seconds) Reads GD&T"** — no benchmark, dataset, or test conditions given.
- **"Unlike traditional OCR that only works on clean images, Lens is purpose-built for manufacturing, with human-like cognition."** Listed handled cases: **"Blurry text", "Hand-sketches", "Old photographs", "Rotated dimensions".**
- Inputs mentioned: engineering drawings, **scanned** drawings, **"Complex dimensions"**. No file formats listed on the page.

## Functional sections (public page)

1. **Auto-Ballooning** — "Instant, Accurate." Produces an **"Inspection plan, in any format"** ("Ready").
2. **SPC on auto-pilot** — "AI agents monitor shopfloor data and perform SPC… remain audit ready with zero effort." Bullets: Diagnose failures, Automated alerts, No data entry, Supports all instruments. Illustrative moving-range chart + alert email ("Threaded hole may fail inspection soon", M10×1.5, UCL crossed at sample 14). Labeled illustrative.
3. **OCR** — "Industry leading OCR data extraction… purpose-built for manufacturing, with human-like cognition."
4. **Instrument library** — "Lens knows your instruments." Auto-suggest gauges, auto-import calibration certificates, synced from a master list; gauge statuses (Active / Due soon / Out for calibration).
5. **Security** — Lens page: "Data is encrypted in transit, and only accessed by your team." Homepage (broader): **"SOC 2 Type II certified… Encrypted at rest and in transit… never used to train models."**
6. **Fully customizable** — "Layout and format of output documents is tailored to you."
7. **Standards compliant** — "Support for all standards across Automotive, Defense, and Aerospace." No standards named.
8. **Critical parameters** — "AI auto-identifies critical parameters in drawings."
9. **AS9102 ready** — "Aerospace manufacturers generate AS9102 compliant FAIRs in minutes."
10. **Never miss a detail** — "Lens ensures every dimension is accounted for before export."

## Homepage corroboration

- "Precision intelligence for Manufacturing." "Frontier intelligence that reads your drawings and **3D models**. It remembers how you work…"
- "Pre6 reads everything from **hand-written job cards to CMM reports** for comprehensive SPC."
- Showreel artifact: an inspection plan spreadsheet (`10001125_inspection_plan.xlsx`) with characteristics, tolerances, methods ("Bore gauge", "Caliper") — shown as a screenshot, **not** a published output spec.
- "Move at least **5x faster**." General claim that ">80%" of engineering time is repetitive (not a measured Lens result).
- "Updates its memory from past work… Pre6 learns from every job."

## What is NOT disclosed publicly (→ `[UNKNOWN]`)

- No model names, OCR engine, or architecture.
- No input/output **file formats** for Lens.
- No pricing numbers (there is a `/lens/pricing` link, not fetched).
- No methodology behind "5 seconds" or "near 100% accuracy."
- Not fetched (linked): `/lens/pricing`, `/lens/manual`, `/lens/releases`, `/security`, `trust.pre6.ai`.

## Reading the claims (our interpretation — `[HYPOTHESIS]`)

- "A new foundation for reading drawings… human-like cognition… works on blurry / hand-sketched / old photos / rotated" is the language of a **learned vision model**, not a classical OCR engine. Classical OCR degrades exactly on those inputs; a model marketed as beating them is almost certainly a **fine-tuned vision-language or grounded-detection model** (see `algorithm_analysis.md`).
- "Agentic QMS… AI agents… remembers how you work… learns from every job" implies a **reasoning/agent layer** on top of the reader (inspection-plan assembly, SPC monitoring, instrument matching), i.e. the ballooning model is one component of a larger agent system — not the whole product.

## Sources

- https://pre6.ai/lens
- https://pre6.ai/
- (General FAI/ballooning context) https://www.net-inspect.com/blog/how-automated-ballooning-accelerates-first-article-inspection/ , https://1factory.com/drawing-auto-ballooning.html
