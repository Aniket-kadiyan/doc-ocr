# Performance Benchmarks — TEMPLATE (fill from real runs)

**No numbers here are measured yet.** Every cell is a slot. Record `[MEASURED]` values only. `run_report.py` already emits per-stage timings + RSS per scan — use it.

## Benchmark drawing set (define once)
| ID | Description | Type (vector/scan) | Resolution / MP | File size | GD&T? | Stacked tol? | Rotated? | Ground truth prepared? |
|----|-------------|--------------------|-----------------|-----------|-------|--------------|----------|------------------------|
| D1 | e.g. 113-M02-292A | scan | | | | | | |
| D2 | | vector | | | | | | |
| D3 | | | | | | | | |

## Our pipeline — timing (fill per drawing, per config)
Config = one of: `CPU-baseline`, `GPU`, `GPU+detector`, `GPU+detector+VLM`.

| Drawing | Config | Total s | preparing | detecting | recognizing | rereading | slanted | notes | gdt | finalizing | Max RSS (MB) | Detected | Recognized |
|---------|--------|---------|-----------|-----------|-------------|-----------|---------|-------|-----|------------|--------------|----------|------------|
| D1 | CPU-baseline | | | | | | | | | | | | |
| D1 | GPU | | | | | | | | | | | | |

## Our pipeline — accuracy vs ground truth (only when GT exists)
| Drawing | Config | Dimensions P/R/F1 | Tolerances P/R/F1 | GD&T P/R/F1 | Missed | False+ |
|---------|--------|-------------------|-------------------|-------------|--------|--------|
| D1 | GPU | | | | | |

## Pre6 Lens — from YOUR OWN account (manual; `[MEASURED]`/`[OBSERVED]`)
Fill only from drawings **you** ran in your licensed account. Do not estimate.
| Drawing | Upload s | Processing s | Total wall-clock s | # balloons | Dimensions | Tolerances | GD&T frames | Export formats seen | Observable failures |
|---------|----------|--------------|--------------------|-----------|------------|------------|-------------|---------------------|---------------------|
| D1 | | | | | | | | | |

## Head-to-head (derived, once both sides filled)
| Drawing | Ours total s | Pre6 total s | Ours accuracy | Pre6 accuracy (vs GT) | Winner | Notes |
|---------|--------------|--------------|---------------|------------------------|--------|-------|
| D1 | | | | | | |
