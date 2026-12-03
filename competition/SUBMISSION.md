# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category: data-processing
- Reference row: gpt-oss-20b-data-processing-cpu16
- Best-use tracks: none
- Team lead: @peal333
- Branch of the public fork that holds the final code: opt/raw-text-filter-only

## What changed and why

Halo used to run a Python row filter after raw-text tokenization even when every row was valid. The new fast path checks the Arrow columns directly and skips that filter only when it can prove that no row would be rejected. If it cannot prove that, Halo runs the original filter and keeps its existing behavior. Tokenization and packing themselves are unchanged.

## Result

Whole sample: 3,327.5 → 3,911.3 input rows/s (+17.55%). Measured on the pinned FineWeb-Edu sample with 16 pinned CPU workers on Modal, using three interleaved cold repeats per side. Input and packed-output digest checks passed on every repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

The benchmark uses CPU workers only; it does not run a training step.

## What it builds on

Nothing beyond the stock Halo code and reference benchmark.

## Limits

The fast path applies only to supported single-rank raw-text datasets where every row passes the check. Other inputs use the original filter; if the check cannot prove all rows pass, it adds a small precheck without saving the filter pass. We did not measure training-step speed or performance on other datasets.

## Acknowledgment

- Rules read and accepted by: @peal333, 2026-12-03