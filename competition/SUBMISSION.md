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

Halo ran a Python filter after raw-text tokenization even when every row was valid. The new path checks the Arrow columns and skips that filter only when it can prove that no row would be rejected. Packed raw-text preparation also selects the offset-free Rust encoder for compatible Hugging Face tokenizers, avoiding character-position work that Halo does not use here. Selection happens at setup; other inputs keep the existing path. Token IDs, end-of-document markers, and packing are unchanged.

## Result

Whole sample: 3,033.7 → 3,763.4 input rows/s (+24.05%). Measured on the pinned FineWeb-Edu sample with 16 pinned CPU workers on Modal, using three interleaved cold repeats per side. Input and packed-output digest checks passed on every repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

The benchmark uses CPU workers only and does not run a training step. One cold reproduction on an H200-equipped worker took 1.50 minutes, including setup and downloads. No GPU computation was used.

## What it builds on

Nothing beyond the stock Halo code and reference benchmark.

## Limits

Offset skipping is limited to compatible Hugging Face tokenizers in packed raw-text preparation. The Arrow precheck can add overhead when it cannot prove every row is valid. GPU training-step performance and throughput on other datasets were not measured.

## Acknowledgment

- Rules read and accepted by: @peal333, 2026-12-03
