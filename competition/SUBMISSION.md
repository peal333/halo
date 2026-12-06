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

The earlier patch avoids computing unused character offsets and skips the Python rejection filter only when the Arrow columns prove every row is valid. The new opt-in path feeds the same Hugging Face encoder 256 texts at a time and builds Arrow token-ID and mask columns directly from contiguous buffers, without building Python lists of token IDs per row. End-of-document markers, filtering semantics and BFD packing are unchanged. This does not use Gigatoken or skip document tails.

## Result

**3,151.7 → 5,534.0 input rows/s (+75.59%, 1.7559×)** against the upstream manifest base on the official pinned 100,000-row FineWeb-Edu CPU16 reference. The unmodified runner measured three interleaved cold repeats per arm after one discarded warm-up per arm.

| Arm | Repeat 1 | Repeat 2 | Repeat 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Upstream | 3,074.7 | 3,151.7 | 3,205.8 | 3,151.7 |
| Raw-text patch + direct Arrow | 5,645.6 | 5,056.4 | 5,534.0 | 5,534.0 |

All eight bakes passed input and packed-output checks. All 85 ordered digest blocks matched: 21,652 packed rows, 88,351,955 tokens, and SHA-256 `9382032f05dafc72ba7ffa6eab679b73056873d8d2ef817dc4007985fd17982f`. Arrow activated in all four candidate bakes, including warm-up.

[Official runner receipt](artifacts/result.json) · [Per-bake verification](artifacts/arrow-verification.json)

The earlier +24.05% throughput result was a separate reference run without direct Arrow. In a separate controlled 100k ablation, batching into Python lists saved 9.35% of whole-bake time against that earlier implementation; direct Arrow saved a further 7.82% versus lists, and 18.23% versus the earlier implementation overall. At 20k rows, direct Arrow saved 3.98% versus lists, below the 5% adoption bar despite winning every block. These wall-time reductions are not additive with the official throughput result.

## How to reproduce

Candidate-only measurement:

```bash
HALO_PACKED_RAW_TEXT_ARROW=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

Interleaved reference comparison:

```bash
HALO_PACKED_RAW_TEXT_ARROW=1 python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base 2ffbfc15639dc288163214618e17a2e76d63c1fa --repeats 3 --timeout 150
```

The tested candidate was `53556ceb32a0fee497fb2ed47dee21abda59b277`; this branch publishes the same code patch with submission metadata and receipts. The complete comparison used 469.1 seconds of worker time on a 16-core CPU-only Modal worker. It did not train a model or use a GPU.

## What it builds on

Stock Halo and its reference benchmark, plus our earlier raw-text rejection and offset-skipping patch.

## Limits

The fast path is opt-in and scoped to the verified GPT-OSS Hugging Face tokenizer under eligible packed BFD raw-text settings. Unsupported settings keep the existing path. The official result is for this workload, not an inference or GPU training speedup.

## Acknowledgment

- Rules read and accepted by: @peal333, 2026-12-03
