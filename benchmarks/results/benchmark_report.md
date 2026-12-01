# Comparative retrieval benchmark

Dataset **smoke-v1** (smoke), 9 indexed chunks, 10 queries (8 answerable).
Run at 2026-12-01T20:17:18.070024+00:00. Embeddings on **cpu**, Cross-Encoder on **cpu** (final device **cpu**).

## Measurements

| Run | Candidates | Final K | Re-ranked | P@K | R@K | MRR | MRR@K | nDCG@K | Hit@K | Candidate recall | Vector mean ms | Re-rank mean ms | Total P50 ms | Total P95 ms | Failures | Fallbacks |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 5 | 5 | No | 0.275 | 1.000 | 0.698 | 0.698 | 0.769 | 1.000 | 1.000 | 15.34 | 0.00 | 14.92 | 18.10 | 0.0% | 0.0% |
| E2 | 10 | 5 | No | 0.275 | 1.000 | 0.698 | 0.698 | 0.769 | 1.000 | 1.000 | 15.00 | 0.00 | 14.45 | 20.30 | 0.0% | 0.0% |
| E3 | 10 | 5 | Yes | 0.275 | 1.000 | 0.938 | 0.938 | 0.939 | 1.000 | 1.000 | 15.00 | 383.86 | 396.91 | 434.62 | 0.0% | 0.0% |
| E4 | 20 | 5 | No | 0.275 | 1.000 | 0.698 | 0.698 | 0.769 | 1.000 | 1.000 | 15.06 | 0.00 | 14.67 | 17.86 | 0.0% | 0.0% |
| E5 | 20 | 5 | Yes | 0.275 | 1.000 | 0.938 | 0.938 | 0.939 | 1.000 | 1.000 | 15.06 | 383.96 | 398.27 | 439.95 | 0.0% | 0.0% |
| E6 | 50 | 5 | No | 0.275 | 1.000 | 0.698 | 0.698 | 0.769 | 1.000 | 1.000 | 15.40 | 0.00 | 14.92 | 21.25 | 0.0% | 0.0% |
| E7 | 50 | 5 | Yes | 0.275 | 1.000 | 0.938 | 0.938 | 0.939 | 1.000 | 1.000 | 15.40 | 388.01 | 401.02 | 465.32 | 0.0% | 0.0% |
| E8 | 20 | 10 | No | 0.138 | 1.000 | 0.698 | 0.698 | 0.769 | 1.000 | 1.000 | 15.06 | 0.00 | 14.67 | 17.86 | 0.0% | 0.0% |
| E9 | 20 | 10 | Yes | 0.138 | 1.000 | 0.938 | 0.938 | 0.939 | 1.000 | 1.000 | 15.06 | 383.96 | 398.27 | 439.95 | 0.0% | 0.0% |

## Paired changes

- **E2 → E3**. nDCG@K change 0.169. Added mean latency 383.86 ms. 3 improved, 1 regressed, 4 unchanged, 0 missed by vector retrieval.
- **E4 → E5**. nDCG@K change 0.169. Added mean latency 383.96 ms. 3 improved, 1 regressed, 4 unchanged, 0 missed by vector retrieval.
- **E6 → E7**. nDCG@K change 0.169. Added mean latency 388.01 ms. 3 improved, 1 regressed, 4 unchanged, 0 missed by vector retrieval.
- **E8 → E9**. nDCG@K change 0.169. Added mean latency 383.96 ms. 3 improved, 1 regressed, 4 unchanged, 0 missed by vector retrieval.

Inspect [per-query results](per_query_results.csv) for ranking changes and [paired and category breakdowns](comparison.json) for absolute and relative deltas.
Re-ranking is a permutation of the vector candidate pool. When it contains zero relevant chunks, both methods receive zero Recall@K and Hit@K.
In a separate one-candidate check, query `s01` retrieved `documents/README.md::2`, outside its relevance judgments. Re-ranked Recall@1 was 0.000.

## Timing protocol

Embedding initialization took 206.49 ms, index build took 583.02 ms, and Cross-Encoder initialization took 70.38 ms. The first retrieval after index build took 12.70 ms and first scoring after loading weights took 415.68 ms. These are separate from the warm table.
After one warmup query per candidate count, the run made 5 serial passes over all queries, rotating the starting query and candidate size. Each pass shares one vector retrieval per query and candidate size across variants. Top-5 and Top-10 variants at N=20 share the scoring measurement. Total time is vector retrieval plus scoring, with vector-only scoring defined as zero. File I/O, report generation, context assembly and Ollama generation are outside warm timing.
Quality uses the first warm ranking per query. Latency and failure statistics use every warm sample. Changes use nDCG@K with an absolute tolerance of 1e-12. Relative deltas are null when the baseline is zero or undefined.

## Limitations

- 2 queries have no positively judged chunks. They are excluded from ranking averages and tracked separately in the exports.
- Chroma caps retrieval at the corpus size. Requested candidate counts above that size cannot show the scaling behavior of a larger index.
- These are descriptive results for one environment. Repeated runs can show latency variation due to process scheduling and cache state.
- The judgments are smoke fixtures without independent review. Use a human-validated multi-document corpus and held-out queries for empirical conclusions.

## Plots

- [Recall](plots/recall.svg)
- [Precision](plots/precision.svg)
- [MRR](plots/mrr.svg)
- [nDCG](plots/ndcg.svg)
- [Latency](plots/latency.svg)
- [Quality versus latency](plots/quality_vs_latency.svg)
- [Candidate counts](plots/candidate_count.svg)
