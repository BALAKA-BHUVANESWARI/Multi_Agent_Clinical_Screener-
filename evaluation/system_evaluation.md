# System evaluation: quality, latency, reliability, cost

Generated 2026-12-16T19:38:35+05:30 by `python evaluation/run_system_evaluation.py`.
Real runs against `gemini-3.5-flash-lite` (backups: `gemini-3.1-flash-lite`, `gemini-3.6-flash` on the 8 synthetic abstracts: 5 normal runs and 3 runs with one injected Gemini 503. Every run stopped at human approval; no email was sent.

## 1. Quality

| Metric | Result |
|---|---|
| Task success (report ready for human approval) | 5/5 (100%) |
| Factual correctness (all 6 event counts correct, in runs that produced a report) | 5/5 (100%) |
| Correct screening (3 include, 4 exclude, 1 needs review) | 5/5 (100%) |
| Critic PASS (runs that produced a report) | 5/5 (100%) |
| Constraint: nothing emailed before approval | 8/8 (100%) |

## 2. Latency

Normal runs that completed, excluding the time a human takes to approve. The slowest run can include loading the embedding model for the first time.

| Measurement | Median | Fastest | Slowest |
|---|---|---|---|
| **End to end** | 20.41 s | 9.94 s | 59.50 s |
| Search (FAISS RAG) | 0.07 s | 0.06 s | 14.45 s |
| Eligibility | 0.01 s | 0.00 s | 0.02 s |
| Summarizer | 9.77 s | 5.60 s | 28.05 s |
| Critic | 14.55 s | 2.19 s | 16.87 s |

## 3. Reliability

| Metric | Result |
|---|---|
| Failure rate, normal runs | 0/5 (0%) |
| Failures caused by Gemini 503 'high demand' | not measured |
| Failed runs that stopped safely (no report offered, no email) | not measured |
| Retries during normal runs | 7 |
| Critic revisions during normal runs | 2 |
| Recovery rate after an injected Gemini 503 | 3/3 (100%) |

## 4. Cost

Token counts are the ones reported by the Gemini API for successful calls.

| Metric | Average per completed workflow |
|---|---|
| Gemini calls | 2.8 |
| Input tokens | 4,187 |
| Output tokens | 1,220 |
| Total tokens | 5,407 |
| API cost as run | 0 (Gemini free tier). On a paid plan: tokens x the provider's current price |

## Scope of these numbers

- Small sample, one question, one machine, one day. They show how the system behaves; they are not a benchmark.
- Live PubMed is excluded so that the input is identical in every run.
- Recovery is measured for a single transient failure. Failed calls rotate through the configured backup models, 3 attempts per model. If every model stays unavailable, the run stops safely.
