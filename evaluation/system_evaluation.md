# System evaluation: quality, latency, reliability, cost

Generated 2026-12-16T19:29:25+05:30 by `python evaluation/run_system_evaluation.py`.
Real runs against `gemini-3.5-flash-lite` on the 8 synthetic abstracts: 5 normal runs and 3 runs with one injected Gemini 503. Every run stopped at human approval; no email was sent.

## 1. Quality

| Metric | Result |
|---|---|
| Task success (report ready for human approval) | 2/5 (40%) |
| Factual correctness (all 6 event counts correct, in runs that produced a report) | 2/2 (100%) |
| Correct screening (3 include, 4 exclude, 1 needs review) | 5/5 (100%) |
| Critic PASS (runs that produced a report) | 2/2 (100%) |
| Constraint: nothing emailed before approval | 8/8 (100%) |

## 2. Latency

Normal runs that completed, excluding the time a human takes to approve. The slowest run can include loading the embedding model for the first time.

| Measurement | Median | Fastest | Slowest |
|---|---|---|---|
| **End to end** | 42.48 s | 9.44 s | 75.53 s |
| Search (FAISS RAG) | 32.25 s | 0.02 s | 64.48 s |
| Eligibility | 0.01 s | 0.00 s | 0.01 s |
| Summarizer | 8.82 s | 8.07 s | 9.58 s |
| Critic | 1.30 s | 1.29 s | 1.31 s |

## 3. Reliability

| Metric | Result |
|---|---|
| Failure rate, normal runs | 3/5 (60%) |
| Failures caused by Gemini 503 'high demand' | 3/3 (100%) |
| Failed runs that stopped safely (no report offered, no email) | 5/5 (100%) |
| Retries during normal runs | 9 |
| Critic revisions during normal runs | 0 |
| Recovery rate after an injected Gemini 503 | 1/3 (33%) |

## 4. Cost

Token counts are the ones reported by the Gemini API for successful calls.

| Metric | Average per completed workflow |
|---|---|
| Gemini calls | 2.0 |
| Input tokens | 2,632 |
| Output tokens | 800 |
| Total tokens | 3,432 |
| API cost as run | 0 (Gemini free tier). On a paid plan: tokens x the provider's current price |

## Scope of these numbers

- Small sample, one question, one machine, one day. They show how the system behaves; they are not a benchmark.
- Live PubMed is excluded so that the input is identical in every run.
- Recovery is measured for a single transient failure. A long outage exhausts the 3 attempts and the run stops safely. The injected failure uses up one of those 3 attempts, so real 503s in the same run also count against it.
