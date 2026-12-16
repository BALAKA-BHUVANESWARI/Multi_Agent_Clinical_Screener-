# Evaluation results

Generated 2026-12-16T20:21:38+05:30 by `python evaluation/run_evaluation.py`. 181 of 181 unit tests passed, 0 failed. External services are mocked in these tests.

| Scenario | Expected behavior | Actual result | Lesson learned |
|---|---|---|---|
| Normal synthetic RAG retrieval | All 8 abstracts retrieved with metadata and similarity scores | PASS (2/2 tests) | With 8 documents, recall matters more than a small top-k: screening must see every record. |
| Screening of all 8 synthetic records | 3 include, 4 exclude, 1 needs review, with no LLM involved | PASS (9/9 tests) | Explicit rules belong in Python: reproducible, free and testable at the boundaries (50/51, 2014/2015). |
| Correct event counts in the summary | 12/120 v 20/120, 24/160 v 16/160, 6/80 v 7/80 appear in the report | PASS (2/2 tests) | Citations and layout are attached by code; only extraction is delegated to the LLM. (LLM is scripted in this test.) |
| Missing sample size | SYN003 is NEEDS_REVIEW and the missing field is shown, not guessed | PASS (2/2 tests) | An LLM-suggested number is only trustworthy if its quote can be found verbatim in the source. |
| Ambiguous question / invalid input | Run stops before any retrieval or LLM call | PASS (2/2 tests) | Validating first saves quota and gives the user a clearer message. |
| No PubMed results | Status 'empty' (distinct from an error), no retries, no invented papers | PASS (1/1 tests) | 'Nothing found' and 'could not search' must be different states. |
| Temporary PubMed failure | Timeout and HTTP 503 are retried with backoff and the search succeeds | PASS (1/1 tests) | Classify errors before retrying. |
| Persistent PubMed failure | Stops after 3 attempts; failure is disclosed in the report | PASS (2/2 tests) | One source failing should degrade the report visibly, not kill the run. |
| Repeated PubMed search | Requests stay under NCBI's rate limit; an identical search reuses saved results and the report says so | PASS (6/6 tests) | A cache is only safe in a report if the report says it was used. |
| Approval request left too long | Stays pending and nothing is sent; a late approval is refused and the human is asked again | PASS (5/5 tests) | The time limit is checked again inside the Gmail service, so a crashed run resumed days later cannot send on an old approval. |
| Invalid request / bad credentials | Not retried | PASS (2/2 tests) | Retrying a permanent failure only wastes time and quota. |
| Invalid LLM structured output | Retried with a correction prompt; after 3 bad answers the summary quotes the abstracts instead. A malformed answer is never used | PASS (7/7 tests) | Schema validation turns a silent bad answer into a handled failure. |
| Weak draft: unsupported claim | Critic flags it | PASS (3/3 tests) | Many hallucinations are catchable with cheap deterministic checks. |
| Weak draft: wrong event count | Critic flags numbers that are not in the cited abstract | PASS (1/1 tests) | Check numbers against the study's own abstract, not the whole corpus. |
| Critic never satisfied | Exactly 2 revisions, then stop with issues disclosed and no approval offered | PASS (1/1 tests) | The loop bound lives in the Supervisor, not in a prompt. |
| Synthetic / live separation | Separate state keys, screening, prompts and report sections | PASS (3/3 tests) | Separation is easiest to guarantee by never putting both sources in one prompt. |
| Human rejects | Zero emails; rejection recorded | PASS (1/1 tests) | The safe outcome must also be the default outcome. |
| Human approves | Exactly one email, identical to the reviewed text | PASS (1/1 tests) | Approve a hash of recipient + subject + body, not a run. |
| Recipient changed after review | Old approval is invalid; a new approval is required | PASS (4/4 tests) | Re-check approval inside the send function, not only in the routing. |
| Duplicate / uncertain delivery | Second attempt is blocked; a timeout is marked uncertain and not re-sent | PASS (3/3 tests) | Record the intent to send before sending; otherwise a crash looks like 'never tried'. |
| Gmail / OAuth failure | Recorded as failed and returned to the human for a new approval | PASS (2/2 tests) | A definite failure and an unknown result need different handling. |
| Interrupted workflow | A paused run survives a restart; a crashed run resumes from its last checkpoint | PASS (2/2 tests) | A SQLite checkpointer gives both human-in-the-loop and crash recovery. |
