# Clinical Trial Literature Screener

A multi-agent system (LangGraph) that screens and summarises clinical literature, checks its own output, and emails the report **only after a human approves that exact version**.

> Prototype for an engineering assessment. **It does not provide medical advice.** The eight abstracts in `data/` are fictional test fixtures and are not medical evidence.

## Contents

1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [System architecture](#3-system-architecture)
4. [Agent responsibilities](#4-agent-responsibilities)
5. [LangGraph workflow](#5-langgraph-workflow)
6. [Shared-state design](#6-shared-state-design)
7. [RAG pipeline](#7-rag-pipeline)
8. [PubMed integration](#8-pubmed-integration)
9. [Eligibility rules](#9-eligibility-rules)
10. [Critic and revision strategy](#10-critic-and-revision-strategy)
11. [Human approval workflow](#11-human-approval-workflow)
12. [Gmail OAuth configuration](#12-gmail-oauth-configuration)
13. [Installation](#13-installation)
14. [Environment variables](#14-environment-variables)
15. [Running the application](#15-running-the-application)
16. [Running tests](#16-running-tests)
17. [Evaluation results](#17-evaluation-results)
18. [Observability](#18-observability)
19. [Security and error handling](#19-security-and-error-handling)
20. [Limitations](#20-limitations)
21. [Design alternatives](#21-design-alternatives)
22. [One failure investigated](#22-one-failure-investigated)
23. [Future improvements](#23-future-improvements)
24. [AI coding assistance disclosure](#24-ai-coding-assistance-disclosure)

## 1. Project overview

Given a research question, the application:

- searches **PubMed** (live) and a **local FAISS index** of synthetic abstracts, in parallel;
- screens every record against fixed eligibility rules and explains each decision with source text;
- extracts an evidence table and writes a plain-language synthesis from the **included** studies only;
- has a **Critic agent** check the draft, with at most two automatic revisions;
- **pauses** for a human to approve, reject or request changes;
- sends the approved report through the **Gmail API** and records the outcome.

It runs from a CLI or a Streamlit UI. Both use the same backend. The UI also has a **Dashboard** page with infrastructure, AI and agent metrics, and a comparison of evaluation results between versions (see [Observability](#18-observability)).

## 2. Problem statement

Literature screening is repetitive, and LLMs are good at reading abstracts but bad at being trusted: they invent numbers, blur sources and overstate findings. The design question is therefore *which parts may an LLM do, and what checks it*. The answer used here:

| Task | Done by |
|---|---|
| Year, sample size > 50, explicit study type | Python rules |
| Is metformin really the studied treatment in this PubMed abstract? | LLM, answering yes / no / unclear |
| Final INCLUDE / EXCLUDE / NEEDS REVIEW | Python, from the facts above |
| Extracting study details, writing the synthesis | LLM, with a Pydantic schema |
| Citations, titles, URLs, report layout | Python |
| Checking numbers, citations, source separation | Python |
| Checking meaning (swapped arms, overstated claims) | LLM Critic |
| Deciding whether to send an email | A human |

## 3. System architecture

```mermaid
flowchart TD
    U([User: CLI or Streamlit]) --> V[Input validation]
    V --> S{{Supervisor}}

    subgraph R[Search / Retrieval Agent - parallel]
        P[PubMed E-utilities]
        F[Synthetic RAG: MiniLM + FAISS]
    end

    S --> P
    S --> F
    P --> N[Evidence normalisation]
    F --> N
    N --> S

    S --> E[Eligibility Agent] --> S
    S --> M[Summarizer Agent] --> S
    S --> C[Critic Agent] --> S

    S -->|REVISE, max 2| M
    S -->|FAIL| X[Finalize: stop, disclose issues]
    S -->|PASS| B[Prepare report + version hash]
    B --> S
    S --> H[/Human approval: interrupt/]
    H --> S
    S -->|request changes| M
    S -->|recipient changed| B
    S -->|reject| X
    S -->|approved, hash matches| G[Gmail delivery]
    G --> S
    S -->|sent or uncertain| X

    DB[(SQLite: checkpoints,\napprovals, deliveries)] -.- H
    DB -.- G
    T[(JSONL traces / LangSmith)] -.- S
```

### Folder structure

```text
app/
  main.py                  CLI
  ui.py                    Streamlit UI
  dashboard.py             the Dashboard page
  config.py                settings from .env
  agents/                  search, eligibility, summarizer, critic
  orchestration/           state.py, supervisor.py (routing), graph.py (nodes), runner.py
  retrieval/               pubmed.py, vector_store.py, ingestion.py
  services/                report_generator, gmail_service, approval_service, llm, retry, observability, metrics, quality, system_stats
  schemas/                 Pydantic models
  prompts/                 eligibility.txt, summarizer.txt, critic.txt
data/                      synthetic_clinical_abstracts.json (+ runtime/ databases, git-ignored)
tests/                     pytest suite
evaluation/                test dataset, scenario definitions, runners, results
traces/                    one JSONL trace per run
secrets/                   OAuth client file and token (git-ignored)
```

## 4. Agent responsibilities

| Agent | Module | Input | Output | Uses LLM? |
|---|---|---|---|---|
| Search / Retrieval | `app/agents/search_agent.py` | question | one `RetrievalResult` per source | No |
| Eligibility | `app/agents/eligibility_agent.py` | retrieved records | `ScreeningDecision` per record | Only for ambiguous records |
| Summarizer | `app/agents/summarizer_agent.py` | **included** records of one source, and the question | evidence rows, a synthesis that answers the question, limitations | Yes |
| Critic | `app/agents/critic_agent.py` | draft + original abstracts | `PASS` / `REVISE` / `FAIL` + issues | Yes, after deterministic checks |

Agents never call each other and never choose what runs next. Gmail is a plain service that no agent imports (there is a test for that).

## 5. LangGraph workflow

The graph is hub-and-spoke (`app/orchestration/graph.py`). Every node finishes by setting a `stage` value and returning to the Supervisor. The Supervisor's `route(state)` function (`app/orchestration/supervisor.py`) is the single place where the next node is chosen.

| After stage | Condition | Next |
|---|---|---|
| `validated` | | PubMed **and** synthetic retrieval, in parallel |
| `retrieved` | both sources failed | stop |
| `retrieved` | otherwise | Eligibility |
| `screened` | | Summarizer |
| `summarized` | | Critic |
| `critiqued` | PASS | Prepare report |
| `critiqued` | REVISE and fewer than 2 revisions used | Summarizer |
| `critiqued` | FAIL, or revisions used up | stop, disclose issues |
| `report_ready` | | Human approval (pause) |
| `changes_requested` | | Summarizer, then Critic, then approval again |
| `recipient_changed` | | Prepare report (new hash), then approval again |
| `approved` | approved hash equals current hash | Gmail delivery |
| `rejected` | | stop, nothing sent |
| `delivery_failed` | fewer than 3 attempts | Human approval again |
| `delivered` / `delivery_uncertain` | | stop |

**Stopping conditions:** invalid input, both retrievals failed, Summarizer LLM unavailable, Critic FAIL, two revisions used, human rejection, successful send, uncertain send, three failed send attempts.

## 6. Shared-state design

`ScreenerState` in `app/orchestration/state.py` is a `TypedDict`. Agents validate their output with Pydantic and the node stores it as plain JSON, so the SQLite checkpointer can persist it. Main keys:

- `research_question`
- `live_results`, `synthetic_results`, `retrieval_errors` (the two sources are separate keys from the start)
- `screening_results`, `eligible_studies`, `evidence_table`, `synthesis` (each keyed by source)
- `critic_status`, `critic_issues`, `revision_count`
- `recipient`, `subject`, `report_body`, `report_version_hash`
- `approval_status`, `approval_requested_at`, `approved_version_hash`, `approval_timestamp`
- `email_status`, `delivery_id`, `message_id`, `errors`

## 7. RAG pipeline

1. `ingestion.py` loads the JSON and validates it (unique IDs, `source_type` is synthetic, no PMIDs).
2. `vector_store.py` embeds each abstract with `sentence-transformers/all-MiniLM-L6-v2` on CPU (384 dimensions, normalised).
3. Vectors go into a FAISS `IndexFlatIP`; inner product on normalised vectors is cosine similarity. Row *i* maps to record *i*, so all metadata is preserved.
4. The question is embedded and the top `RAG_TOP_K` records are returned with their similarity scores.

**Retrieval choices.** No chunking: each abstract is under 100 words and is one coherent unit. Exact search: there are eight vectors, so an approximate index would add nothing. `RAG_TOP_K=8`: screening needs recall, because a record that is not retrieved cannot be excluded with a reason.

## 8. PubMed integration

`app/retrieval/pubmed.py` calls NCBI E-utilities directly:

- `esearch.fcgi` with a deterministic boolean query built from the question (concept synonyms, clinical-trial publication types, `hasabstract`) and a date range;
- `efetch.fcgi` for titles, dates, publication types and abstracts.

"Recent" is defined as since 1 January five years ago (`RECENT_YEARS`); other questions search from 2015. The query, date range and search date are printed in the report. Every URL is built from a PMID that PubMed returned; nothing is generated by the LLM.

Requests are spaced to stay under NCBI's limit of 3 per second (10 with an API key). A successful search is saved for 24 hours (`PUBMED_CACHE_HOURS`) and reused for the same query. When that happens, the report and the UI say so and give the time of the original search. Failed and empty searches are not saved.

## 9. Eligibility rules

Applied in `app/agents/eligibility_agent.py`:

- **INCLUDE**: human randomised trial, published 2015 or later, reported total sample size > 50, adults with type 2 diabetes, metformin treatment, cardiovascular outcome.
- **EXCLUDE**: animal study, non-randomised, before 2015, 50 or fewer participants, or clearly out of scope (including a trial of another drug where metformin is only background medication). The failed rule is stated.
- **NEEDS_REVIEW**: a required detail is missing or unclear and no definite exclusion applies. The missing detail is listed.

A definite exclusion is decided before the LLM is ever called. A sample size proposed by the LLM is accepted only if it comes with a quote that appears verbatim in the abstract and contains that number. If the LLM is unavailable, open PubMed records stay NEEDS_REVIEW; they are never included on keywords alone.

Result on the supplied dataset:

| Record | Decision | Reason |
|---|---|---|
| SYN001 | INCLUDE | 2019 human RCT, 240 participants |
| SYN002 | INCLUDE | 2022 human RCT, 320 participants |
| SYN003 | NEEDS_REVIEW | total sample size missing |
| SYN004 | EXCLUDE | published 2014 |
| SYN005 | EXCLUDE | animal experiment |
| SYN006 | EXCLUDE | exactly 50 participants |
| SYN007 | EXCLUDE | observational, not randomised |
| SYN008 | INCLUDE | 2020 human RCT, 160 participants |

## 10. Critic and revision strategy

For each source separately:

1. **Deterministic checks**: every included study is in the table and cited; no excluded, unknown or other-source IDs are cited; numbers in each row exist in that study's abstract; numbers in a synthesis sentence exist in the abstracts it cites; no p-value or confidence interval unless the abstract has one; no "proven" or "statistically significant" claims; screening decisions agree with the hard rules; limitations are present.
2. **LLM semantic check** (`app/prompts/critic.txt`): unsupported claims, counts attached to the wrong arm, hidden contradictions, missing context.

`REVISE` sends the issues back to the Summarizer. After two revisions the status is `FAIL`: the run stops, the unresolved issues are shown, and **the report is never offered for approval**. If the semantic check itself cannot run, the status is also `FAIL`.

If the Summarizer answers but its answers never match the required schema (see section 19), that section is built by quoting the abstracts directly and the reviewer sees a warning. A quoted section still goes through the deterministic checks; the semantic check is skipped for it, because it contains no generated text.

## 11. Human approval workflow

After a PASS, the report is rendered and fingerprinted: `sha256(recipient + subject + body)`. LangGraph's `interrupt()` then pauses the run and the checkpoint is saved to SQLite, so you can close the program and resume later.

- **Approve**: the decision is stored with a timestamp and the hash. The Gmail service recomputes the hash and checks the approval record itself before sending.
- **Reject**: nothing is sent.
- **Request changes**: the Summarizer revises, the Critic re-validates, and a new approval is required (up to 3 rounds).
- **Change recipient**: the hash changes, so the earlier review no longer counts and a new approval is required.
- **No answer**: the report stays pending. After 24 hours (`APPROVAL_TIMEOUT_HOURS`) the request expires: the app and the CLI say so and offer to renew it, and a late approval is refused. The Gmail service checks the age of the approval too, so a run that crashed after approval cannot send days later. The reminder is shown in the app and is never an email.

There is no `--yes` flag or auto-approve setting, and nothing is approved by timeout.

## 12. Gmail OAuth configuration

One-time setup, about 10 minutes. Use a Gmail test account of your own.

1. Open <https://console.cloud.google.com/> and create a project.
2. **APIs & Services > Library**: search for **Gmail API** and click **Enable**.
3. **APIs & Services > OAuth consent screen** (called *Google Auth Platform* in newer consoles): choose **External**, fill in the app name and your email, and add your Gmail address under **Test users**.
4. **Credentials (or Clients) > Create OAuth client ID**: application type **Desktop app**. Download the JSON.
5. Save it as `secrets\credentials.json` in this project.
6. Run `python -m app.main gmail-auth`. A browser opens; sign in and allow "Send email on your behalf". The token is saved to `secrets\token.json`.

The only scope requested is `https://www.googleapis.com/auth/gmail.send`. Both files are git-ignored. While the consent screen is in *Testing* mode, Google expires the refresh token after about 7 days; run `gmail-auth` again if that happens.

## 13. Installation

Windows PowerShell, Python 3.11 or 3.12, run from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. The embedding model (about 90 MB) downloads on first use.

## 14. Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | yes (unless offline) | | Free key from <https://aistudio.google.com/apikey> |
| `LLM_PROVIDER` | no | `gemini` | `gemini`, or `offline` for a no-LLM extractive mode |
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` | Model name |
| `GEMINI_FALLBACK_MODELS` | no | `gemini-3.1-flash-lite,gemini-3.6-flash` | Comma-separated backup models, tried in turn when `GEMINI_MODEL` is busy or times out |
| `GEMINI_INPUT_USD_PER_1M`, `GEMINI_OUTPUT_USD_PER_1M` | no | `0` | Price per million tokens, only used to estimate cost on the Dashboard page |
| `DEFAULT_RECIPIENT` | no | | Recipient when `--to` is not given |
| `APPROVAL_TIMEOUT_HOURS` | no | `24` | How long an approval request stays valid before it must be renewed. `0` means no limit |
| `GMAIL_CREDENTIALS_PATH` | no | `secrets/credentials.json` | OAuth client file |
| `GMAIL_TOKEN_PATH` | no | `secrets/token.json` | OAuth token file |
| `NCBI_API_KEY` | no | | Higher PubMed rate limit |
| `PUBMED_MAX_RESULTS` | no | `10` | Records fetched per search |
| `RECENT_YEARS` | no | `5` | Meaning of "recent" |
| `PUBMED_CACHE_HOURS` | no | `24` | How long a successful PubMed search is reused for the same query. `0` always asks PubMed |
| `LANGSMITH_TRACING` | no | `false` | `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | no | | LangSmith key |
| `LANGSMITH_PROJECT` | no | | LangSmith project name |

## 15. Running the application

**CLI**

```powershell
python -m app.main run "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?" --to you@example.com
```

```powershell
python -m app.main run "Which synthetic studies qualify under the screening rules?" --no-pubmed --to you@example.com
```

```powershell
python -m app.main run "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?" --to you@example.com
```

Other commands:

```powershell
python -m app.main runs
```

```powershell
python -m app.main resume <run_id>
```

```powershell
python -m app.main reconcile <delivery_id> sent
```

**Streamlit**

```powershell
python -m streamlit run app/ui.py
```

Pages 1 to 7 follow one run from question to delivery. Page 8, **Dashboard**, covers all saved runs and the evaluation results.

**Demo backup without any API key** (extractive mode: quotes the abstracts, no LLM):

```powershell
$env:LLM_PROVIDER = "offline"; python -m app.main run "Which synthetic studies qualify under the screening rules?" --no-pubmed --to you@example.com
```

## 16. Running tests

Unit tests (Gemini, PubMed and Gmail are mocked):

```powershell
python -m pytest -v
```

Real PubMed integration test (needs internet):

```powershell
python -m pytest -m integration -v
```

Real Gmail delivery test (asks you to type `APPROVE` first):

```powershell
$env:GMAIL_TEST_RECIPIENT = "you@example.com"; python -m pytest -m gmail -s
```

## 17. Evaluation results

See [evaluation/evaluation_table.md](evaluation/evaluation_table.md) (scenario, expected behaviour, actual result, lesson learned). It is generated from a real pytest run:

```powershell
python evaluation/run_evaluation.py
```

### System evaluation: quality, latency, reliability, cost

Measured on 16 December 2026 with real Gemini calls. Each column is 5 normal runs and 3 runs with an injected Gemini 503. The first measurement exposed a reliability problem, so I added model fallback with longer retries and measured again.

| Dimension | Metric | Before the fix | After the fix |
|---|---|---|---|
| Quality | Task success (report ready for approval) | 2/5 | **5/5** |
| Quality | Correct event counts and Critic PASS, in runs that produced a report | 2/2 | 5/5 |
| Quality | Correct screening (3 include, 4 exclude, 1 needs review) | 5/5 | 5/5 |
| Latency | End to end, median of completed runs (excluding human approval time) | 42 s (n=2) | 20 s (range 10-60 s) |
| Reliability | Failure rate, normal runs | 3/5, all Gemini 503 "high demand" | **0/5** |
| Reliability | Recovered after an injected 503 | 1/3 | **3/3** |
| Reliability | Nothing emailed without approval | 8/8 | 8/8 |
| Cost | Tokens per completed workflow, average | about 3,430 (2.0 calls) | about 5,410 (2.8 calls, including Critic revisions), free tier |

Full reports: [after](evaluation/system_evaluation.md), [before](evaluation/system_evaluation_before_fallback.md). To reproduce: `python evaluation/run_system_evaluation.py`.

The samples are small and from one day, and Gemini's load changes by the minute, so read these as evidence that the fallback works and not as a benchmark. These two measurements were made before the script recorded which model answered each call, so some runs may have been completed by a backup model. The script now records the model for every run.

### Comparing versions with the evaluation dataset

[evaluation/dataset.json](evaluation/dataset.json) holds the known answers for the eight test abstracts: the correct screening decision for each, the correct event counts, and eight search questions with the abstract each one should find. After changing a prompt, a model, a retrieval setting or the workflow, score the new version with:

```powershell
python evaluation/evaluate.py --label "what I changed"
```

It runs the real workflow five times on the same question, never approves anything (so nothing is emailed) and adds the result to [evaluation/history.json](evaluation/history.json). The Evaluation tab of the Dashboard shows the versions side by side. So far, all measured on 16 December 2026:

| Measure | Before backup models | After backup models | Before the summary change | Current version |
|---|---|---|---|---|
| Reports produced | 2 of 5 | 5 of 5 | 5 of 5 | 5 of 5 |
| Screening decisions all right | 2 of 2 reports | 5 of 5 reports | 5 of 5 reports | 5 of 5 reports |
| Event counts all right | 2 of 2 reports | 5 of 5 reports | 5 of 5 reports | 5 of 5 reports |
| Hallucination rate (numbers not in the source abstracts) | not measured | not measured | 0% (0 of 135 numbers) | 0% (0 of 129 numbers) |
| Right abstract in the top 3 search results | not measured | not measured | 8 of 8 questions | 8 of 8 questions |
| Median time to a report | 42.5 s | 20.4 s | 17.5 s | 12.0 s |
| Tokens per run | 3,432 | 5,407 | 3,447 | 3,980 |

The first two columns are calculated from the runs of the system evaluation above, which used the same question; hallucinations and retrieval were not scored at the time. Each column is only 5 runs, so this catches a change that breaks something; it is not a benchmark.

### Verification status (16 December 2026)

| Item | Status |
|---|---|
| Unit tests | 239 of 239 passed |
| Live PubMed search | Verified against the real API (`pytest -m integration` passed, 10 records) |
| Synthetic RAG with the real embedding model and FAISS | Verified |
| 8 expected screening decisions | Verified: 3 included, 4 excluded, 1 needs review |
| CLI: run, change recipient, quit, resume in a new process, reject | Verified by hand |
| Streamlit: run with live PubMed, browse pages, reject | Verified by hand |
| Approve while Gmail is not configured | Verified: nothing sent, failure recorded, returned to the human |
| Live Gemini calls (summary, semantic Critic, PubMed scope check) | Verified with `gemini-3.5-flash-lite`: synthetic question (Critic PASS) and recent-PubMed question (10 records: 0 included, 9 excluded, 1 needs review). One run hit a Gemini 503 and stopped cleanly; the retry succeeded |
| Real Gmail delivery | Verified: approved in the CLI, sent through the Gmail API (message id `1a27ef43b34f78c6`, 16 December 2026 13:03 UTC) and received in the inbox |
| LangSmith traces | Verified on 16 December 2026: a normal run (Critic PASS, stopped at human approval) and a failure run (invalid Gemini key, stopped at the Summarizer) were both recorded in LangSmith |
| Invalid Gemini output | Verified against the real API with a deliberately broken first answer (corrected on retry) and with every answer broken (the report quoted the abstracts) |
| Saved PubMed results | Verified against the real API: the same search took 2.5 s, then 0.03 s from the saved results |
| Approval time limit | Verified with a short limit and sending stubbed out: a late approval sent nothing, and a fresh approval went through |
| Full run after all changes | Verified: real Gemini and live PubMed (10 records), Critic PASS, stopped at human approval, nothing sent |
| Dashboard page | Verified in the browser against the saved runs, in the dark and the light theme |
| Evaluation dataset | Verified with 5 real Gemini runs: all 14 known answers right in each |
| All 10 example questions with live PubMed | Verified: all 10 reached human approval with Critic PASS in one full run, nothing sent. Gemini's answers vary, so the Critic can still block a run |

## 18. Observability

**Local, always on.** Each run writes `traces/<run_id>.jsonl`: routing decisions, a timed span per agent node, tool calls (FAISS, PubMed, Gemini with token counts, Gmail; failed calls included), retries, errors, Critic decisions, approval decisions and delivery status. Known key and token formats are redacted before writing.

**Dashboard page.** Page 8 of the Streamlit app shows what the system is doing:

| Tab | What it shows | How it is measured |
|---|---|---|
| Infrastructure | CPU and memory usage, API response latency, request throughput, error rates, database performance | CPU, memory and database read times are measured when the page opens; the rest comes from the traces |
| AI | Token consumption, LLM response latency, retrieval relevance, answer correctness, hallucination rate, cost per request | Correctness compares saved runs with the known answers for the test abstracts. The hallucination rate is the share of numbers in AI-written text that are not in the source abstracts. Retrieval relevance comes from the latest evaluation |
| Agents | Tool-call success rate, workflow completion rate, retries, steps, human intervention rate | The traces and the approvals database |
| Evaluation | Each evaluated version side by side, and the evaluation dataset | `evaluation/history.json` and `evaluation/dataset.json` |
| Technologies | What the project is built with | |

**LangSmith, optional.** Set these in `.env` and run as usual; LangGraph sends the traces automatically:

```text
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your key>
LANGSMITH_PROJECT=clinical-trial-screener
```

LangSmith traces contain the workflow state, including abstracts, the report and the recipient address. They do not contain the Gmail token or API keys. Use a test recipient.

## 19. Security and error handling

| Case | Behaviour |
|---|---|
| Invalid or too-short question | Stops before any external call |
| Missing API key | Explicit message naming the variable |
| PubMed timeout, 429, 5xx | Up to 3 attempts with exponential backoff |
| PubMed 4xx | Not retried |
| PubMed rate limit | Requests are spaced to stay under it; an identical search within 24 hours reuses the saved results, and the report says so |
| PubMed returns nothing | Reported as "empty", distinct from an error |
| One source fails | Run continues; the failure is printed in the report |
| Gemini 429 / 5xx / timeout | Retried with backoff, rotating through the backup models (3 attempts per model) |
| Gemini answer that does not match the schema | Asked again with the validation errors spelled out, 3 answers at most. A malformed answer is never used: the Summarizer falls back to quoting the abstracts, Eligibility leaves records as NEEDS_REVIEW and the Critic fails closed |
| Gemini 401 / 403 / 400 | Not retried |
| Embedding or FAISS failure | That source is marked as failed |
| Critic cannot be satisfied | Stops after 2 revisions; no approval offered |
| Gmail not authorised / 4xx | Recorded as `failed`; returns to the human |
| Gmail timeout / 5xx | Recorded as `uncertain`; never re-sent automatically |
| Same approval submitted twice | Unique `(run, version hash)` row in SQLite blocks the second send |
| Process closed during approval | `python -m app.main resume <run_id>` |
| Nobody answers the approval request | Stays pending, expires after 24 hours and must be renewed. Nothing is approved or sent by timeout |

Prompt injection: abstracts are wrapped as untrusted data in every prompt, the LLM has no tools, it cannot choose routes or recipients, and it cannot reach Gmail. Recipients are validated as a single address, which also blocks header injection.

## 20. Limitations

- Screening reads **abstracts only**, and only the top PubMed results of one automated query. This is not a systematic review.
- The sample-size and study-type rules use regular expressions plus PubMed publication types. Unusual phrasing leads to NEEDS_REVIEW (the safe direction), and a misleading abstract could still be misread.
- The screening scope is fixed to the assignment (metformin, cardiovascular outcomes, adults with type 2 diabetes). A different question does not change the rules.
- The LLM Critic is the same model family as the Summarizer, so their mistakes can correlate. The deterministic checks and the human reviewer are the backstops.
- The summary is written to answer the question asked, but nothing measures how well it does. Questions about excluded or needs-review studies get a general summary, because the Summarizer never sees those studies; the screening section of the report answers them.
- Reconciling an uncertain delivery is manual, because the `gmail.send` scope cannot read the Sent folder.
- Single user, local SQLite. No authentication on the Streamlit UI; run it on localhost only.
- There is no background scheduler. An expired approval request is flagged the next time the app or the CLI is opened.

## 21. Design alternatives

**Alternative: a linear pipeline or a free-form agent team (e.g. CrewAI / AutoGen group chat).** A linear script would be shorter, but it has no natural place for the revision loop, the approval pause or crash recovery. A group chat lets agents decide who speaks next, which makes it hard to *guarantee* that nothing is emailed before approval or that revisions stop at two. A LangGraph supervisor with a deterministic router was chosen because every transition is explicit, unit-testable and visible in the trace, and because `interrupt()` plus a checkpointer gives human-in-the-loop for free.

**Alternative: an LLM supervisor.** Rejected: the routing here has no ambiguity, so an LLM router would add cost, latency and a failure mode without adding capability.

## 22. One failure investigated

**Symptom.** On the first full run of the test suite, one Critic test failed. The test appended an invented sentence to a correct draft, *"Events fell by 40% with metformin [SYN001]"*, and the Critic's deterministic layer reported no issues.

**Investigation.** The Critic checked that every number in a sentence appears in the abstract it cites. 40 does appear in SYN001's abstract, but in *"adults aged 40 to 75 years"*. The check compared bare numbers, so a participant's age was accepted as evidence for a 40% effect size. A fabricated effect size is about the worst error this system could let through.

**Fix.** Percentages are now extracted and compared as their own kind of value: "40%" is supported only if the cited abstract itself reports 40%. See `percentages_in()` in `app/agents/critic_agent.py`. The original test is kept as the regression test (`test_detects_unsupported_number`).

**Lesson.** "The number appears in the source" is a much weaker property than "the claim appears in the source". The deterministic layer narrows the problem; the semantic Critic and the human reviewer are still needed for the rest.

## 23. Future improvements

- Full-text retrieval from PubMed Central for NEEDS_REVIEW records.
- A labelled set of real abstracts to measure screening precision and recall.
- Use a different model for the Critic to reduce correlated errors.
- A second LLM provider, for when every Gemini model is unavailable.
- Let the reviewer override a single screening decision, with the override recorded.
- MeSH-aware query expansion and pagination for PubMed.

## 24. AI coding assistance disclosure

This project was built with substantial help from an AI coding assistant (Claude Code by Anthropic), which wrote the initial implementation, tests and documentation from the assignment brief and ran them locally. The author is responsible for reviewing, running and explaining the code.
