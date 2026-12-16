# Friday presentation

## Before you walk in (5 minutes)

1. `cd D:\Clinical_Screener` and activate the venv: `.\.venv\Scripts\Activate.ps1`
2. Check that `DEFAULT_RECIPIENT` in `.env` is your own address (the demo command below has no `--to`). Do one full run at home first, so the Gmail token is fresh.
3. Open three things: a PowerShell window, your Gmail inbox, and `app\orchestration\supervisor.py` in an editor.
4. If Gemini is rate-limited on the day: `$env:LLM_PROVIDER = "offline"` and say so out loud. Screening, approval and Gmail still work; the synthesis becomes verbatim quotes.
5. Start a **fresh run** in the demo. An approval request expires after 24 hours, so a report you prepared earlier will offer "Renew" where you expect "Approve".
6. To show the Dashboard, run `python -m streamlit run app/ui.py` in a second PowerShell window and leave it open on **8. Dashboard**.

## Seven-minute script

### 0:00 - 0:45  The problem
"This screens clinical literature and emails a summary. The hard part isn't calling an LLM. LLMs invent numbers, blur sources and overstate results, and email can't be unsent. So I designed it around one question: what is the LLM allowed to do, and what checks it?"

### 0:45 - 2:00  The architecture
Show the diagram in the README.

"There are four agents and one Supervisor, on LangGraph. Search runs PubMed and a local FAISS index in parallel. Eligibility applies the rules. The Summarizer only ever sees included studies. The Critic checks the draft against the original abstracts. Agents never talk to each other: each one writes to shared state and hands back to the Supervisor, which is a plain Python function that picks the next step."

Show `route()` in `supervisor.py`. "This one function is the whole control flow. There is no path to Gmail except through `approved`, with a matching version hash."

### 2:00 - 4:15  Live demo
Run:

```powershell
python -m app.main run "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?"
```

While it runs, narrate the steps as they print. When the report appears, scroll and point at:

- the screening counts: **3 included, 4 excluded, 1 needs review**
- **SYN006**: "Exactly 50 participants. The rule says greater than 50, so it's out. That's a Python comparison, not a model's opinion."
- **SYN003**: "No sample size in the abstract. It doesn't guess; it asks for review."
- the three event counts: "12 versus 20, 24 versus 16, 6 versus 7. One favours metformin, one goes the other way, one is about even. The synthesis has to say mixed."
- the separate PubMed section, with the query, search date and real PMIDs.

### 4:15 - 5:30  Human approval and Gmail
"It has stopped. Nothing has been sent, and the state is saved in SQLite. I could close this window and resume tomorrow."

Press `4`, change the recipient to another address of yours, and show that it asks again. "I changed the recipient, so the version hash changed, so the old review doesn't count." Change it back, then press `1`.

Show the email arriving. "That's byte for byte the text I approved. The delivery is recorded with the Gmail message ID, and a unique row in the database stops a second send."

### 5:30 - 6:30  Testing and one failure
Show `evaluation\evaluation_table.md`. "Every scenario from the brief is a test: rejection sends nothing, approval sends once, the revision loop stops at two, a Gmail timeout is marked uncertain and not retried."

If you have 30 seconds, switch to the Dashboard and click through the tabs. "And I can see what happens inside it. Infrastructure: latency and error rate for each API. AI: tokens, correctness and hallucination rate. Agents: tool-call success, retries, how often a human stepped in. And Evaluation: after a change I run the same test again. Adding backup models took it from 2 reports out of 5 to 5 out of 5."

The completion and success rates on the Agents tab count every run on the laptop, so they look low. If anyone asks: "That includes every run from while I was building it, including failure tests and the runs from before I added backup models, when Gemini was overloaded. On the Evaluation tab, the current version is 5 out of 5."

Then tell the failure story from README section 22.

### 6:30 - 7:00  Limits and close
"It reads abstracts only, it's one PubMed query and not a systematic review, and the Critic shares a model family with the Summarizer so their errors can correlate. Next I'd build a labelled set of real abstracts and measure screening recall. Happy to take questions."

## Thirteen likely questions

**1. Why LangGraph and not CrewAI, AutoGen or a plain script?**
I needed guaranteed control flow, a bounded loop and a pause for a human that survives a restart. LangGraph has explicit edges, `interrupt()` and checkpointing. Group-chat frameworks let the agents decide who goes next, which is the wrong property when the last step sends an email.

**2. Your Supervisor doesn't use an LLM. Is it really an agent system?**
The four agents are the specialised workers; the Supervisor is the orchestrator. Routing here has no ambiguity, so an LLM router would add cost and a failure mode and nothing else. LLMs are used where there is language to interpret: scope, extraction and semantic critique.

**3. How do you stop hallucinated numbers?**
Three layers. The schema and prompt forbid them, the Critic checks in Python that each number appears in that study's own abstract, and a human reads the report. For sample sizes, an LLM-proposed number is rejected unless it comes with a verbatim quote containing it.

**4. What if the numbers are right but assigned to the wrong arm?**
A presence check would not catch that. That's why there is a second, semantic Critic pass that compares meaning, and why the human sees the table before anything is sent. It's a real residual risk.

**5. How is human approval actually enforced?**
Twice. The Supervisor only routes to Gmail after an approval with a matching hash. Then the Gmail service itself recomputes the hash of recipient, subject and body and checks the approval record in SQLite. A routing bug alone could not send an email.

**6. What if Gmail times out after you pressed send?**
I don't know whether it was sent, so I don't retry. The delivery row is written as `sending` before the call and marked `uncertain` on a timeout or 5xx. A human checks the Sent folder and runs `reconcile`.

**7. How do you handle prompt injection in an abstract?**
Abstracts are delimited as untrusted data. More importantly, the blast radius is small: the model has no tools, can't pick routes, can't set the recipient and can't call Gmail. The worst case is a bad draft, which still faces the Critic and a human.

**8. Why retrieve all 8 synthetic records? Isn't that not really RAG?**
It is real embedding search with similarity scores, but for screening, recall matters more than precision: a record that isn't retrieved can't be excluded with a reason. `RAG_TOP_K` is configurable and would be much smaller than the corpus at real scale.

**9. Why not pool the three trials into one effect estimate?**
They differ in outcome definition and follow-up (SYN008 is 12 months and excludes cardiovascular death from its endpoint). Pooling them would produce a number none of the sources supports.

**10. What would you change for production?**
Measure screening recall on a labelled dataset first. Then full-text retrieval, a different model for the Critic, Postgres for state, authentication on the UI and a proper review queue for NEEDS_REVIEW records.

**11. What if the LLM returns invalid JSON?**
Every answer is validated against a Pydantic schema. If it fails, the model is told which fields were wrong and asked again. If it still fails, the Summarizer quotes the abstracts instead and the reviewer sees a warning. A malformed answer is never used.

**12. What if nobody approves the report?**
It waits. After 24 hours the request expires and has to be renewed, because a week-old review shouldn't release an email today. Time never approves anything, and the Gmail service checks the age of the approval itself.

**13. How do you know a new prompt or model didn't make it worse?**
I keep an evaluation dataset: the correct decision and event counts for each test abstract, and search questions with the abstract each should find. One command runs the real workflow five times and scores it, and the Dashboard shows the result next to the earlier versions. It's small, so it catches regressions; it isn't a benchmark.

## The alternative architecture, in one breath

"I considered a linear pipeline. It's less code and fine for a happy path, but the revision loop, the approval pause and crash recovery all become hand-written state management. The supervisor graph gives me those three and makes each transition unit-testable."
