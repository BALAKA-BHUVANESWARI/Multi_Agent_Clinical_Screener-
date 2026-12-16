"""Streamlit interface. Display only: all logic lives in the same Workflow the CLI uses.

    streamlit run app/ui.py
"""

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.main import STEP_LABELS  # noqa: E402
from app.orchestration.runner import Workflow  # noqa: E402
from app.services import approval_service, metrics  # noqa: E402

PAGES = ["1. Research question", "2. Retrieval status", "3. Screening results", "4. Evidence report",
         "5. Critic review", "6. Human approval", "7. Delivery status", "8. Metrics"]
EXAMPLES = [
    "What do the eligible synthetic trials report about metformin and cardiovascular outcomes?",
    "Which synthetic studies qualify under the screening rules?",
    "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?",
]
SOURCE_NAMES = {"synthetic": "Synthetic (fictional test fixtures)", "pubmed": "Live PubMed (real publications)"}


@contextmanager
def workflow():
    instance = Workflow()
    try:
        yield instance
    finally:
        instance.close()


def decide(run_id: str, action: str, version_hash: str, feedback: str = "", recipient: str = "") -> None:
    with st.spinner("Working..."), workflow() as wf:
        try:
            wf.decide(run_id, action, version_hash, feedback, recipient)
        except ValueError as exc:  # e.g. a double click after the run already moved on
            st.session_state.flash = str(exc)
    st.rerun()


def page_question() -> None:
    st.header("Research question")
    st.caption("Screening scope: metformin and cardiovascular outcomes in adults with type 2 diabetes. Not medical advice.")

    def use_example():
        st.session_state.question = st.session_state.example

    st.selectbox("Example questions", EXAMPLES, index=None, key="example", on_change=use_example,
                 placeholder="Pick an example, or type your own below")
    question = st.text_area("Research question", key="question")
    recipient = st.text_input("Send the approved report to", value=get_settings().default_recipient)
    use_pubmed = st.checkbox("Search PubMed live", value=True)

    if st.button("Start screening", type="primary"):
        with st.status("Running the workflow...", expanded=True) as status, workflow() as wf:
            run_id = wf.start(question, recipient, use_pubmed,
                              on_step=lambda node: status.write(STEP_LABELS.get(node, node)))
            status.update(label="Finished", state="complete")
        st.session_state.run_id = run_id
        st.session_state.go_to = PAGES[5]
        st.rerun()


def page_retrieval(state: dict) -> None:
    st.header("Retrieval status")
    for key, source in (("synthetic_results", "synthetic"), ("live_results", "pubmed")):
        result = state.get(key)
        st.subheader(SOURCE_NAMES[source])
        if not result:
            st.info("This branch has not run.")
            continue
        status = result["status"]
        if status == "error":
            st.error(f"Failed: {result['error']}")
        elif status == "empty":
            st.warning("The search completed and returned no records.")
        elif status == "skipped":
            st.info("Not searched in this run.")
        else:
            st.success(f"{len(result['records'])} record(s) retrieved")
        if result.get("saved_at"):
            saved_at = result["saved_at"][:16].replace("T", " ")
            st.info(f"Saved results from {saved_at} UTC were reused, so PubMed was not queried again.")
        if source == "pubmed" and result.get("query"):
            st.caption(f"Search date: {result['search_date']}. Date range: {result['date_range']}")
            st.code(result["query"], language=None, wrap_lines=True)
        for record in result.get("records", []):
            score = f" (similarity {record['similarity']:.2f})" if record.get("similarity") is not None else ""
            with st.expander(f"{record['record_id']} · {record['title']}{score}"):
                st.write(f"Source: **{source}** · Year: {record['publication_year']} · "
                         f"Types: {', '.join(record['publication_types']) or 'not listed'}")
                if record["url"]:
                    st.markdown(f"[Open on PubMed]({record['url']})")
                st.text(record["abstract"])


def page_screening(state: dict) -> None:
    st.header("Screening results")
    screening = state.get("screening_results")
    if not screening:
        st.info("No screening results for this run.")
        return
    for source, decisions in screening.items():
        st.subheader(SOURCE_NAMES[source])
        columns = st.columns(3)
        groups = [("INCLUDE", "Included"), ("EXCLUDE", "Excluded"), ("NEEDS_REVIEW", "Needs review")]
        for column, (value, label) in zip(columns, groups):
            column.metric(label, sum(d["decision"] == value for d in decisions))
        for d in sorted(decisions, key=lambda d: d["record_id"]):
            with st.expander(f"{d['record_id']} · {d['decision']}"):
                st.write(d["reason"])
                for rule in d["failed_rules"]:
                    st.markdown(f"- Failed rule: {rule}")
                for item in d["missing_information"]:
                    st.markdown(f"- Missing: {item}")
                st.caption(f"Supporting source text (decided by: {d['decided_by']})")
                for quote in d["supporting_text"]:
                    st.text(quote)


def page_evidence(state: dict) -> None:
    st.header("Evidence report")
    table = state.get("evidence_table")
    if not table:
        st.info("No evidence report for this run.")
        return
    for source, rows in table.items():
        st.subheader(SOURCE_NAMES[source])
        summary = state["synthesis"][source]
        st.markdown("**Plain-language synthesis**")
        st.markdown(summary["text"])
        if rows:
            st.markdown("**Evidence table**")
            columns = ["citation", "title", "publication_year", "study_design", "sample_size", "population", "treatment",
                       "comparator", "primary_outcome", "follow_up", "event_counts", "confidence_intervals", "p_values"]
            st.dataframe([{c: str(row[c]) for c in columns} for row in rows], hide_index=True)
        if summary["limitations"]:
            st.markdown("**Limitations**")
            for item in summary["limitations"]:
                st.markdown(f"- {item}")


def page_critic(state: dict) -> None:
    st.header("Critic review")
    status = state.get("critic_status")
    if not status:
        st.info("The Critic has not run for this report.")
        return
    {"PASS": st.success, "REVISE": st.warning, "FAIL": st.error}[status](f"Critic status: {status}")
    st.metric("Automatic revisions used", f"{state.get('revision_count', 0)} of {get_settings().max_critic_revisions}")
    issues = state.get("critic_issues", [])
    if issues:
        st.dataframe(issues, hide_index=True)
    else:
        st.write("No issues were identified.")


def page_approval(state: dict, request, run_id: str) -> None:
    st.header("Human approval")
    if request is None:
        st.info("This run is not waiting for a decision. See the delivery status page.")
        return
    if request.get("message"):
        st.warning(request["message"])
    requested_at = request.get("requested_at", "")
    expired = approval_service.is_expired(requested_at)
    deadline = approval_service.expires_at(requested_at)
    if expired:
        when = f" on {deadline:%d %B %Y at %H:%M} UTC" if deadline else ""
        st.error(f"This approval request expired{when}. Nothing has been sent, and nothing "
                 "will be sent automatically. Read the report again, then renew the request to approve it.")
    elif deadline:
        st.caption(f"This approval request expires on {deadline:%d %B %Y at %H:%M} UTC. After that it has to be renewed.")
    st.markdown("**Recipient**")
    st.code(request["recipient"], language=None)
    st.markdown("**Subject**")
    st.code(request["subject"], language=None)
    st.caption(f"Critic status: {request['critic_status']} · Report version {request['version_hash'][:16]}")
    st.markdown("**Full report, exactly as it will be emailed**")
    with st.container(height=520, border=True):
        st.text(request["body"])

    version = request["version_hash"]
    approve, reject = st.columns(2)
    if expired:  # its own action, so a button labelled "Renew" can never send an email
        if approve.button("Renew approval request", type="primary", width="stretch"):
            decide(run_id, "renew", version)
    elif approve.button("APPROVE and send", type="primary", width="stretch"):
        decide(run_id, "approve", version)
    if reject.button("REJECT (send nothing)", width="stretch"):
        decide(run_id, "reject", version)

    with st.form("changes", clear_on_submit=True):
        feedback = st.text_area("Request changes to the report")
        if st.form_submit_button("REQUEST CHANGES"):
            decide(run_id, "request_changes", version, feedback=feedback)
    with st.form("recipient", clear_on_submit=True):
        new_recipient = st.text_input("Change the recipient (this requires a new approval)")
        if st.form_submit_button("Change recipient"):
            decide(run_id, "change_recipient", version, recipient=new_recipient)


def page_delivery(state: dict, request) -> None:
    st.header("Delivery status")
    status = state.get("final_status", "")
    if request is not None:
        st.info("Waiting for a human decision. Nothing has been sent.")
    elif status == "sent":
        st.success("Sent")
    elif status == "rejected":
        st.info("Rejected. No email was sent.")
    elif status == "delivery_uncertain":
        st.warning("Uncertain. Check your Gmail Sent folder. This will not be re-sent automatically.")
        st.code(f"python -m app.main reconcile {state.get('delivery_id')} sent", language=None)
    elif status == "validation_failed":
        st.error("Stopped: the report failed Critic validation and was never offered for approval.")
    elif status:
        st.error(f"Run stopped: {status.replace('_', ' ')}. No email was sent.")
    else:
        st.info("This run has not finished.")

    fields = [("Recipient", "recipient"), ("Approval", "approval_status"), ("Approval time (UTC)", "approval_timestamp"),
              ("Delivery id", "delivery_id"), ("Gmail message id", "message_id"), ("Delivery status time (UTC)", "delivered_at")]
    for label, key in fields:
        if state.get(key):
            st.markdown(f"**{label}:** `{state[key]}`")
    for error in state.get("errors", []):
        st.warning(error)


def page_metrics() -> None:
    st.header("Metrics")
    st.caption("Measured from all the runs saved on this computer. Time spent waiting for a human is not counted.")
    with workflow() as wf:
        report = metrics.collect(wf)
    runs, totals = report["runs"], report["totals"]
    if not runs:
        st.info("No runs yet. Start a screening run on the first page.")
        return

    def seconds(value) -> str:
        return "n/a" if value is None else f"{value:.1f} s"

    def percent(part: int, whole: int) -> str:
        return "n/a" if not whole else f"{100 * part / whole:.0f}%"

    def row(title: str, items) -> None:
        st.subheader(title)
        for column, (label, value) in zip(st.columns(len(items)), items):
            column.metric(label, value, border=True)

    decisions, deliveries = totals["decisions"], totals["deliveries"]
    approved, rejected = decisions.get("approve", 0), decisions.get("reject", 0)
    cost = totals["cost_per_run"]
    row("Speed", [
        ("Time to a report (median)", seconds(totals["median_report_s"])),
        ("Retrieval (median)", seconds(totals["median_retrieval_s"])),
        ("Gemini time per run (median)", seconds(totals["median_ai_s"])),
    ])
    row("Cost", [
        ("Gemini calls", totals["ai_calls"]),
        ("Tokens per run (average)", "n/a" if totals["tokens_per_run"] is None else f"{totals['tokens_per_run']:,}"),
        ("Cost per run", "free tier" if cost is None else f"${cost:.4f}"),
    ])
    if cost is None:
        st.caption("To estimate cost on a paid plan, set GEMINI_INPUT_USD_PER_1M and GEMINI_OUTPUT_USD_PER_1M in .env.")
    row("Reliability", [
        ("Reports produced", f"{totals['with_report']} of {len(runs)}"),
        ("Retries", totals["retries"]),
        ("Critic revisions", totals["revisions"]),
        ("Needs review", percent(totals["needs_review"], totals["screened"])),
    ])
    row("Human approval and email", [
        ("Approval rate", percent(approved, approved + rejected)),
        ("Rejection rate", percent(rejected, approved + rejected)),
        ("Expired approvals", decisions.get("expired", 0)),
        ("Email delivery success", percent(deliveries.get("sent", 0), sum(deliveries.values()))),
    ])
    st.caption(f"{approved} approved, {rejected} rejected, {decisions.get('request_changes', 0)} sent back for changes. "
               f"{deliveries.get('sent', 0)} email(s) sent, {deliveries.get('failed', 0)} failed, "
               f"{deliveries.get('uncertain', 0)} uncertain.")

    st.subheader("Every run")
    st.dataframe([{
        "Run": r["run_id"], "Status": r["status"], "Model used": r["model_used"],
        "Time to report (s)": r["report_s"], "Retrieval (s)": r["retrieval_s"], "Gemini (s)": r["ai_s"],
        "Gemini calls": r["ai_calls"], "Tokens": r["prompt_tokens"] + r["output_tokens"], "Retries": r["retries"],
        "Critic revisions": r["revisions"], "Needs review": f"{r['needs_review']} of {r['screened']}",
        "Question": r["question"],
    } for r in runs], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Clinical Trial Literature Screener", layout="wide")
    if "go_to" in st.session_state:
        st.session_state.page = st.session_state.pop("go_to")

    st.sidebar.title("Literature Screener")
    page = st.sidebar.radio("Pages", PAGES, key="page", label_visibility="collapsed")

    with workflow() as wf:
        runs = wf.list_runs()
        if runs:
            current = st.session_state.get("run_id")
            index = runs.index(current) if current in runs else 0
            st.session_state.run_id = st.sidebar.selectbox("Run", runs, index=index)
        waiting = [pending for _, pending in map(wf.snapshot, runs) if pending]
        if waiting:
            late = sum(approval_service.is_expired(p.get("requested_at", "")) for p in waiting)
            st.sidebar.warning(f"Reports waiting for your approval: {len(waiting)}" + (f" ({late} expired)" if late else ""))
        run_id = st.session_state.get("run_id")
        state, request = wf.snapshot(run_id) if run_id else ({}, None)

    if "flash" in st.session_state:
        st.warning(st.session_state.pop("flash"))

    if page == PAGES[0]:
        page_question()
    elif page == PAGES[7]:
        page_metrics()
    elif not run_id:
        st.info("Start a screening run on the first page.")
    elif page == PAGES[1]:
        page_retrieval(state)
    elif page == PAGES[2]:
        page_screening(state)
    elif page == PAGES[3]:
        page_evidence(state)
    elif page == PAGES[4]:
        page_critic(state)
    elif page == PAGES[5]:
        page_approval(state, request, run_id)
    else:
        page_delivery(state, request)


main()
