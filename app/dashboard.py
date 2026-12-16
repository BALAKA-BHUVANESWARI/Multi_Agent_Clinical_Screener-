"""The Dashboard page: infrastructure, AI, agent and evaluation results.

Display only. The numbers are computed in app/services (metrics, quality, system_stats).
"""

import statistics
from typing import Any, Callable, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

from app.services import metrics, quality, system_stats

# Chart colours, one step per theme. Checked for colour-blind separation and contrast.
COLOURS = {
    "light": {"blue": "#257de0", "orange": "#f47230", "surface": "#ffffff"},
    "dark": {"blue": "#338ced", "orange": "#e76624", "surface": "#0e1117"},
}

TECHNOLOGIES = [
    ("Agents and workflow", "LangGraph", "A supervisor and four agents, with a pause for human approval"),
    ("Language model", "Google Gemini API", "Summaries and fact-checking, with backup models"),
    ("Retrieval (RAG)", "sentence-transformers (MiniLM) + FAISS", "Finds the most relevant abstracts"),
    ("Live literature", "PubMed, NCBI E-utilities", "Searches real publications"),
    ("Tracing", "LangSmith + JSON trace files", "Every step, tool call, retry and token count"),
    ("Dashboard", "Streamlit + Altair", "This page"),
    ("Databases", "SQLite", "Run history, approvals and email deliveries"),
    ("Infrastructure metrics", "Python standard library", "CPU, memory and database timings"),
    ("Output validation", "Pydantic", "Rejects AI answers that do not match the required format"),
    ("Hallucination checks", "Critic agent (Python rules + Gemini)", "Checks numbers and claims against the abstracts"),
    ("Evaluation", "pytest + a labelled test dataset", "Automated tests, and scored runs to compare versions"),
    ("Email", "Gmail API with OAuth 2.0", "Sends the report only after a human approves it"),
]


def _colours() -> Dict[str, str]:
    try:
        theme = st.context.theme.type
    except Exception:  # older Streamlit, or no browser attached
        theme = None
    return COLOURS["light" if theme == "light" else "dark"]


def _tiles(items: List[tuple]) -> None:
    """One row of numbers. Each item is (label, value, explanation shown behind the ? icon)."""
    for column, (label, value, explanation) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=explanation, border=True)


def _percent(part: int, whole: int) -> str:
    if not whole:
        return "n/a"
    value = 100 * part / whole
    if 0 < value < 10 or 99 < value < 100:  # do not round 0.4% down to 0%, or 99.6% up to 100%
        return f"{value:.1f}%"
    return f"{value:.0f}%"


def _bars(rows: List[dict], label: str, value: str, axis_title: str, whole_numbers: bool = False) -> alt.Chart:
    """Horizontal bars for a single measure, in the order the rows are given."""
    axis = alt.Axis(tickMinStep=1, format="d") if whole_numbers else alt.Axis(tickCount=5)
    return (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(color=_colours()["blue"], cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X(f"{value}:Q", title=axis_title, axis=axis),
            y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
            tooltip=[alt.Tooltip(f"{label}:N", title=label.capitalize()), alt.Tooltip(f"{value}:Q", title=axis_title)],
        )
        .properties(height=alt.Step(36))
    )


def _token_chart(runs: List[dict]) -> alt.Chart:
    colours = _colours()
    rows = []
    for run in runs:
        rows.append({"run": run["run_id"][:6], "kind": "Input", "position": 0, "tokens": run["prompt_tokens"]})
        rows.append({"run": run["run_id"][:6], "kind": "Output", "position": 1, "tokens": run["output_tokens"]})
    return (
        alt.Chart(pd.DataFrame(rows))
        .mark_bar(size=18, stroke=colours["surface"], strokeWidth=2)
        .encode(
            x=alt.X("tokens:Q", title="Tokens"),
            y=alt.Y("run:N", sort=[run["run_id"][:6] for run in runs], title=None),
            color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Input", "Output"], range=[colours["blue"], colours["orange"]])),
            order=alt.Order("position:Q"),
            tooltip=[alt.Tooltip("run:N", title="Run"), alt.Tooltip("kind:N", title="Type"),
                     alt.Tooltip("tokens:Q", title="Tokens", format=",")],
        )
        .properties(height=alt.Step(32))
    )


def _infrastructure(data: Dict[str, Any]) -> None:
    st.subheader("CPU and memory usage")
    now = system_stats.machine()

    def reading(value: Optional[float], unit: str) -> str:
        return "n/a" if value is None else f"{value:,.0f}{unit}"

    total = f", out of {now['memory_total_gb']:.0f} GB" if now["memory_total_gb"] else ""
    _tiles([
        ("CPU usage", reading(now["cpu_percent"], "%"), "How busy this computer's processor is right now."),
        ("Memory usage", reading(now["memory_percent"], "%"), f"Share of this computer's memory in use right now{total}."),
        ("Memory used by this app", reading(now["app_memory_mb"], " MB"), "Memory held by the screener app itself."),
    ])

    services = data["services"]
    external = [s for s in services if s["service"] not in metrics.LOCAL_SERVICES]
    calls, failed = sum(s["calls"] for s in external), sum(s["failed"] for s in external)

    st.subheader("Request throughput and error rate")
    _tiles([
        ("Runs in the last 24 hours", data["throughput"]["runs_24h"], "Screening runs started in the last 24 hours."),
        ("API calls in the last 24 hours", data["throughput"]["api_calls_24h"], "Calls to Gemini, PubMed and Gmail in the last 24 hours."),
        ("API error rate", _percent(failed, calls), f"{failed} of {calls} calls to Gemini, PubMed and Gmail failed. Every attempt counts: a call that failed once and then worked when retried is one failure and one success."),
    ])

    st.subheader("API response latency")
    timed = [{"service": s["service"], "seconds": s["median_s"]} for s in external if s["median_s"] is not None]
    if timed:
        st.altair_chart(_bars(timed, "service", "seconds", "Seconds per call (median)"), width="stretch")
    if services:
        st.dataframe([{"Service": s["service"], "Calls": s["calls"], "Failed": s["failed"],
                       "Median (s)": s["median_s"], "Slowest (s)": s["slowest_s"]} for s in services], hide_index=True)
    else:
        st.info("No calls recorded yet. Start a screening run on the first page.")

    st.subheader("Database performance")
    databases = system_stats.databases()
    if databases:
        _tiles([(d["name"], "n/a" if d["query_ms"] is None else f"{d['query_ms']:.1f} ms",
                 f"Time for a typical read from this SQLite database, measured just now. File size: {d['size_mb']:.2f} MB.")
                for d in databases])
    else:
        st.info("No database yet. It is created by the first screening run.")


def _ai(data: Dict[str, Any]) -> None:
    totals, answers, made_up = data["totals"], data["answers"], data["hallucinations"]
    measured = next((row for row in reversed(quality.load_history()) if row.get("retrieval_questions")), None)

    st.subheader("Quality")
    _tiles([
        ("Answer correctness", _percent(answers["correct"], answers["total"]),
         f"{answers['correct']} of {answers['total']} known answers right, over {answers['runs']} saved run(s) that produced "
         "a report on the test abstracts. Each run has 14 answers: 8 screening decisions and 6 event counts."),
        ("Hallucination rate", _percent(made_up["unsupported"], made_up["checked"]),
         f"{made_up['unsupported']} of {made_up['checked']} numbers written by the AI were not in the source abstracts, "
         f"over {made_up['reports']} report(s) that reached human approval."),
        ("Retrieval relevance", _percent(measured["retrieval_hits"], measured["retrieval_questions"]) if measured else "n/a",
         "How often the right abstract is in the top 3 search results, on the test questions. "
         + (f"Measured on {measured['date'][:10]}." if measured else "Run the evaluation once to measure this.")),
    ])

    gemini = next((s for s in data["services"] if s["service"] == "Gemini"), None)
    cost = totals["cost_per_run"]
    st.subheader("Speed and cost")
    _tiles([
        ("LLM response latency", f"{gemini['median_s']:.1f} s" if gemini and gemini["median_s"] is not None else "n/a",
         "Time for one Gemini call that got an answer (median)."),
        ("Tokens per request", "n/a" if totals["tokens_per_run"] is None else f"{totals['tokens_per_run']:,}",
         f"Input plus output tokens for one screening run, averaged over the runs that used Gemini. "
         f"All runs together: {totals['prompt_tokens'] + totals['output_tokens']:,} tokens in {totals['ai_calls']} calls."),
        ("Cost per request", "Free tier" if cost is None else f"${cost:.4f}",
         "This project runs on Gemini's free tier. To estimate the cost on a paid plan, set "
         "GEMINI_INPUT_USD_PER_1M and GEMINI_OUTPUT_USD_PER_1M in .env."),
    ])

    with_ai = [run for run in data["runs"] if run["ai_calls"]][:12]
    if with_ai:
        st.subheader("Token consumption")
        st.caption("Each bar is one screening run, newest first.")
        st.altair_chart(_token_chart(with_ai), width="stretch")
    if data["models"]:
        st.subheader("Results by model")
        st.dataframe([{"Model": m["model"], "Calls answered": m["calls"], "Median (s)": m["median_s"], "Tokens": m["tokens"]}
                      for m in data["models"]], hide_index=True)


def _agents(data: Dict[str, Any]) -> None:
    runs, totals, human = data["runs"], data["totals"], data["human"]
    if not runs:
        st.info("No runs yet. Start a screening run on the first page.")
        return

    calls = sum(s["calls"] for s in data["services"])
    worked = calls - sum(s["failed"] for s in data["services"])
    steps = [run["steps"] for run in runs if run["steps"]]

    st.subheader("How the agents are doing")
    _tiles([
        ("Tool-call success rate", _percent(worked, calls),
         f"{worked} of {calls} calls to Gemini, PubMed, vector search and Gmail worked. Every attempt counts, including ones that were retried."),
        ("Workflow completion rate", _percent(totals["with_report"], len(runs)),
         f"{totals['with_report']} of {len(runs)} runs got as far as a report ready for human approval."),
        ("Human intervention rate", _percent(human["intervened"], human["reviewed"]),
         f"In {human['intervened']} of {human['reviewed']} reviewed run(s), the reviewer rejected the report, asked for changes or changed the recipient."),
    ])
    _tiles([
        ("Number of retries", totals["retries"], "Attempts that failed and were handled by the retry logic, over all runs."),
        ("Number of steps", f"{statistics.median(steps):.0f} per run" if steps else "n/a", "Workflow steps completed in a typical run (median)."),
        ("Critic revisions", totals["revisions"], "Times the Critic agent sent a summary back to be rewritten."),
    ])

    outcomes: Dict[str, int] = {}
    for run in runs:
        outcome = run["status"].capitalize()
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    st.subheader("How the runs ended")
    ordered = [{"outcome": name, "runs": count} for name, count in sorted(outcomes.items(), key=lambda item: -item[1])]
    st.altair_chart(_bars(ordered, "outcome", "runs", "Runs", whole_numbers=True), width="stretch")

    if data["steps"]:
        st.subheader("Where the time goes")
        st.altair_chart(_bars(data["steps"], "step", "seconds", "Seconds in a typical run (median)"), width="stretch")
        st.caption("Eligibility screening mostly uses fixed rules, so it takes almost no time. The local search is slow "
                   "only the first time after the app starts, while the embedding model loads.")

    st.subheader("Every run")
    st.dataframe([{
        "Run": run["run_id"], "Status": run["status"], "Model used": run["model_used"], "Steps": run["steps"],
        "Time to report (s)": run["report_s"], "Gemini calls": run["ai_calls"],
        "Tokens": run["prompt_tokens"] + run["output_tokens"], "Retries": run["retries"],
        "Critic revisions": run["revisions"], "Needs review": f"{run['needs_review']} of {run['screened']}",
        "Question": run["question"],
    } for run in runs], hide_index=True)


def _out_of(part: Optional[int], whole: Optional[int]) -> str:
    return "not measured" if part is None or not whole else f"{part} of {whole}"


def _comparison(history: List[dict]) -> str:
    """The latest versions side by side, as a Markdown table: one column per version, newest first."""
    def number(value, unit: str = "") -> str:
        return "not measured" if value is None else f"{value:,}{unit}"

    measures = [
        ("Reports produced", lambda r: _out_of(r["reports"], r["runs"])),
        ("Screening decisions all right", lambda r: _out_of(r["screening_right"], r["reports"])),
        ("Event counts all right", lambda r: _out_of(r["event_counts_right"], r["reports"])),
        ("Hallucination rate", lambda r: _percent(r["numbers_unsupported"], r["numbers_checked"]) if r.get("numbers_checked") else "not measured"),
        ("Right abstract in top 3", lambda r: _out_of(r.get("retrieval_hits"), r.get("retrieval_questions"))),
        ("Median time to a report", lambda r: number(r["median_seconds"], " s")),
        ("Tokens per run", lambda r: number(r["tokens_per_run"])),
        ("Model", lambda r: r["model"]),
        ("Backup models", lambda r: ", ".join(r["backup_models"]) or "none"),
        ("Prompts version", lambda r: r["prompts"]),
        ("Code version", lambda r: r["commit"] or "unknown"),
        ("Date", lambda r: r["date"][:10]),
    ]
    shown = list(reversed(history[-4:]))

    def line(cells: List[str]) -> str:
        return "| " + " | ".join(str(cell).replace("|", "/") for cell in cells) + " |"

    lines = [line(["Measure"] + [row["label"] for row in shown]), "|---" * (len(shown) + 1) + "|"]
    lines += [line([name] + [value(row) for row in shown]) for name, value in measures]
    return "\n".join(lines)


def _evaluation() -> None:
    history = quality.load_history()
    st.subheader("Compare versions")
    st.write("The same test is run again after a change to a prompt, a model, a retrieval setting or the workflow, "
             "so you can see whether the change made the AI better or worse. Newest first.")
    if history:
        st.markdown(_comparison(history))
        st.caption("'Prompts version' is a short id that changes whenever a prompt file changes. Each version is only a few runs, "
                   "so use this to catch a change that breaks something, not as a benchmark.")
    else:
        st.info("No evaluation has been saved yet.")

    st.subheader("Run a new comparison")
    st.write("After you change something, run this in PowerShell from the project folder. It takes a few minutes and sends no email.")
    st.code('.\\.venv\\Scripts\\python.exe evaluation\\evaluate.py --label "what I changed"', language="powershell")

    dataset = quality.load_dataset()
    st.subheader("Evaluation dataset")
    st.write(f"Question asked in every test run: *{dataset['question']}*")
    st.dataframe([{
        "Abstract": record_id, "Correct decision": label.replace("_", " "),
        "Correct event counts": ", ".join(dataset["event_counts"].get(record_id, [])) or "-",
    } for record_id, label in dataset["screening"].items()], hide_index=True)
    st.write("Search questions, and the abstract each one should find:")
    st.dataframe([{"Search question": item["query"], "Should find": item["expected"]}
                  for item in dataset["retrieval"]], hide_index=True)


def _technologies() -> None:
    st.subheader("Technologies used in this project")
    rows = "\n".join(f"| {area} | **{technology}** | {use} |" for area, technology, use in TECHNOLOGIES)
    st.markdown("| Area | Technology | Used for |\n|---|---|---|\n" + rows)


def render(open_workflow: Callable) -> None:
    st.header("Dashboard")
    st.caption("Observability and evaluation, computed from the runs saved on this computer. "
               "Hover over the ? on a number to see how it is measured.")
    with open_workflow() as workflow:
        data = metrics.collect(workflow)

    infrastructure, ai, agents, evaluation, technologies = st.tabs(
        ["Infrastructure", "AI", "Agents", "Evaluation", "Technologies"])
    with infrastructure:
        _infrastructure(data)
    with ai:
        _ai(data)
    with agents:
        _agents(data)
    with evaluation:
        _evaluation()
    with technologies:
        _technologies()
