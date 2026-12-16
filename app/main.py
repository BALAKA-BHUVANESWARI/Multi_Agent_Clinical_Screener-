"""Command-line interface.

  python -m app.main run "What do trials report about metformin and cardiovascular outcomes?"
  python -m app.main resume <run_id>
  python -m app.main runs
  python -m app.main gmail-auth
  python -m app.main reconcile <delivery_id> sent|not-sent
"""

import argparse
import sys

from app.config import get_settings
from app.orchestration.runner import Workflow
from app.services import approval_service, gmail_service

STEP_LABELS = {
    "input_validation": "Input validated",
    "pubmed_retrieval": "Search Agent: PubMed branch finished",
    "synthetic_retrieval": "Search Agent: synthetic RAG branch finished",
    "normalize_evidence": "Evidence normalised (sources kept separate)",
    "eligibility": "Eligibility Agent finished",
    "summarizer": "Summarizer Agent finished",
    "critic": "Critic Agent finished",
    "prepare_report": "Report prepared",
    "human_approval": "Human decision recorded",
    "gmail_delivery": "Gmail delivery step finished",
    "finalize": "Workflow finished",
}


def show_step(node: str) -> None:
    print(f"  [ok] {STEP_LABELS.get(node, node)}", flush=True)


def print_outcome(state: dict) -> None:
    status = state.get("final_status", "")
    print("\n" + "=" * 72)
    if status == "sent":
        print("SENT. The approved report was delivered through Gmail.")
        print(f"  Recipient:        {state['recipient']}")
        print(f"  Delivery id:      {state.get('delivery_id')}")
        print(f"  Gmail message id: {state.get('message_id') or 'not returned'}")
        print(f"  Time (UTC):       {state.get('delivered_at')}")
    elif status == "rejected":
        print("REJECTED. No email was sent.")
    elif status == "delivery_uncertain":
        print("UNCERTAIN. Gmail may or may not have sent the message. It will NOT be re-sent automatically.")
        print("Check your Sent folder, then record what you find:")
        print(f"  python -m app.main reconcile {state.get('delivery_id')} sent")
        print(f"  python -m app.main reconcile {state.get('delivery_id')} not-sent")
    elif status == "delivery_failed":
        print("FAILED. The email was not sent after the maximum number of attempts.")
    elif status == "validation_failed":
        print("STOPPED. The report did not pass Critic validation and will not be offered for approval.")
        print(f"Critic status: {state.get('critic_status')} after {state.get('revision_count', 0)} revision(s).")
        print("Unresolved issues:")
        for issue in state.get("critic_issues", []):
            print(f"  - [{issue['check']}] {issue['record_id']} {issue['detail']}")
    elif status == "invalid_input":
        print("STOPPED. Invalid input.")
    elif status == "retrieval_failed":
        print("STOPPED. No source could be searched, so there is no evidence to screen.")
    elif status == "summary_failed":
        print("STOPPED. The Summarizer could not produce a draft. No report was generated.")
    else:
        print(f"Run ended with status: {status or 'incomplete'}")
    for error in state.get("errors", []):
        print(f"  ! {error}")
    print("=" * 72)


def show_approval_request(request: dict, run_id: str) -> None:
    print("\n" + "#" * 72)
    print("HUMAN APPROVAL REQUIRED - nothing has been sent")
    print("#" * 72)
    print(f"Run id:        {run_id}")
    print(f"Recipient:     {request['recipient']}")
    print(f"Subject:       {request['subject']}")
    print(f"Critic status: {request['critic_status']}")
    print(f"Version:       {request['version_hash'][:16]}")
    deadline = approval_service.expires_at(request.get("requested_at", ""))
    if deadline:
        label = "Expired:" if approval_service.is_expired(request["requested_at"]) else "Approve by:"
        print(f"{label:15}{deadline:%d %B %Y, %H:%M} UTC")
    print("-" * 72)
    print(request["body"])
    print("-" * 72)
    if request.get("message"):
        print(f"\nNOTE: {request['message']}")


def approval_loop(workflow: Workflow, run_id: str) -> int:
    while True:
        state, request = workflow.snapshot(run_id)
        if request is None:
            print_outcome(state)
            return 0 if state.get("final_status") in ("sent", "rejected") else 1

        show_approval_request(request, run_id)
        expired = approval_service.is_expired(request.get("requested_at", ""))
        if expired:
            print("\nThis approval request has expired. Nothing can be sent until you read the report again and renew it.")
            print("\n  1) RENEW            ask me for approval again (sends nothing)")
        else:
            print("\n  1) APPROVE          send exactly this version to the recipient above")
        print("  2) REJECT           send nothing")
        print("  3) REQUEST CHANGES  revise the report, then ask again")
        print("  4) Change recipient (requires a new approval)")
        print("  q) Quit without deciding (resume later)")
        try:
            choice = input("Your decision: ").strip().lower()
            feedback = recipient = ""
            if choice == "1":
                action = "renew" if expired else "approve"
            elif choice == "2":
                action = "reject"
            elif choice == "3":
                action, feedback = "request_changes", input("What should change? ").strip()
            elif choice == "4":
                action, recipient = "change_recipient", input("New recipient email: ").strip()
            elif choice == "q":
                raise KeyboardInterrupt
            else:
                print("Please type 1, 2, 3, 4 or q.")
                continue
        except (KeyboardInterrupt, EOFError):
            print(f"\nPaused. Nothing was sent. Resume with:  python -m app.main resume {run_id}")
            return 0
        workflow.decide(run_id, action, request["version_hash"], feedback, recipient, on_step=show_step)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Clinical Trial Literature Screener")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="screen literature for a research question")
    run.add_argument("question")
    run.add_argument("--to", default=get_settings().default_recipient, help="recipient email address")
    run.add_argument("--no-pubmed", action="store_true", help="skip the live PubMed search")
    resume = commands.add_parser("resume", help="continue a paused or interrupted run")
    resume.add_argument("run_id")
    commands.add_parser("runs", help="list recent runs")
    commands.add_parser("gmail-auth", help="authorise Gmail sending (opens a browser)")
    reconcile = commands.add_parser("reconcile", help="record the outcome of an uncertain delivery")
    reconcile.add_argument("delivery_id")
    reconcile.add_argument("outcome", choices=["sent", "not-sent"])
    args = parser.parse_args()

    if args.command == "gmail-auth":
        try:
            gmail_service.authorize()
        except Exception as exc:
            print(f"Gmail authorisation failed: {exc}")
            return 1
        print(f"Gmail authorised. Token saved to {get_settings().gmail_token_path}")
        return 0

    if args.command == "reconcile":
        row = approval_service.get_delivery(args.delivery_id)
        if row is None or row["status"] not in ("uncertain", "sending"):
            print("No uncertain delivery with that id.")
            return 1
        status = "sent" if args.outcome == "sent" else "failed"
        approval_service.finish_delivery(args.delivery_id, status, error="Reconciled manually by the operator.")
        print(f"Delivery {args.delivery_id} recorded as {status}.")
        return 0

    workflow = Workflow()
    try:
        if args.command == "runs":
            for run_id in workflow.list_runs():
                state, request = workflow.snapshot(run_id)
                if request and approval_service.is_expired(request.get("requested_at", "")):
                    status = "approval expired"
                elif request:
                    status = "waiting for approval"
                else:
                    status = state.get("final_status") or "interrupted"
                print(f"{run_id}  {status:22}  {state.get('research_question', '')[:80]}")
            return 0

        if args.command == "resume":
            try:
                workflow.continue_interrupted(args.run_id, on_step=show_step)
            except KeyError as exc:
                print(exc.args[0])
                return 1
            return approval_loop(workflow, args.run_id)

        if not args.to:
            print("No recipient. Pass --to you@example.com or set DEFAULT_RECIPIENT in .env")
            return 1
        print(f"Screening: {args.question}\n")
        run_id = workflow.start(args.question, args.to, use_pubmed=not args.no_pubmed, on_step=show_step)
        return approval_loop(workflow, run_id)
    finally:
        workflow.close()


if __name__ == "__main__":
    sys.exit(main())
