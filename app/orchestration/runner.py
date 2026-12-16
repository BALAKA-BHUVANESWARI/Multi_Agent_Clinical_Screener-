"""The one API that both the CLI and the Streamlit UI use to drive the workflow."""

import sqlite3
import uuid
from contextlib import closing
from typing import Any, Callable, Dict, List, Optional, Tuple

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.config import get_settings
from app.orchestration.graph import build_graph

ProgressCallback = Callable[[str], None]


class Workflow:
    def __init__(self):
        runtime = get_settings().runtime_dir
        runtime.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(runtime / "checkpoints.sqlite", check_same_thread=False)
        self.graph = build_graph(SqliteSaver(self._connection))

    def close(self) -> None:
        self._connection.close()

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}

    def _execute(self, graph_input: Any, thread_id: str, on_step: Optional[ProgressCallback]) -> None:
        for update in self.graph.stream(graph_input, self._config(thread_id), stream_mode="updates"):
            for node in update:
                if on_step and node not in ("supervisor", "__interrupt__"):
                    on_step(node)

    def start(self, question: str, recipient: str, use_pubmed: bool = True,
              on_step: Optional[ProgressCallback] = None) -> str:
        """Run until the approval pause or a terminal state. Returns the run id."""
        thread_id = uuid.uuid4().hex[:12]
        self._execute({"thread_id": thread_id, "research_question": question,
                       "recipient": recipient, "use_pubmed": use_pubmed}, thread_id, on_step)
        return thread_id

    def snapshot(self, thread_id: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        """Return (state, approval_request). approval_request is None unless a human must answer."""
        snap = self.graph.get_state(self._config(thread_id))
        if not snap.values:
            raise KeyError(f"No run with id '{thread_id}'.")
        for task in snap.tasks:
            for pending in task.interrupts:
                return snap.values, pending.value
        return snap.values, None

    def decide(self, thread_id: str, action: str, version_hash: str, feedback: str = "", recipient: str = "",
               on_step: Optional[ProgressCallback] = None) -> None:
        """Give the paused workflow a human decision. `version_hash` is the version the human saw."""
        _, request = self.snapshot(thread_id)
        if request is None:
            raise ValueError("This run is not waiting for a human decision.")
        answer = {"action": action, "version_hash": version_hash, "feedback": feedback, "recipient": recipient}
        self._execute(Command(resume=answer), thread_id, on_step)

    def continue_interrupted(self, thread_id: str, on_step: Optional[ProgressCallback] = None) -> None:
        """Continue a run whose process died between nodes (not at an approval pause)."""
        snap = self.graph.get_state(self._config(thread_id))
        _, request = self.snapshot(thread_id)
        if request is None and snap.next:
            self._execute(None, thread_id, on_step)

    def list_runs(self, limit: int = 20) -> List[str]:
        with closing(self._connection.cursor()) as cursor:
            try:
                rows = cursor.execute(
                    "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC LIMIT ?", (limit,)
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [row[0] for row in rows]
