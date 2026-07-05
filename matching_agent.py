"""
ResumeMatcher – the main agent class.

Wraps the LangGraph workflow and exposes a clean API for the CLI.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, List, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from graph import build_graph
from rag_search import ResumeRAG
from state import AgentState, CandidateScore, JobRequirements
from tools import configure_tools
from utils import (
    JDS_DIR,
    RESUMES_DIR,
    find_jd_file,
    list_job_descriptions,
    list_resumes,
    load_text_file,
)

logger = logging.getLogger(__name__)


class ResumeMatcher:
    """
    High-level agent for resume matching and candidate evaluation.

    Workflow:
        1. User provides a JD (file path or raw text) and a natural language query.
        2. The LangGraph pipeline parses the JD, indexes resumes, runs multi-round
           screening, and generates a match report.
        3. The pipeline pauses at human_feedback and waits for user input.
        4. User can refine, compare, ask for interview questions, or exit.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        resume_dir: Optional[str] = None,
        jd_dir: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        load_dotenv()

        self.llm = ChatOpenAI(model=model, temperature=temperature)
        self.rag = ResumeRAG()
        self.resume_dir = Path(resume_dir) if resume_dir else RESUMES_DIR
        self.jd_dir = Path(jd_dir) if jd_dir else JDS_DIR

        # Configure module-level tool singletons
        configure_tools(self.llm, self.rag)

        # Build graph (nodes close over llm + rag)
        workflow = build_graph(self.llm, self.rag)
        self._checkpointer = MemorySaver()
        self._app = workflow.compile(checkpointer=self._checkpointer)

        self._thread_id: str = str(uuid.uuid4())
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def reset_session(self) -> None:
        """Start a fresh conversation thread (new thread_id)."""
        self._thread_id = str(uuid.uuid4())
        self._initialized = False

    @property
    def config(self) -> Dict[str, Any]:
        return {"configurable": {"thread_id": self._thread_id}}

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Pre-load resumes into the RAG index (call once at startup)."""
        if self._initialized:
            return
        resume_files = list_resumes(str(self.resume_dir))
        if resume_files and not self.rag.load_existing_index():
            logger.info("Building RAG index for %d resumes…", len(resume_files))
            self.rag.build_index(resume_files)
        self._initialized = True

    # ------------------------------------------------------------------
    # Core streaming API
    # ------------------------------------------------------------------

    def stream(
        self, query: str, jd_file: Optional[str] = None
    ) -> Iterator[Dict[str, Any]]:
        """
        Stream graph events for a new user query.

        Yields dicts of ``{node_name: state_update}`` for each completed node.
        When the graph pauses at human_feedback, yields::

            {"__interrupt__": <interrupt_value>}

        Parameters
        ----------
        query : str
            Natural language user query.
        jd_file : str, optional
            Path to a JD file.  If omitted, attempts to detect it from *query*.
        """
        self.initialize()
        initial_state = self._build_initial_state(query, jd_file)

        for event in self._app.stream(
            initial_state, config=self.config, stream_mode="updates"
        ):
            yield event
            if "__interrupt__" in event:
                return

    def resume(self, feedback: str) -> Iterator[Dict[str, Any]]:
        """
        Resume the graph after a human_feedback interrupt.

        Yields graph update events until the next interrupt or END.
        """
        for event in self._app.stream(
            Command(resume=feedback), config=self.config, stream_mode="updates"
        ):
            yield event
            if "__interrupt__" in event:
                return

    # ------------------------------------------------------------------
    # Convenience helpers (non-streaming)
    # ------------------------------------------------------------------

    def analyze(
        self, jd_file: str, resume_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run a complete analysis pipeline (no feedback loop).
        Returns the final state dict.
        """
        self.initialize()
        jd_text = load_text_file(jd_file)
        query = f"Analyze the job description and find the best candidates."
        initial_state = self._build_initial_state(query, jd_file)

        events = list(
            self._app.stream(initial_state, config=self.config, stream_mode="updates")
        )
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        """Return the current agent state snapshot."""
        snapshot = self._app.get_state(self.config)
        return dict(snapshot.values) if snapshot else {}

    def list_available_resumes(self) -> List[str]:
        return list_resumes(str(self.resume_dir))

    def list_available_jds(self) -> List[str]:
        return list_job_descriptions(str(self.jd_dir))

    def get_top_candidates(self, n: int = 5) -> List[CandidateScore]:
        state = self.get_state()
        scores = state.get("candidate_scores", [])
        return scores[:n]

    def get_final_report(self) -> str:
        state = self.get_state()
        return state.get("final_report", "No report generated yet.")

    def get_job_requirements(self) -> Optional[JobRequirements]:
        state = self.get_state()
        return state.get("job_requirements")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_initial_state(
        self, query: str, jd_file: Optional[str] = None
    ) -> AgentState:
        """Construct the initial AgentState for a query."""
        jd_text = ""
        jd_filename = ""

        # Resolve JD from explicit path
        if jd_file:
            path = Path(jd_file)
            if path.exists():
                jd_text = load_text_file(str(path))
                jd_filename = path.name

        # Auto-detect JD from query text
        if not jd_text:
            detected = find_jd_file(query, str(self.jd_dir))
            if detected:
                jd_text = load_text_file(detected)
                jd_filename = Path(detected).name

        return AgentState(
            messages=[HumanMessage(content=query)],
            jd_text=jd_text,
            jd_filename=jd_filename,
            job_requirements=None,
            all_candidates=[],
            candidate_scores=[],
            shortlist=[],
            screening_round=0,
            human_feedback="",
            workflow_stage="start",
            intent="",
            final_report="",
            comparison_report="",
            interview_questions={},
            error=None,
        )

    # ------------------------------------------------------------------
    # Graph image export (optional)
    # ------------------------------------------------------------------

    def export_graph_image(self, output_path: str = "diagrams/graph.png") -> None:
        """Export the graph as a PNG image (requires graphviz + pillow)."""
        try:
            img_bytes = self._app.get_graph().draw_mermaid_png()
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "wb") as fh:
                fh.write(img_bytes)
            logger.info("Graph image saved to %s", output_path)
        except Exception as exc:
            logger.warning("Could not export graph image: %s", exc)
