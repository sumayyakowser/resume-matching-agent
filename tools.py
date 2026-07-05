"""
LangChain tools available to the Resume Matching Agent.

All tools are pure functions decorated with @tool. Stateful resources
(LLM, RAG) are injected at module level via ``configure_tools()``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from langchain_core.tools import tool

from prompts import (
    CANDIDATE_SCORING_PROMPT,
    COMPARISON_PROMPT,
    INTERVIEW_QUESTIONS_PROMPT,
    JD_EXTRACTION_PROMPT,
)
from utils import (
    JDS_DIR,
    RESUMES_DIR,
    extract_json_from_text,
    get_candidate_id,
    get_candidate_name,
    list_job_descriptions,
    list_resumes,
    load_text_file,
)

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI
    from rag_search import ResumeRAG

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Injected singletons (set by matching_agent.py before tool use)
# ---------------------------------------------------------------------------
_llm: Optional["ChatOpenAI"] = None
_rag: Optional["ResumeRAG"] = None


def configure_tools(llm: "ChatOpenAI", rag: "ResumeRAG") -> None:
    """Inject LLM and RAG instances for tools that need them."""
    global _llm, _rag
    _llm = llm
    _rag = rag


# ---------------------------------------------------------------------------
# File-system tools
# ---------------------------------------------------------------------------

@tool
def tool_load_resume(candidate_id: str) -> str:
    """
    Load and return the full resume text for *candidate_id*
    (the filename stem, e.g. 'john_doe').
    """
    for path in list_resumes():
        if get_candidate_id(path) == candidate_id:
            return load_text_file(path)
    return f"ERROR: Resume not found for candidate_id='{candidate_id}'."


@tool
def tool_list_resumes() -> str:
    """List all available candidate resumes. Returns JSON array of objects."""
    paths = list_resumes()
    candidates = [
        {"candidate_id": get_candidate_id(p), "name": get_candidate_name(p), "file": Path(p).name}
        for p in paths
    ]
    return json.dumps(candidates, indent=2)


@tool
def tool_load_jd(jd_filename: str) -> str:
    """
    Load a job description by filename or stem.
    E.g. 'python_developer' or 'python_developer.txt'.
    """
    stem = Path(jd_filename).stem
    for path in list_job_descriptions():
        if Path(path).stem == stem:
            return load_text_file(path)
    return f"ERROR: Job description not found for '{jd_filename}'."


@tool
def tool_list_jds() -> str:
    """List all available job descriptions. Returns JSON array."""
    paths = list_job_descriptions()
    jds = [{"filename": Path(p).name, "stem": Path(p).stem} for p in paths]
    return json.dumps(jds, indent=2)


# ---------------------------------------------------------------------------
# Intelligence tools (require LLM)
# ---------------------------------------------------------------------------

@tool
def extract_requirements(jd_text: str) -> str:
    """
    Parse a job description and extract must-have vs nice-to-have requirements.
    Returns a JSON string with structured requirements.
    """
    if _llm is None:
        return "ERROR: LLM not configured. Call configure_tools() first."

    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = JD_EXTRACTION_PROMPT.format(jd_text=jd_text)
    response = _llm.invoke([
        SystemMessage(content="You are an expert job description analyst."),
        HumanMessage(content=prompt),
    ])

    parsed = extract_json_from_text(response.content)
    if parsed:
        return json.dumps(parsed, indent=2)
    return response.content


@tool
def compare_candidates(candidate_ids_and_jd: str) -> str:
    """
    Compare candidates head-to-head against a job role.

    Pass a JSON string with keys:
      - "candidate_ids": list of candidate ID strings
      - "role_title": job role (optional)
      - "must_have": list of must-have requirements (optional)
      - "nice_to_have": list of nice-to-have requirements (optional)

    Returns a Markdown comparison report.
    """
    if _llm is None:
        return "ERROR: LLM not configured."

    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        args: Dict[str, Any] = json.loads(candidate_ids_and_jd)
    except json.JSONDecodeError:
        return "ERROR: Invalid JSON input. Expected {candidate_ids: [...], role_title: ...}"

    candidate_ids: List[str] = args.get("candidate_ids", [])
    role_title: str = args.get("role_title", "the role")
    must_have: List[str] = args.get("must_have", [])
    nice_to_have: List[str] = args.get("nice_to_have", [])

    # Load resume texts
    candidates_data_parts: List[str] = []
    candidate_names: List[str] = []
    for cid in candidate_ids:
        resume_text = tool_load_resume.invoke(cid)  # type: ignore[arg-type]
        if resume_text.startswith("ERROR"):
            continue
        name = cid.replace("_", " ").title()
        candidate_names.append(name)
        candidates_data_parts.append(
            f"### {name}\n{resume_text[:1200]}"
        )

    if not candidates_data_parts:
        return "ERROR: No valid candidates found."

    prompt = COMPARISON_PROMPT.format(
        role_title=role_title,
        must_have=", ".join(must_have) or "Not specified",
        nice_to_have=", ".join(nice_to_have) or "Not specified",
        candidates_data="\n\n".join(candidates_data_parts),
        candidate_names=" vs ".join(candidate_names),
    )

    response = _llm.invoke([
        SystemMessage(content="You are an expert technical recruiter."),
        HumanMessage(content=prompt),
    ])
    return response.content


@tool
def generate_interview_questions(candidate_id_and_jd: str) -> str:
    """
    Generate tailored screening interview questions for a candidate.

    Pass a JSON string with keys:
      - "candidate_id": the candidate's ID
      - "role_title": job role title
      - "must_have": list of must-have requirements
      - "nice_to_have": list of nice-to-have requirements (optional)

    Returns a JSON object with categorised questions.
    """
    if _llm is None:
        return "ERROR: LLM not configured."

    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        args: Dict[str, Any] = json.loads(candidate_id_and_jd)
    except json.JSONDecodeError:
        return "ERROR: Invalid JSON input."

    candidate_id: str = args.get("candidate_id", "")
    role_title: str = args.get("role_title", "the role")
    must_have: List[str] = args.get("must_have", [])
    nice_to_have: List[str] = args.get("nice_to_have", [])

    resume_text = tool_load_resume.invoke(candidate_id)  # type: ignore[arg-type]
    if resume_text.startswith("ERROR"):
        return resume_text

    candidate_name = candidate_id.replace("_", " ").title()

    prompt = INTERVIEW_QUESTIONS_PROMPT.format(
        role_title=role_title,
        must_have=", ".join(must_have),
        nice_to_have=", ".join(nice_to_have),
        candidate_name=candidate_name,
        resume_text=resume_text[:1500],
    )

    response = _llm.invoke([
        SystemMessage(content="You are a senior technical interviewer."),
        HumanMessage(content=prompt),
    ])

    parsed = extract_json_from_text(response.content)
    if parsed:
        return json.dumps(parsed, indent=2)
    return response.content


# ---------------------------------------------------------------------------
# RAG search tool
# ---------------------------------------------------------------------------

@tool
def search_resumes_by_skill(skill_query: str) -> str:
    """
    Semantically search all indexed resumes for candidates matching *skill_query*.
    Returns a JSON list of matching candidates ranked by relevance.

    Example: "Python FastAPI PostgreSQL 3 years"
    """
    if _rag is None:
        return "ERROR: RAG not configured."
    results = _rag.search(skill_query, k=10)
    return json.dumps(results, indent=2)


# ---------------------------------------------------------------------------
# Convenience: all tools as a list for agent binding
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    tool_load_resume,
    tool_list_resumes,
    tool_load_jd,
    tool_list_jds,
    extract_requirements,
    compare_candidates,
    generate_interview_questions,
    search_resumes_by_skill,
]
