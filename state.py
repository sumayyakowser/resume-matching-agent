"""
Agent state definitions for the Resume Matching Agent.
All state fields flow through the LangGraph StateGraph.
"""
from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# Sub-structures (used as values inside AgentState)
# ---------------------------------------------------------------------------

class JobRequirements(TypedDict):
    """Structured representation of parsed job requirements."""
    role_title: str
    must_have: List[str]        # Non-negotiable requirements
    nice_to_have: List[str]     # Good-to-have requirements
    min_experience_years: int   # Minimum years of relevant experience
    tech_skills: List[str]      # Specific technologies / tools
    soft_skills: List[str]      # Interpersonal / process skills
    domain: str                 # Industry / domain context


class CandidateInfo(TypedDict):
    """Raw candidate data loaded from resume files."""
    candidate_id: str           # Filename stem (e.g. "john_doe")
    name: str                   # Human-readable name ("John Doe")
    file_path: str              # Absolute path to resume file
    resume_text: str            # Full resume content


class CandidateScore(TypedDict):
    """Evaluated and scored candidate."""
    candidate_id: str
    name: str
    overall_score: float        # 0–100 composite score
    must_have_score: float      # % of must-haves satisfied (0–100)
    nice_to_have_score: float   # % of nice-to-haves satisfied (0–100)
    experience_score: float     # Experience fit score (0–100)
    strengths: List[str]        # Key matching strengths
    gaps: List[str]             # Missing or weak areas
    reasoning: str              # Detailed LLM reasoning
    recommendation: str         # "Strong Hire" | "Hire" | "Maybe" | "No Hire"
    improvement_tips: List[str] # Suggestions for borderline candidates


# ---------------------------------------------------------------------------
# Master agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """Complete state for the LangGraph Resume Matching Agent."""

    # ---- Conversation -------------------------------------------------------
    messages: Annotated[list, add_messages]   # Full chat history (auto-merged)

    # ---- Job Description ----------------------------------------------------
    jd_text: str                              # Raw JD text
    jd_filename: str                          # Original filename
    job_requirements: Optional[JobRequirements]  # Parsed requirements

    # ---- Candidates ---------------------------------------------------------
    all_candidates: List[CandidateInfo]       # All loaded resumes
    candidate_scores: List[CandidateScore]    # Scored candidates
    shortlist: List[CandidateScore]           # Top-N after screening

    # ---- Workflow control ---------------------------------------------------
    screening_round: int                      # Current round: 1, 2, or 3
    human_feedback: str                       # Latest human feedback string
    workflow_stage: str                       # Current node / stage label
    intent: str                               # Classified intent

    # ---- Outputs ------------------------------------------------------------
    final_report: str                         # Markdown match report
    comparison_report: str                    # Markdown comparison table
    interview_questions: Dict[str, List[str]] # candidate_id → questions

    # ---- Error handling -----------------------------------------------------
    error: Optional[str]
