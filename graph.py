"""
LangGraph StateGraph definition for the Resume Matching Agent.

Workflow:
  START → intent_router
          ├─ analyze_jd  → parse_jd → extract_requirements → index_resumes
          │                 → screen_round1 → screen_round2 → screen_round3
          │                 → generate_report → human_feedback
          ├─ compare     → compare_candidates_node → human_feedback
          ├─ questions   → generate_questions_node → human_feedback
          ├─ refine      → refine_results_node → generate_report → human_feedback
          └─ chat        → chat_response_node → END
          
  human_feedback:
          ├─ done/exit   → END
          ├─ compare     → compare_candidates_node
          ├─ questions   → generate_questions_node
          └─ <other>     → refine_results_node
"""
from __future__ import annotations

import json
import logging
from datetime import date
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from prompts import (
    CANDIDATE_SCORING_PROMPT,
    CHAT_SYSTEM_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    JD_EXTRACTION_PROMPT,
    REFINEMENT_PROMPT,
    REPORT_GENERATION_PROMPT,
)
from state import AgentState, CandidateInfo, CandidateScore, JobRequirements
from utils import (
    REPORTS_DIR,
    extract_json_from_text,
    get_candidate_id,
    get_candidate_name,
    list_resumes,
    load_text_file,
    save_text_file,
    truncate_text,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _score_from_llm(
    llm, candidate: CandidateInfo, requirements: JobRequirements
) -> CandidateScore:
    """Ask the LLM to score a single candidate against requirements."""
    prompt = CANDIDATE_SCORING_PROMPT.format(
        role_title=requirements.get("role_title", "the role"),
        must_have=", ".join(requirements.get("must_have", [])),
        nice_to_have=", ".join(requirements.get("nice_to_have", [])),
        min_experience_years=requirements.get("min_experience_years", 0),
        tech_skills=", ".join(requirements.get("tech_skills", [])),
        candidate_name=candidate["name"],
        resume_text=candidate["resume_text"][:2000],
    )
    response = llm.invoke([
        SystemMessage(content="You are a senior technical recruiter. Return only valid JSON."),
        HumanMessage(content=prompt),
    ])
    raw = extract_json_from_text(response.content) or {}
    return CandidateScore(
        candidate_id=candidate["candidate_id"],
        name=candidate["name"],
        overall_score=_safe_float(raw.get("overall_score")),
        must_have_score=_safe_float(raw.get("must_have_score")),
        nice_to_have_score=_safe_float(raw.get("nice_to_have_score")),
        experience_score=_safe_float(raw.get("experience_score")),
        strengths=raw.get("strengths", []),
        gaps=raw.get("gaps", []),
        reasoning=raw.get("reasoning", ""),
        recommendation=raw.get("recommendation", "Maybe"),
        improvement_tips=raw.get("improvement_tips", []),
    )


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def build_graph(llm, rag) -> StateGraph:
    """
    Build and return the compiled LangGraph workflow.

    Parameters
    ----------
    llm : ChatOpenAI
        LLM instance for text generation.
    rag : ResumeRAG
        Initialised RAG search engine.
    """

    # ------------------------------------------------------------------ #
    #  NODE IMPLEMENTATIONS (closures – capture llm / rag)               #
    # ------------------------------------------------------------------ #

    # ── 1. Intent Router ────────────────────────────────────────────────
    def intent_router_node(state: AgentState) -> Dict[str, Any]:
        """Classify the user's latest message into an intent."""
        messages = state.get("messages", [])
        latest = messages[-1].content if messages else ""
        has_jd = bool(state.get("jd_text", "").strip())

        response = llm.invoke([
            SystemMessage(content=INTENT_CLASSIFICATION_PROMPT),
            HumanMessage(content=f"User query: {latest}\nJD loaded: {has_jd}"),
        ])
        intent = response.content.strip().lower().split()[0]
        valid = {"analyze_jd", "compare", "questions", "refine", "chat"}
        if intent not in valid:
            intent = "chat"

        # If no JD loaded and intent is action-based, default to chat
        if intent in {"refine", "compare", "questions"} and not has_jd:
            intent = "chat"

        return {"intent": intent, "workflow_stage": "routing"}

    # ── 2. Parse JD ─────────────────────────────────────────────────────
    def parse_jd_node(state: AgentState) -> Dict[str, Any]:
        """Validate JD text is present; surface any early errors."""
        jd_text = state.get("jd_text", "").strip()
        if not jd_text:
            return {
                "error": "No job description text found. Please provide a JD.",
                "workflow_stage": "error",
            }
        return {"workflow_stage": "jd_parsed", "error": None}

    # ── 3. Extract Requirements ──────────────────────────────────────────
    def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
        """Use LLM to extract structured requirements from JD text."""
        jd_text = state["jd_text"]
        prompt = JD_EXTRACTION_PROMPT.format(jd_text=jd_text)
        response = llm.invoke([
            SystemMessage(content="You are an expert job description analyst. Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
        parsed = extract_json_from_text(response.content)
        if not parsed:
            logger.warning("Could not parse requirements JSON; using defaults.")
            parsed = {
                "role_title": "Unknown Role",
                "must_have": [],
                "nice_to_have": [],
                "min_experience_years": 0,
                "tech_skills": [],
                "soft_skills": [],
                "domain": "General",
            }
        requirements = JobRequirements(**{k: parsed.get(k, v) for k, v in {
            "role_title": "Unknown Role",
            "must_have": [],
            "nice_to_have": [],
            "min_experience_years": 0,
            "tech_skills": [],
            "soft_skills": [],
            "domain": "General",
        }.items()})
        msg = AIMessage(
            content=f"Extracted requirements for **{requirements['role_title']}**:\n"
                    f"- Must Have ({len(requirements['must_have'])} items)\n"
                    f"- Nice to Have ({len(requirements['nice_to_have'])} items)\n"
                    f"- Min Experience: {requirements['min_experience_years']} years"
        )
        return {"job_requirements": requirements, "workflow_stage": "requirements_extracted",
                "messages": [msg]}

    # ── 4. Index Resumes ────────────────────────────────────────────────
    def index_resumes_node(state: AgentState) -> Dict[str, Any]:
        """Load all resumes and ensure RAG index is up to date."""
        resume_files = list_resumes()
        if not resume_files:
            return {"error": "No resumes found in sample_resumes/.", "all_candidates": []}

        # Build RAG index if not ready
        if not rag.is_ready():
            rag.build_index(resume_files)

        candidates: List[CandidateInfo] = []
        for fp in resume_files:
            candidates.append(CandidateInfo(
                candidate_id=get_candidate_id(fp),
                name=get_candidate_name(fp),
                file_path=fp,
                resume_text=load_text_file(fp),
            ))

        msg = AIMessage(content=f"Loaded and indexed **{len(candidates)}** resumes.")
        return {"all_candidates": candidates, "workflow_stage": "resumes_indexed",
                "messages": [msg]}

    # ── 5. Screen Round 1 – RAG filter ──────────────────────────────────
    def screen_round1_node(state: AgentState) -> Dict[str, Any]:
        """
        Round 1: Use RAG semantic search to shortlist the most relevant
        candidates (up to 10) from the full pool.
        """
        requirements = state.get("job_requirements", {})
        all_candidates = state.get("all_candidates", [])

        if not all_candidates:
            return {"shortlist": [], "screening_round": 1}

        # For small pools (≤10), pass all through
        if len(all_candidates) <= 10:
            shortlist = all_candidates
        else:
            rag_hits = rag.search_by_requirements(requirements, k=10)
            hit_ids = {h["candidate_id"] for h in rag_hits}
            shortlist = [c for c in all_candidates if c["candidate_id"] in hit_ids]
            if not shortlist:
                shortlist = all_candidates[:10]

        msg = AIMessage(
            content=f"Round 1 screening: **{len(shortlist)}** candidates selected for deep analysis."
        )
        return {"shortlist": shortlist, "screening_round": 1, "messages": [msg]}

    # ── 6. Screen Round 2 – Deep LLM scoring ────────────────────────────
    def screen_round2_node(state: AgentState) -> Dict[str, Any]:
        """
        Round 2: Score each shortlisted candidate in detail using the LLM.
        """
        requirements = state.get("job_requirements", {})
        shortlist = state.get("shortlist", [])

        if not shortlist or not requirements:
            return {"candidate_scores": [], "screening_round": 2}

        scores: List[CandidateScore] = []
        for candidate in shortlist:
            score = _score_from_llm(llm, candidate, requirements)
            scores.append(score)

        scores.sort(key=lambda s: s["overall_score"], reverse=True)

        msg = AIMessage(
            content=f"Round 2 deep analysis complete. Top candidate: "
                    f"**{scores[0]['name']}** ({scores[0]['overall_score']:.1f}/100)"
            if scores else "Round 2 complete – no valid scores produced."
        )
        return {"candidate_scores": scores, "screening_round": 2, "messages": [msg]}

    # ── 7. Screen Round 3 – Final recommendations ───────────────────────
    def screen_round3_node(state: AgentState) -> Dict[str, Any]:
        """
        Round 3: Confirm final hire/no-hire tiers and update shortlist to top 5.
        """
        scores = state.get("candidate_scores", [])
        if not scores:
            return {"screening_round": 3}

        # Final shortlist: top 5 by overall score
        final_shortlist = scores[:5]

        # Attach final recommendation labels (already set in round 2)
        msg = AIMessage(
            content=(
                "Round 3 complete. Final recommendations:\n"
                + "\n".join(
                    f"- **{s['name']}**: {s['recommendation']} ({s['overall_score']:.1f}/100)"
                    for s in final_shortlist
                )
            )
        )
        return {"shortlist": final_shortlist, "screening_round": 3, "messages": [msg]}

    # ── 8. Generate Report ───────────────────────────────────────────────
    def generate_report_node(state: AgentState) -> Dict[str, Any]:
        """Generate a comprehensive Markdown match report."""
        requirements = state.get("job_requirements", {})
        scores = state.get("candidate_scores", [])

        if not scores:
            return {"final_report": "No candidates to report on.", "workflow_stage": "report_ready"}

        scores_json = json.dumps(
            [
                {k: v for k, v in s.items() if k != "improvement_tips"}
                for s in scores
            ],
            indent=2,
        )

        prompt = REPORT_GENERATION_PROMPT.format(
            role_title=requirements.get("role_title", "the role"),
            date=date.today().isoformat(),
            scores_json=scores_json[:4000],
        )
        response = llm.invoke([
            SystemMessage(content="You are a professional talent acquisition specialist."),
            HumanMessage(content=prompt),
        ])
        report = response.content

        # Persist to disk
        report_path = str(REPORTS_DIR / "candidate_report.md")
        save_text_file(report_path, report)

        msg = AIMessage(content="Match report generated and saved to `reports/candidate_report.md`.")
        return {"final_report": report, "workflow_stage": "report_ready", "messages": [msg]}

    # ── 9. Human Feedback (interrupt) ───────────────────────────────────
    def human_feedback_node(state: AgentState) -> Dict[str, Any]:
        """
        Pause execution and wait for human input via LangGraph interrupt.
        The CLI resumes the graph with Command(resume=<user_input>).
        """
        stage = state.get("workflow_stage", "report_ready")
        top = (state.get("candidate_scores") or [{}])[0]
        top_name = top.get("name", "N/A")
        top_score = top.get("overall_score", 0)

        feedback = interrupt({
            "stage": stage,
            "top_candidate": f"{top_name} ({top_score:.1f}/100)",
            "prompt": (
                "Report ready. What would you like to do?\n"
                "  • Type 'done' / 'exit' to finish\n"
                "  • Type 'compare <name1> <name2>' to compare candidates\n"
                "  • Type 'questions <name>' to get interview questions\n"
                "  • Or describe adjustments to re-rank (e.g. 'give more weight to AWS')"
            ),
        })
        msg = HumanMessage(content=str(feedback))
        return {"human_feedback": str(feedback), "workflow_stage": "awaiting_feedback",
                "messages": [msg]}

    # ── 10. Refine Results ───────────────────────────────────────────────
    def refine_results_node(state: AgentState) -> Dict[str, Any]:
        """Re-rank candidates based on human feedback."""
        feedback = state.get("human_feedback", "")
        requirements = state.get("job_requirements", {})
        scores = state.get("candidate_scores", [])

        if not scores or not requirements:
            return {"workflow_stage": "refined"}

        scores_summary = "\n".join(
            f"- {s['name']}: {s['overall_score']:.1f}/100 ({s['recommendation']})"
            for s in scores
        )

        prompt = REFINEMENT_PROMPT.format(
            current_requirements=json.dumps(requirements, indent=2),
            feedback=feedback,
            current_scores_summary=scores_summary,
        )
        response = llm.invoke([
            SystemMessage(content="You are a talent acquisition expert. Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
        parsed = extract_json_from_text(response.content)

        if not parsed:
            msg = AIMessage(content="Could not parse refinement instructions. Keeping current ranking.")
            return {"workflow_stage": "refined", "messages": [msg]}

        # Apply revised scores
        revised: Dict[str, float] = parsed.get("revised_scores", {})
        updated_req = parsed.get("updated_requirements", requirements)
        explanation = parsed.get("explanation", "Rankings adjusted.")

        new_scores: List[CandidateScore] = []
        for score in scores:
            cid = score["candidate_id"]
            new_score = dict(score)
            if cid in revised:
                new_score["overall_score"] = float(revised[cid])
                # Update recommendation tier
                os_ = float(revised[cid])
                if os_ >= 80:
                    new_score["recommendation"] = "Strong Hire"
                elif os_ >= 65:
                    new_score["recommendation"] = "Hire"
                elif os_ >= 45:
                    new_score["recommendation"] = "Maybe"
                else:
                    new_score["recommendation"] = "No Hire"
            new_scores.append(CandidateScore(**new_score))

        new_scores.sort(key=lambda s: s["overall_score"], reverse=True)

        msg = AIMessage(content=f"Rankings updated. {explanation}\nNew top candidate: **{new_scores[0]['name']}**")
        return {
            "job_requirements": updated_req,
            "candidate_scores": new_scores,
            "shortlist": new_scores[:5],
            "workflow_stage": "refined",
            "messages": [msg],
        }

    # ── 11. Compare Candidates ───────────────────────────────────────────
    def compare_candidates_node(state: AgentState) -> Dict[str, Any]:
        """Generate a head-to-head comparison for requested candidates."""
        from prompts import COMPARISON_PROMPT

        feedback = state.get("human_feedback", "")
        scores = state.get("candidate_scores", [])
        requirements = state.get("job_requirements", {})
        messages_input = state.get("messages", [])
        latest = messages_input[-1].content if messages_input else feedback

        # Try to find candidate names in the query
        target_scores = []
        query_lower = latest.lower()
        for score in scores:
            if score["name"].lower() in query_lower or score["candidate_id"] in query_lower:
                target_scores.append(score)

        # Fall back to top 2 if names not found
        if len(target_scores) < 2:
            target_scores = scores[:2]

        if len(target_scores) < 2:
            msg = AIMessage(content="Not enough candidates to compare.")
            return {"comparison_report": "Not enough candidates.", "workflow_stage": "compared",
                    "messages": [msg]}

        candidates_data_parts = []
        for s in target_scores:
            # Find full resume text
            all_cands = state.get("all_candidates", [])
            resume_text = next(
                (c["resume_text"] for c in all_cands if c["candidate_id"] == s["candidate_id"]),
                "Resume text not available.",
            )
            candidates_data_parts.append(
                f"### {s['name']} (Score: {s['overall_score']:.1f}/100)\n"
                f"Strengths: {', '.join(s.get('strengths', []))}\n"
                f"Gaps: {', '.join(s.get('gaps', []))}\n"
                f"{truncate_text(resume_text, 800)}"
            )

        prompt = COMPARISON_PROMPT.format(
            role_title=requirements.get("role_title", "the role"),
            must_have=", ".join(requirements.get("must_have", [])),
            nice_to_have=", ".join(requirements.get("nice_to_have", [])),
            candidates_data="\n\n".join(candidates_data_parts),
            candidate_names=" vs ".join(s["name"] for s in target_scores),
        )
        response = llm.invoke([
            SystemMessage(content="You are a senior technical recruiter."),
            HumanMessage(content=prompt),
        ])
        comparison = response.content

        report_path = str(REPORTS_DIR / "comparison_report.md")
        save_text_file(report_path, comparison)

        msg = AIMessage(content=comparison[:500] + "\n\n*(Full report saved to reports/comparison_report.md)*")
        return {"comparison_report": comparison, "workflow_stage": "compared", "messages": [msg]}

    # ── 12. Generate Interview Questions ────────────────────────────────
    def generate_questions_node(state: AgentState) -> Dict[str, Any]:
        """Generate tailored interview questions for a specific candidate."""
        from prompts import INTERVIEW_QUESTIONS_PROMPT

        feedback = state.get("human_feedback", "")
        scores = state.get("candidate_scores", [])
        requirements = state.get("job_requirements", {})
        messages_input = state.get("messages", [])
        latest = messages_input[-1].content if messages_input else feedback

        # Find the target candidate from query
        target: Optional[CandidateScore] = None
        query_lower = latest.lower()
        for score in scores:
            if score["name"].lower() in query_lower or score["candidate_id"] in query_lower:
                target = score
                break
        if target is None and scores:
            target = scores[0]  # default to top candidate

        if target is None:
            msg = AIMessage(content="No candidate found to generate questions for.")
            return {"workflow_stage": "questions_generated", "messages": [msg]}

        all_cands = state.get("all_candidates", [])
        resume_text = next(
            (c["resume_text"] for c in all_cands if c["candidate_id"] == target["candidate_id"]),
            "",
        )

        prompt = INTERVIEW_QUESTIONS_PROMPT.format(
            role_title=requirements.get("role_title", "the role"),
            must_have=", ".join(requirements.get("must_have", [])),
            nice_to_have=", ".join(requirements.get("nice_to_have", [])),
            candidate_name=target["name"],
            resume_text=resume_text[:1500],
        )
        response = llm.invoke([
            SystemMessage(content="You are a senior technical interviewer. Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
        parsed = extract_json_from_text(response.content) or {}

        existing = state.get("interview_questions", {}) or {}
        existing[target["candidate_id"]] = (
            parsed.get("technical_questions", [])
            + parsed.get("behavioral_questions", [])
            + parsed.get("gap_probe_questions", [])
            + parsed.get("culture_fit_questions", [])
        )

        formatted = "\n".join(
            f"{i+1}. {q}" for i, q in enumerate(existing[target["candidate_id"]])
        )
        msg = AIMessage(
            content=f"**Interview Questions for {target['name']}:**\n\n{formatted}"
        )
        return {"interview_questions": existing, "workflow_stage": "questions_generated",
                "messages": [msg]}

    # ── 13. Chat Response ────────────────────────────────────────────────
    def chat_response_node(state: AgentState) -> Dict[str, Any]:
        """Answer a general conversational query about the session."""
        messages_input = state.get("messages", [])
        latest = messages_input[-1].content if messages_input else ""

        scores = state.get("candidate_scores", [])
        requirements = state.get("job_requirements", {})
        top = scores[0] if scores else {}

        system = CHAT_SYSTEM_PROMPT.format(
            role_title=requirements.get("role_title", "Not set"),
            candidate_names=", ".join(s["name"] for s in scores) or "None evaluated yet",
            top_candidate=f"{top.get('name', 'N/A')} ({top.get('overall_score', 0):.1f}/100)" if top else "N/A",
        )

        history = [SystemMessage(content=system)] + list(state.get("messages", []))
        response = llm.invoke(history)
        return {"workflow_stage": "chat_responded", "messages": [response]}

    # ------------------------------------------------------------------ #
    #  ROUTING FUNCTIONS                                                  #
    # ------------------------------------------------------------------ #

    def route_by_intent(state: AgentState) -> str:
        intent = state.get("intent", "chat")
        has_jd = bool(state.get("jd_text", "").strip())
        has_scores = bool(state.get("candidate_scores"))

        if intent == "analyze_jd" and has_jd:
            return "parse_jd"
        elif intent == "compare" and has_scores:
            return "compare_candidates"
        elif intent == "questions" and has_scores:
            return "generate_questions"
        elif intent == "refine" and has_scores:
            return "refine_results"
        else:
            return "chat_response"

    def route_after_feedback(state: AgentState) -> str:
        feedback = (state.get("human_feedback") or "").lower().strip()
        done_words = {"done", "exit", "quit", "q", "no", "finish", "end", "thanks", "thank you", "bye", ""}
        if feedback in done_words:
            return END

        if any(w in feedback for w in ["compare", " vs ", "versus", "side by side"]):
            return "compare_candidates"
        if any(w in feedback for w in ["interview", "question", "screen", "ask"]):
            return "generate_questions"
        return "refine_results"

    def route_after_parse(state: AgentState) -> str:
        if state.get("error"):
            return "chat_response"
        return "extract_requirements"

    # ------------------------------------------------------------------ #
    #  BUILD THE GRAPH                                                    #
    # ------------------------------------------------------------------ #

    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("intent_router", intent_router_node)
    workflow.add_node("parse_jd", parse_jd_node)
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("index_resumes", index_resumes_node)
    workflow.add_node("screen_round1", screen_round1_node)
    workflow.add_node("screen_round2", screen_round2_node)
    workflow.add_node("screen_round3", screen_round3_node)
    workflow.add_node("generate_report", generate_report_node)
    workflow.add_node("human_feedback", human_feedback_node)
    workflow.add_node("refine_results", refine_results_node)
    workflow.add_node("compare_candidates", compare_candidates_node)
    workflow.add_node("generate_questions", generate_questions_node)
    workflow.add_node("chat_response", chat_response_node)

    # Entry point
    workflow.add_edge(START, "intent_router")

    # Intent routing
    workflow.add_conditional_edges(
        "intent_router",
        route_by_intent,
        {
            "parse_jd": "parse_jd",
            "compare_candidates": "compare_candidates",
            "generate_questions": "generate_questions",
            "refine_results": "refine_results",
            "chat_response": "chat_response",
        },
    )

    # JD analysis pipeline
    workflow.add_conditional_edges(
        "parse_jd",
        route_after_parse,
        {
            "extract_requirements": "extract_requirements",
            "chat_response": "chat_response",
        },
    )
    workflow.add_edge("extract_requirements", "index_resumes")
    workflow.add_edge("index_resumes", "screen_round1")
    workflow.add_edge("screen_round1", "screen_round2")
    workflow.add_edge("screen_round2", "screen_round3")
    workflow.add_edge("screen_round3", "generate_report")
    workflow.add_edge("generate_report", "human_feedback")

    # Human feedback routing
    workflow.add_conditional_edges(
        "human_feedback",
        route_after_feedback,
        {
            END: END,
            "compare_candidates": "compare_candidates",
            "generate_questions": "generate_questions",
            "refine_results": "refine_results",
        },
    )

    # After compare / questions / refine → back to human feedback
    workflow.add_edge("refine_results", "generate_report")
    workflow.add_edge("compare_candidates", "human_feedback")
    workflow.add_edge("generate_questions", "human_feedback")

    # Chat always ends
    workflow.add_edge("chat_response", END)

    return workflow
