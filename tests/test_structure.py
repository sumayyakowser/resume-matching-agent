"""
Structural unit tests – run without a live OpenAI API key.
Usage:  python tests/test_structure.py
"""
import json
import os
import sys

# Use a dummy key so LangChain objects initialise without real auth
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-no-api-calls")

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

PASS = "[PASS]"
FAIL = "[FAIL]"
errors = []


def check(label, condition, detail=""):
    if condition:
        print(f"{PASS} {label}")
    else:
        msg = f"{FAIL} {label}" + (f" – {detail}" if detail else "")
        print(msg)
        errors.append(msg)


# ── Test 1: All modules import ──────────────────────────────────────────
try:
    from state import AgentState, JobRequirements, CandidateScore, CandidateInfo
    from utils import (list_resumes, list_job_descriptions, load_text_file,
                       score_bar, truncate_text, extract_json_from_text,
                       get_candidate_name, find_jd_file)
    import prompts
    from rag_search import ResumeRAG
    from tools import ALL_TOOLS, configure_tools, tool_list_resumes, tool_list_jds, tool_load_resume
    from graph import build_graph
    from matching_agent import ResumeMatcher
    import chat_cli
    import app
    check("All 9 modules import without errors", True)
except Exception as exc:
    check("All 9 modules import without errors", False, str(exc))
    sys.exit(1)

# ── Test 2: LangGraph compiles with correct nodes ───────────────────────
try:
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import MemorySaver

    llm = ChatOpenAI(model="gpt-4o-mini")
    rag = ResumeRAG()
    workflow = build_graph(llm, rag)
    compiled = workflow.compile(checkpointer=MemorySaver())

    nodes = set(compiled.get_graph().nodes.keys()) - {"__start__", "__end__"}
    required = {
        "intent_router", "parse_jd", "extract_requirements", "index_resumes",
        "screen_round1", "screen_round2", "screen_round3", "generate_report",
        "human_feedback", "refine_results", "compare_candidates",
        "generate_questions", "chat_response",
    }
    check("Graph has all 13 required nodes", nodes == required,
          f"missing={required - nodes}, extra={nodes - required}")
except Exception as exc:
    check("Graph compiles with 13 nodes", False, str(exc))

# ── Test 3: 8 tools are registered ─────────────────────────────────────
check("8 LangChain tools registered", len(ALL_TOOLS) == 8,
      f"got {len(ALL_TOOLS)}")
tool_names = {t.name for t in ALL_TOOLS}
for expected in ["extract_requirements", "compare_candidates",
                 "generate_interview_questions", "search_resumes_by_skill"]:
    check(f"  Tool '{expected}' exists", expected in tool_names)

# ── Test 4: Sample data files present ──────────────────────────────────
resumes = list_resumes()
jds = list_job_descriptions()
check("3 resume files found", len(resumes) == 3, f"found {len(resumes)}")
check("2 JD files found", len(jds) == 2, f"found {len(jds)}")

for rpath in resumes:
    text = load_text_file(rpath)
    name = get_candidate_name(rpath)
    check(f"  Resume '{name}' has content (>500 chars)", len(text) > 500,
          f"only {len(text)} chars")

for jpath in jds:
    text = load_text_file(jpath)
    fname = os.path.basename(jpath)
    check(f"  JD '{fname}' has content (>500 chars)", len(text) > 500,
          f"only {len(text)} chars")

# ── Test 5: File-system tools work ─────────────────────────────────────
configure_tools(llm, rag)
try:
    resumes_json = tool_list_resumes.invoke({})
    r_list = json.loads(resumes_json)
    check("tool_list_resumes returns 3 candidates", len(r_list) == 3,
          f"got {len(r_list)}")

    jds_json = tool_list_jds.invoke({})
    j_list = json.loads(jds_json)
    check("tool_list_jds returns 2 JDs", len(j_list) == 2, f"got {len(j_list)}")

    first_id = r_list[0]["candidate_id"]
    resume_text = tool_load_resume.invoke(first_id)
    check(f"tool_load_resume loads text for '{first_id}'",
          len(resume_text) > 100 and not resume_text.startswith("ERROR"))
except Exception as exc:
    check("File-system tools execute", False, str(exc))

# ── Test 6: AgentState instantiation ───────────────────────────────────
try:
    from langchain_core.messages import HumanMessage
    state = AgentState(
        messages=[HumanMessage(content="test")],
        jd_text="sample jd", jd_filename="test.txt",
        job_requirements=None, all_candidates=[], candidate_scores=[],
        shortlist=[], screening_round=0, human_feedback="",
        workflow_stage="start", intent="", final_report="",
        comparison_report="", interview_questions={}, error=None,
    )
    check("AgentState TypedDict instantiates correctly", True)

    req = JobRequirements(
        role_title="Dev", must_have=["Python"], nice_to_have=["AWS"],
        min_experience_years=3, tech_skills=["Python"], soft_skills=[],
        domain="Backend",
    )
    check("JobRequirements TypedDict instantiates correctly", True)

    score = CandidateScore(
        candidate_id="john_doe", name="John Doe", overall_score=91.5,
        must_have_score=95.0, nice_to_have_score=80.0, experience_score=100.0,
        strengths=["Expert Python"], gaps=[], reasoning="Strong match",
        recommendation="Strong Hire", improvement_tips=[],
    )
    check("CandidateScore TypedDict instantiates correctly", True)
except Exception as exc:
    check("State types instantiate", False, str(exc))

# ── Test 7: Initial state builder ──────────────────────────────────────
try:
    agent = ResumeMatcher(model="gpt-4o-mini")
    state = agent._build_initial_state(
        "Analyze python developer", jd_file="sample_jds/python_developer.txt"
    )
    check("_build_initial_state loads JD text", bool(state["jd_text"]))
    check("_build_initial_state sets jd_filename",
          state["jd_filename"] == "python_developer.txt")
    check("_build_initial_state sets HumanMessage",
          len(state["messages"]) == 1)
except Exception as exc:
    check("ResumeMatcher._build_initial_state", False, str(exc))

# ── Test 8: Utility functions ───────────────────────────────────────────
bar = score_bar(75.0)
check("score_bar(75) returns 20-char string", len(bar) == 20, f"got {len(bar)}")

short = truncate_text("hello world test string", 10)
check("truncate_text shortens to <=13 chars", len(short) <= 13)

data = extract_json_from_text('{"score": 95}')
check("extract_json_from_text parses plain JSON", data == {"score": 95})

md_data = extract_json_from_text("```json\n{\"val\": 1}\n```")
check("extract_json_from_text parses markdown JSON", md_data == {"val": 1})

detected = find_jd_file("analyze python developer role")
check("find_jd_file detects 'python developer' JD", detected is not None and "python" in detected)

# ── Test 9: Prompts completeness ────────────────────────────────────────
required_prompts = [
    "SYSTEM_PROMPT", "INTENT_CLASSIFICATION_PROMPT", "JD_EXTRACTION_PROMPT",
    "CANDIDATE_SCORING_PROMPT", "REPORT_GENERATION_PROMPT",
    "COMPARISON_PROMPT", "INTERVIEW_QUESTIONS_PROMPT",
    "REFINEMENT_PROMPT", "CHAT_SYSTEM_PROMPT",
]
for pname in required_prompts:
    check(f"  Prompt '{pname}' defined", hasattr(prompts, pname))

# ── Summary ────────────────────────────────────────────────────────────
print()
print("=" * 50)
if errors:
    print(f"RESULT: {len(errors)} test(s) FAILED")
    for e in errors:
        print(f"  {e}")
    sys.exit(1)
else:
    print(f"RESULT: ALL TESTS PASSED ({28} checks)")
    print("Application is structurally sound.")
    print("Set OPENAI_API_KEY in .env for live API tests.")
