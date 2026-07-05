# Resume Matching Agent – State Machine Diagram

## LangGraph Workflow

```mermaid
stateDiagram-v2
    [*] --> intent_router : User Query

    intent_router --> parse_jd : intent = analyze_jd
    intent_router --> compare_candidates : intent = compare
    intent_router --> generate_questions : intent = questions
    intent_router --> refine_results : intent = refine
    intent_router --> chat_response : intent = chat

    parse_jd --> extract_requirements : JD valid
    parse_jd --> chat_response : JD missing / error

    extract_requirements --> index_resumes
    index_resumes --> screen_round1

    screen_round1 --> screen_round2 : RAG top-N selected
    note right of screen_round1
        Round 1: Semantic search
        selects top 10 candidates
    end note

    screen_round2 --> screen_round3 : LLM scores all
    note right of screen_round2
        Round 2: LLM scores each
        candidate on must-have,
        nice-to-have, experience
    end note

    screen_round3 --> generate_report : Final tier assigned
    note right of screen_round3
        Round 3: Strong Hire /
        Hire / Maybe / No Hire
    end note

    generate_report --> human_feedback : Report saved to disk
    note right of generate_report
        Markdown report persisted
        to reports/candidate_report.md
    end note

    human_feedback --> [*] : "done" / "exit"
    human_feedback --> refine_results : adjustment feedback
    human_feedback --> compare_candidates : "compare X and Y"
    human_feedback --> generate_questions : "questions for X"

    refine_results --> generate_report : Updated scores
    compare_candidates --> human_feedback : Comparison report ready
    generate_questions --> human_feedback : Questions ready

    chat_response --> [*]
```

---

## Node Descriptions

| Node | Role | Input | Output |
|---|---|---|---|
| **intent_router** | Classify user query using LLM | User message | `intent` field |
| **parse_jd** | Validate JD text is present | `jd_text` | Stage check |
| **extract_requirements** | LLM parses JD → structured requirements | `jd_text` | `job_requirements` |
| **index_resumes** | Load resumes + build ChromaDB index | File system | `all_candidates` |
| **screen_round1** | RAG semantic search → shortlist | Requirements + RAG | `shortlist` |
| **screen_round2** | LLM scores each shortlisted candidate | `shortlist` | `candidate_scores` |
| **screen_round3** | Finalise tier labels + top-5 | `candidate_scores` | Updated `shortlist` |
| **generate_report** | LLM writes Markdown match report | All scores | `final_report` |
| **human_feedback** | `interrupt()` — pause for user input | Current state | `human_feedback` |
| **refine_results** | Re-rank based on feedback | Feedback + scores | Updated scores |
| **compare_candidates** | LLM side-by-side comparison | Candidate data | `comparison_report` |
| **generate_questions** | LLM interview questions per candidate | Resume + requirements | `interview_questions` |
| **chat_response** | Answer conversational queries | Messages + context | AI reply |

---

## State Fields (AgentState)

```
AgentState
├── messages              List[BaseMessage]   – full chat history (auto-merged)
├── jd_text               str                 – raw job description text
├── jd_filename           str                 – source filename
├── job_requirements      JobRequirements     – parsed structured requirements
│     ├── role_title
│     ├── must_have        []
│     ├── nice_to_have     []
│     ├── min_experience_years
│     ├── tech_skills      []
│     ├── soft_skills      []
│     └── domain
├── all_candidates        List[CandidateInfo] – all loaded resumes
├── candidate_scores      List[CandidateScore]– scored + ranked candidates
├── shortlist             List[CandidateScore]– top-5 finalists
├── screening_round       int                 – 1 | 2 | 3
├── human_feedback        str                 – latest user feedback text
├── workflow_stage        str                 – current stage label
├── intent                str                 – classified intent
├── final_report          str                 – Markdown match report
├── comparison_report     str                 – Markdown comparison
├── interview_questions   Dict[id, List[str]] – per-candidate questions
└── error                 Optional[str]       – error message if any
```

---

## Routing Logic

```
route_by_intent(state):
    analyze_jd  → parse_jd         (requires jd_text)
    compare     → compare_candidates (requires candidate_scores)
    questions   → generate_questions (requires candidate_scores)
    refine      → refine_results    (requires candidate_scores)
    chat        → chat_response     (always available)

route_after_feedback(state):
    "done" / "exit" / ""           → END
    contains "compare" / "vs"      → compare_candidates
    contains "interview" / "questions" → generate_questions
    <anything else>                → refine_results
```
