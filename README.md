# Resume Matching Agent

An intelligent LangGraph-powered agent that matches candidate resumes against job descriptions using multi-round screening, RAG search, and a conversational human feedback loop.

---

## Architecture

```
START --> intent_router
           |-- analyze_jd --> parse_jd --> extract_requirements
           |                   --> index_resumes (ChromaDB RAG)
           |                   --> screen_round1 (semantic filter)
           |                   --> screen_round2 (LLM deep scoring)
           |                   --> screen_round3 (hire/no-hire tiers)
           |                   --> generate_report --> human_feedback
           |-- compare     --> compare_candidates --> human_feedback
           |-- questions   --> generate_questions --> human_feedback
           |-- refine      --> refine_results --> generate_report
           `-- chat        --> chat_response --> END
```

## Features

- **Part A – Agent Architecture**: LangGraph `StateGraph` with 13 nodes, typed `AgentState`, LangGraph `interrupt()` for human-in-the-loop
- **Part B – Conversational Interface**: Natural language queries routed by LLM intent classifier; iterative re-ranking with explanation
- **Part C – Multi-Round Screening**: Round 1 (RAG), Round 2 (LLM scoring), Round 3 (final tiers); detailed explainability reports

---

## Project Structure

```
resume-matching-agent/
├── app.py                  Entry point (CLI + demo mode)
├── chat_cli.py             Interactive Rich CLI
├── matching_agent.py       ResumeMatcher class (main API)
├── graph.py                LangGraph StateGraph (all 13 nodes)
├── state.py                AgentState TypedDict definitions
├── tools.py                LangChain @tool definitions
├── rag_search.py           ChromaDB RAG engine
├── prompts.py              All LLM prompt templates
├── utils.py                File I/O and formatting helpers
├── requirements.txt        Python dependencies
├── .env.example            Environment variable template
├── sample_jds/
│   ├── python_developer.txt
│   └── react_developer.txt
├── sample_resumes/
│   ├── john_doe.txt        Senior Python developer (5 yrs)
│   ├── jane_smith.txt      Full-stack engineer (4 yrs)
│   └── alex_johnson.txt    Junior React developer (1.5 yrs)
├── reports/
│   ├── candidate_report.md
│   └── comparison_report.md
├── diagrams/
│   └── state_machine.md    Mermaid state diagram + node table
└── test_cases.md           5 conversation flow test scenarios
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
```

### 3. Run

**Interactive CLI:**
```bash
python app.py
python app.py --jd sample_jds/python_developer.txt
python app.py --model gpt-4o
```

**Demo mode (non-interactive):**
```bash
python app.py --demo
```

---

## Example Conversation

```
You: analyze sample_jds/python_developer.txt

  [Classifying intent]
  [Parsing job description]
  [Extracting requirements – 8 must-haves, 8 nice-to-haves]
  [Indexing 3 resumes (ChromaDB RAG)]
  [Round 1: RAG screening – 3 candidates]
  [Round 2: Deep LLM scoring]
  [Round 3: Final recommendations]
  [Generating match report]

  Rank  Name           Score   Must-Have%  Rec
  1     John Doe       91.5    95%         Strong Hire
  2     Jane Smith     72.0    70%         Hire
  3     Alex Johnson   21.0    10%         No Hire

Feedback: compare John Doe and Jane Smith
  [Side-by-side comparison generated]

Feedback: generate interview questions for Jane Smith
  [10 targeted questions generated]

Feedback: give more weight to AWS experience
  [Rankings re-computed with updated criteria]

Feedback: done
  [Final report displayed and saved to reports/candidate_report.md]
```

---

## Deliverables

| Deliverable | Location |
|---|---|
| LangGraph agent implementation | `matching_agent.py`, `graph.py` |
| State machine diagram | `diagrams/state_machine.md` |
| CLI chat interface | `chat_cli.py`, `app.py` |
| 5+ test conversation flows | `test_cases.md` |
| Sample JDs + resumes | `sample_jds/`, `sample_resumes/` |
| Generated reports | `reports/` |
