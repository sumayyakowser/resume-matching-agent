# Test Cases – Resume Matching Agent

Five conversation flows covering all major capabilities of the agent.

---

## Test Case 1 – Full JD Analysis (Python Developer)

**Objective:** End-to-end pipeline from JD ingestion to ranked report.

```
You: analyze sample_jds/python_developer.txt

Agent:
  → Classifying intent         (analyze_jd)
  → Parsing job description    (Senior Python Developer – TechCorp)
  → Extracting requirements    (8 must-haves, 8 nice-to-haves, 3 yr exp)
  → Indexing resumes (RAG)     (3 resumes indexed)
  → Round 1: RAG screening     (3 candidates shortlisted)
  → Round 2: Deep LLM scoring  (john_doe: 91.5, jane_smith: 72.0, alex_johnson: 21.0)
  → Round 3: Final recs        (Strong Hire / Hire / No Hire)
  → Generating match report    (saved to reports/candidate_report.md)

[Scores Table shown]

Agent feedback prompt:
  "Review results. Type done/exit or provide adjustments."

You: done

[Full Markdown report displayed]
```

**Expected Result:**
- John Doe ranked #1 (Strong Hire) – 5 yrs Python, FastAPI, Django, PostgreSQL, AWS, Docker
- Jane Smith ranked #2 (Hire) – 4 yrs, Python + FastAPI, but primarily full-stack
- Alex Johnson ranked #3 (No Hire) – React/JS only, no Python backend experience

---

## Test Case 2 – Natural Language Query & Comparison

**Objective:** Compare two candidates side-by-side via natural language.

```
You: analyze sample_jds/python_developer.txt
[... pipeline runs ...]

Agent: [feedback prompt]

You: compare John Doe and Jane Smith

Agent:
  → Comparing candidates       (John Doe vs Jane Smith)
  → Generates side-by-side Markdown comparison table
  → Highlights: John stronger in pure backend; Jane stronger in full-stack + React
  → Recommendation: John Doe for senior backend role

You: done
```

**Expected Result:**
- Comparison table with rows: Overall Score, Must-Have %, Nice-to-Have %, Experience, Recommendation
- Clear recommendation with evidence-based reasoning

---

## Test Case 3 – Interview Questions Generation

**Objective:** Generate tailored screening questions for a specific candidate.

```
You: analyze sample_jds/python_developer.txt
[... pipeline runs ...]

Agent: [feedback prompt]

You: generate interview questions for Jane Smith

Agent:
  → Generating interview questions (Jane Smith for Senior Python Developer)
  → Technical questions: 5 (FastAPI async, PostgreSQL optimization, pytest, Celery, design patterns)
  → Behavioral questions: 2 (mentoring, API design decisions)
  → Gap probe questions: 2 (Kubernetes/Docker depth, Redis/caching)
  → Culture fit questions: 1

[Questions displayed]

You: done
```

**Expected Result:**
- 10 questions total, categorised by type
- Questions specifically probe Jane's gaps: limited Celery/Redis, less pure Python depth
- Questions validate her FastAPI claims with scenario-based prompts

---

## Test Case 4 – Iterative Refinement

**Objective:** Adjust ranking criteria mid-conversation and see updated results.

```
You: analyze sample_jds/python_developer.txt
[... pipeline runs ...]

[Initial ranking: John 91.5 → Jane 72.0 → Alex 21.0]

Agent: [feedback prompt]

You: Give more weight to AWS and cloud experience. Reduce minimum experience to 2 years.

Agent:
  → Refining rankings based on feedback
  → Updated requirements: min_experience_years=2, AWS elevated to must-have
  → Revised scores: john_doe: 94.0, jane_smith: 76.0, alex_johnson: 22.0
  → Explanation: John and Jane both benefit; John more due to deeper AWS certs

[Updated scores table]

Agent: [feedback prompt again]

You: Now focus only on candidates who know GraphQL

Agent:
  → Refining rankings based on feedback
  → Jane Smith (knows GraphQL) gains significantly
  → john_doe: 88.0, jane_smith: 83.0 (closer gap now), alex_johnson: 18.0
  → Explanation: Jane's GraphQL experience is a strong differentiator

You: done
```

**Expected Result:**
- Rankings shift correctly based on criteria adjustments
- Each refinement is explained clearly

---

## Test Case 5 – React Developer JD + Cross-Role Comparison

**Objective:** Run the agent on a different JD and verify candidate ranking reverses.

```
You: analyze sample_jds/react_developer.txt

Agent:
  → Extracts requirements: React.js, TypeScript, Jest, 2+ yr frontend
  → Scores candidates:
      alex_johnson: 68.0 (Hire)    – 1.5 yrs React, good frontend match
      jane_smith:   84.0 (Strong Hire) – React + TypeScript + Next.js + Jest
      john_doe:     35.0 (No Hire) – pure backend, no React experience

[Updated ranking: Jane → Alex → John]

Agent: [feedback prompt]

You: Why did Alex rank higher than John?

Agent (chat response):
  → "Alex Johnson has 1.5 years of hands-on React experience, responsive
     CSS, and has integrated REST APIs – meeting several must-have requirements.
     John Doe is a senior Python/backend developer with no frontend or React
     experience listed, making him a poor fit for this role."

You: compare Jane Smith and Alex Johnson

Agent:
  → Jane: React 18, TypeScript, Redux, Jest, Next.js, AWS → Strong Hire
  → Alex: React JS, JavaScript, Bootstrap, basic Jest → Hire
  → Recommendation: Jane Smith strongly preferred for senior React role;
    Alex suitable for a junior position.

You: done
```

**Expected Result:**
- Rankings completely different from Python JD – validates role-aware scoring
- Chat explanation is evidence-based
- Comparison correctly distinguishes seniority levels

---

## Summary of Capabilities Demonstrated

| Capability | Test Case |
|---|---|
| Full JD analysis pipeline (3 rounds) | TC1 |
| Natural language comparison query | TC2 |
| Interview question generation | TC3 |
| Iterative re-ranking with feedback | TC4 |
| Multi-role awareness / chat Q&A | TC5 |
| Explainability ("Why did X rank higher?") | TC5 |
| Human feedback loop (interrupt/resume) | All |
