"""
Utility helpers – file I/O, text processing, formatting.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Directory constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
RESUMES_DIR = BASE_DIR / "sample_resumes"
JDS_DIR = BASE_DIR / "sample_jds"
REPORTS_DIR = BASE_DIR / "reports"
VECTOR_DB_DIR = BASE_DIR / "vector_db"


def ensure_dirs() -> None:
    """Create required project directories if they do not exist."""
    for d in [RESUMES_DIR, JDS_DIR, REPORTS_DIR, VECTOR_DB_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def load_text_file(file_path: str) -> str:
    """Read and return a text file's contents (UTF-8)."""
    with open(file_path, "r", encoding="utf-8") as fh:
        return fh.read().strip()


def save_text_file(file_path: str, content: str) -> None:
    """Write *content* to *file_path*, creating parent directories as needed."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(content)


def list_resumes(directory: Optional[str] = None) -> List[str]:
    """Return sorted list of .txt resume file paths."""
    dir_path = Path(directory) if directory else RESUMES_DIR
    if not dir_path.exists():
        return []
    return sorted(str(f) for f in dir_path.glob("*.txt"))


def list_job_descriptions(directory: Optional[str] = None) -> List[str]:
    """Return sorted list of .txt JD file paths."""
    dir_path = Path(directory) if directory else JDS_DIR
    if not dir_path.exists():
        return []
    return sorted(str(f) for f in dir_path.glob("*.txt"))


def get_candidate_id(file_path: str) -> str:
    """Return the filename stem as a candidate ID (e.g. 'john_doe')."""
    return Path(file_path).stem


def get_candidate_name(file_path: str) -> str:
    """Return a title-cased human name derived from the filename stem."""
    return Path(file_path).stem.replace("_", " ").title()


# ---------------------------------------------------------------------------
# JSON / LLM output parsing
# ---------------------------------------------------------------------------

def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to parse a JSON object from *text*.
    Tries direct parse, then markdown code-fenced JSON, then bare ``{…}`` block.
    Returns ``None`` if no valid JSON is found.
    """
    # 1. Direct parse
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Markdown code block
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except (json.JSONDecodeError, ValueError):
            pass

    # 3. First bare JSON object
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except (json.JSONDecodeError, ValueError):
            pass

    return None


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

RECOMMENDATION_COLOUR = {
    "Strong Hire": "[bold green]",
    "Hire": "[green]",
    "Maybe": "[yellow]",
    "No Hire": "[red]",
}


def recommendation_tag(rec: str) -> str:
    """Return a Rich-coloured recommendation label."""
    colour = RECOMMENDATION_COLOUR.get(rec, "")
    reset = "[/]" if colour else ""
    return f"{colour}{rec}{reset}"


def score_bar(score: float, width: int = 20) -> str:
    """Return a visual ASCII progress bar for *score* (0–100)."""
    filled = max(0, min(width, round(score / 100 * width)))
    return "█" * filled + "░" * (width - filled)


def truncate_text(text: str, max_chars: int = 300) -> str:
    """Return *text* truncated to *max_chars* characters with an ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


def find_jd_file(query: str, jd_dir: Optional[str] = None) -> Optional[str]:
    """
    Heuristic: scan available JD files and return the first whose stem appears
    (case-insensitively) inside *query*.  Returns ``None`` if nothing matches.
    """
    for jd_path in list_job_descriptions(jd_dir):
        stem = Path(jd_path).stem.replace("_", " ").lower()
        if stem in query.lower():
            return jd_path
    return None
