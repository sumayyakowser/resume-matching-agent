"""
Interactive CLI for the Resume Matching Agent.

Run with:   python chat_cli.py
            python chat_cli.py --jd sample_jds/python_developer.txt
            python chat_cli.py --model gpt-4o
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.columns import Columns
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich import box

from matching_agent import ResumeMatcher
from utils import RESUMES_DIR, JDS_DIR, score_bar

logging.basicConfig(level=logging.WARNING)
console = Console()

BANNER = r"""
 ____  ____  ____  _  _  __  __ ____     __  __    __  ____  ____  _  _
(  _ \( ___)/ ___)/ )( \(  \/  )( ___)   (  \/  )  /__\(_  _)/ ___)/ )( \
 )   / )__)  \___  ) __ ( )    (  )__)    )    (  /(__)\ )(  ( (__ ( )__(
(_)\_)(____)\____/(_)(_)(\_/\_/(____)    (_/\/\_)(__)(__)(__)  \___)\____/
                     Agent  -  LangGraph + OpenAI
"""

HELP_TEXT = """
[bold cyan]Available commands:[/bold cyan]

  [green]analyze <jd_file>[/green]          – Full pipeline: match JD against all resumes
  [green]analyze[/green]                     – Analyze with auto-detected or pre-loaded JD
  [green]compare <name1> <name2>[/green]     – Side-by-side candidate comparison
  [green]questions <candidate_name>[/green]  – Generate interview questions
  [green]report[/green]                      – Display the current match report
  [green]list resumes[/green]               – Show available resumes
  [green]list jds[/green]                   – Show available job descriptions
  [green]reset[/green]                      – Start a new session
  [green]help[/green]                       – Show this help
  [green]exit[/green] / [green]quit[/green]               – Exit

[bold cyan]During feedback prompts:[/bold cyan]
  • [yellow]done[/yellow]                              – Accept results and exit
  • [yellow]give more weight to AWS[/yellow]           – Adjust ranking criteria
  • [yellow]compare John Doe and Jane Smith[/yellow]   – Trigger comparison
  • [yellow]questions for John[/yellow]                – Get interview questions
"""


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_scores_table(scores: List[Dict[str, Any]]) -> None:
    if not scores:
        console.print("[dim]No candidates scored yet.[/dim]")
        return

    tbl = Table(
        title="Candidate Rankings",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    tbl.add_column("Rank", style="dim", width=5)
    tbl.add_column("Name", style="bold")
    tbl.add_column("Score", justify="center")
    tbl.add_column("Must-Have %", justify="center")
    tbl.add_column("Nice-to-Have %", justify="center")
    tbl.add_column("Recommendation", justify="center")

    rec_styles = {
        "Strong Hire": "bold green",
        "Hire": "green",
        "Maybe": "yellow",
        "No Hire": "red",
    }

    for i, s in enumerate(scores, 1):
        rec = s.get("recommendation", "N/A")
        tbl.add_row(
            str(i),
            s.get("name", "Unknown"),
            f"{s.get('overall_score', 0):.1f}/100",
            f"{s.get('must_have_score', 0):.0f}%",
            f"{s.get('nice_to_have_score', 0):.0f}%",
            f"[{rec_styles.get(rec, '')}]{rec}[/]",
        )
    console.print(tbl)


def render_candidate_detail(score: Dict[str, Any]) -> None:
    name = score.get("name", "Unknown")
    overall = score.get("overall_score", 0)
    rec = score.get("recommendation", "N/A")

    bar = score_bar(overall)
    strengths = "\n".join(f"  ✓ {s}" for s in score.get("strengths", []))
    gaps = "\n".join(f"  ✗ {g}" for g in score.get("gaps", []))
    tips = "\n".join(f"  → {t}" for t in score.get("improvement_tips", []))

    content = (
        f"[bold]{name}[/bold]  [{overall:.1f}/100]\n"
        f"{bar}\n\n"
        f"[green]Strengths:[/green]\n{strengths or '  (none listed)'}\n\n"
        f"[red]Gaps:[/red]\n{gaps or '  (none listed)'}\n\n"
        f"[dim]Reasoning:[/dim] {score.get('reasoning', '')}\n"
    )
    if tips:
        content += f"\n[yellow]Improvement Tips:[/yellow]\n{tips}"

    console.print(Panel(content, title=f"[bold cyan]{rec}[/bold cyan]", border_style="blue"))


def render_node_update(node_name: str, update: Dict[str, Any]) -> None:
    """Print a brief status line when a graph node completes."""
    stage_labels = {
        "intent_router": "🔍 Classifying intent",
        "parse_jd": "📄 Parsing job description",
        "extract_requirements": "📋 Extracting requirements",
        "index_resumes": "🗄️  Indexing resumes (RAG)",
        "screen_round1": "1️⃣  Round 1: RAG screening",
        "screen_round2": "2️⃣  Round 2: Deep LLM scoring",
        "screen_round3": "3️⃣  Round 3: Final recommendations",
        "generate_report": "📊 Generating match report",
        "human_feedback": "⏸️  Awaiting your feedback",
        "refine_results": "🔄 Refining rankings",
        "compare_candidates": "⚖️  Comparing candidates",
        "generate_questions": "❓ Generating interview questions",
        "chat_response": "💬 Answering query",
    }
    label = stage_labels.get(node_name, f"⚙️  {node_name}")
    console.print(f"  [dim]{label}[/dim]")

    # Show AI messages if any
    messages = update.get("messages", [])
    for msg in messages:
        if hasattr(msg, "content") and msg.__class__.__name__ == "AIMessage":
            console.print(f"    [cyan]↳ {msg.content}[/cyan]")


# ---------------------------------------------------------------------------
# Main session loop
# ---------------------------------------------------------------------------

def run_session(
    agent: ResumeMatcher, initial_jd: Optional[str] = None
) -> None:
    """Interactive session loop."""
    console.print(Panel(BANNER, border_style="cyan", expand=False))
    console.print("[bold]Type [green]help[/green] for commands. Type [red]exit[/red] to quit.[/bold]\n")

    current_jd: Optional[str] = initial_jd

    while True:
        try:
            raw = Prompt.ask("[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Exiting…[/dim]")
            break

        if not raw:
            continue

        cmd = raw.lower()

        # ── Exit ──────────────────────────────────────────────────────
        if cmd in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break

        # ── Help ──────────────────────────────────────────────────────
        if cmd == "help":
            console.print(HELP_TEXT)
            continue

        # ── Reset session ─────────────────────────────────────────────
        if cmd == "reset":
            agent.reset_session()
            console.print("[yellow]Session reset.[/yellow]")
            continue

        # ── List resumes ──────────────────────────────────────────────
        if cmd in {"list resumes", "resumes"}:
            paths = agent.list_available_resumes()
            console.print("[bold]Available resumes:[/bold]")
            for p in paths:
                console.print(f"  • {Path(p).name}")
            continue

        # ── List JDs ──────────────────────────────────────────────────
        if cmd in {"list jds", "jds", "list job descriptions"}:
            paths = agent.list_available_jds()
            console.print("[bold]Available job descriptions:[/bold]")
            for p in paths:
                console.print(f"  • {Path(p).name}")
            continue

        # ── Show report ───────────────────────────────────────────────
        if cmd == "report":
            report = agent.get_final_report()
            console.print(Markdown(report))
            continue

        # ── Analyze command ───────────────────────────────────────────
        if cmd.startswith("analyze"):
            parts = raw.split(maxsplit=1)
            jd_arg = parts[1] if len(parts) > 1 else None

            # Resolve JD path
            if jd_arg:
                jd_path = Path(jd_arg)
                if not jd_path.exists():
                    # Try relative to jds dir
                    jd_path = agent.jd_dir / jd_arg
                if not jd_path.exists():
                    console.print(f"[red]JD file not found: {jd_arg}[/red]")
                    continue
                current_jd = str(jd_path)
            elif not current_jd:
                console.print("[yellow]Provide a JD file: [green]analyze sample_jds/python_developer.txt[/yellow]")
                continue

            raw = f"Analyze the job description and rank all candidates."

        # ── Stream the graph ──────────────────────────────────────────
        console.print(Rule("[dim]Processing…[/dim]"))
        interrupted = False
        interrupt_value: Any = None

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            transient=True,
            console=console,
        ) as progress:
            task = progress.add_task("Running agent…", total=None)
            for event in agent.stream(raw, jd_file=current_jd):
                if "__interrupt__" in event:
                    interrupted = True
                    interrupt_value = event["__interrupt__"]
                    break
                for node_name, node_update in event.items():
                    if isinstance(node_update, dict):
                        render_node_update(node_name, node_update)

        # Show results summary
        scores = agent.get_top_candidates()
        if scores:
            console.print()
            render_scores_table(scores)

        # Human feedback loop
        while interrupted:
            console.print()
            if isinstance(interrupt_value, dict):
                console.print(Panel(
                    interrupt_value.get("prompt", "Provide feedback:"),
                    title="[bold yellow]Agent Feedback Request[/bold yellow]",
                    border_style="yellow",
                ))
            else:
                console.print(f"[yellow]{interrupt_value}[/yellow]")

            try:
                feedback = Prompt.ask("[bold yellow]Feedback[/bold yellow]").strip()
            except (KeyboardInterrupt, EOFError):
                feedback = "done"

            if feedback.lower() in {"done", "exit", "quit", ""}:
                # Accept results
                report = agent.get_final_report()
                if report:
                    console.print(Rule("[dim]Final Report[/dim]"))
                    console.print(Markdown(report))
                console.print("[green]Analysis complete![/green]")
                interrupted = False
                break

            # Stream resume with feedback
            console.print(Rule("[dim]Processing feedback…[/dim]"))
            interrupted = False
            interrupt_value = None

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                transient=True,
                console=console,
            ) as progress:
                progress.add_task("Applying feedback…", total=None)
                for event in agent.resume(feedback):
                    if "__interrupt__" in event:
                        interrupted = True
                        interrupt_value = event["__interrupt__"]
                        break
                    for node_name, node_update in event.items():
                        if isinstance(node_update, dict):
                            render_node_update(node_name, node_update)

            scores = agent.get_top_candidates()
            if scores:
                console.print()
                render_scores_table(scores)

        console.print(Rule())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Resume Matching Agent – Interactive CLI")
    parser.add_argument(
        "--jd",
        type=str,
        default=None,
        help="Path to a job description file (optional; can also be provided interactively)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model name (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--resume-dir",
        type=str,
        default=None,
        help="Directory containing resume .txt files",
    )
    args = parser.parse_args()

    agent = ResumeMatcher(model=args.model, resume_dir=args.resume_dir)
    run_session(agent, initial_jd=args.jd)


if __name__ == "__main__":
    main()
