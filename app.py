"""
Entry point for the Resume Matching Agent.

Usage examples:
  python app.py                                         # Interactive CLI
  python app.py --jd sample_jds/python_developer.txt   # Pre-load a JD
  python app.py --model gpt-4o                          # Use GPT-4o
  python app.py --demo                                  # Run a scripted demo
"""
from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(name)s | %(message)s",
)


def _run_demo(agent_model: str = "gpt-4o-mini") -> None:
    """
    Non-interactive demo that runs the Python Developer JD analysis
    end-to-end and prints the report.
    """
    from pathlib import Path
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.rule import Rule

    from matching_agent import ResumeMatcher

    console = Console()
    console.print("[bold cyan]Resume Matching Agent – Demo Run[/bold cyan]")
    console.print(Rule())

    agent = ResumeMatcher(model=agent_model)
    jd_file = str(Path("sample_jds") / "python_developer.txt")

    console.print(f"[dim]Analysing:[/dim] {jd_file}")
    console.print(Rule("[dim]Pipeline running…[/dim]"))

    # Stream until first interrupt (report ready)
    for event in agent.stream("Analyze the python developer job description and rank all candidates.", jd_file=jd_file):
        if "__interrupt__" in event:
            break
        for node_name, update in event.items():
            if isinstance(update, dict):
                for msg in update.get("messages", []):
                    if hasattr(msg, "content") and "AIMessage" in type(msg).__name__:
                        console.print(f"  [cyan]{node_name}:[/cyan] {msg.content}")

    # Print final report
    report = agent.get_final_report()
    console.print(Rule("[dim]Match Report[/dim]"))
    console.print(Markdown(report))
    console.print(Rule())
    console.print("[green]Demo complete![/green]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume Matching Agent powered by LangGraph + OpenAI"
    )
    parser.add_argument("--jd", type=str, default=None, help="Path to a job description .txt file")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model to use")
    parser.add_argument(
        "--resume-dir", type=str, default=None, help="Directory with resume .txt files"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a non-interactive demo analysis and exit",
    )
    args = parser.parse_args()

    if args.demo:
        _run_demo(agent_model=args.model)
        sys.exit(0)

    # Normal interactive CLI
    from chat_cli import run_session
    from matching_agent import ResumeMatcher

    agent = ResumeMatcher(model=args.model, resume_dir=args.resume_dir)
    run_session(agent, initial_jd=args.jd)


if __name__ == "__main__":
    main()
