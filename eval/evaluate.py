"""Task-success evaluation: run the agent on the bundled task set and
report the real success rate.

Usage:
    python -m eval.evaluate [--tasks eval/tasks.json] [--verbose]

A task passes when the expected answer string appears in the agent's
final answer (case-insensitive).  The script exits 0 only if every
task passes, so CI fails on any regression.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.agent import make_agent  # noqa: E402


def load_tasks(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(tasks_path: Path, verbose: bool = False) -> dict:
    tasks = load_tasks(tasks_path)
    agent = make_agent()
    results = []
    for task in tasks:
        result = agent.run(task["task"])
        passed = task["expected"].lower() in result.answer.lower()
        results.append({**task, "answer": result.answer, "passed": passed, "steps": len(result.steps)})
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {task['id']} ({task['category']}): {task['task']}")
        print(f"       expected '{task['expected']}' | got: {result.answer[:200]}")
        if verbose:
            print(result.transcript())
    passed = sum(r["passed"] for r in results)
    summary = {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "success_rate": passed / len(results) if results else 0.0,
        "by_category": {},
    }
    for r in results:
        cat = summary["by_category"].setdefault(r["category"], {"total": 0, "passed": 0})
        cat["total"] += 1
        cat["passed"] += int(r["passed"])
    print(f"\nSuccess rate: {passed}/{len(results)} = {summary['success_rate']:.1%}")
    for cat, counts in summary["by_category"].items():
        print(f"  {cat}: {counts['passed']}/{counts['total']}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the ReAct agent")
    parser.add_argument("--tasks", type=Path, default=Path(__file__).parent / "tasks.json")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)
    summary = evaluate(args.tasks, verbose=args.verbose)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
