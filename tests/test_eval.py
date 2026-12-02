"""Tests for the evaluation script itself (on the real bundled tasks)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_eval_tasks_are_well_formed():
    tasks = json.loads((ROOT / "eval" / "tasks.json").read_text())
    assert len(tasks) >= 8
    for task in tasks:
        assert task["id"] and task["task"] and task["expected"] and task["category"]


def test_evaluate_reports_full_success():
    proc = subprocess.run(
        [sys.executable, "-m", "eval.evaluate"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "10/10" in proc.stdout
