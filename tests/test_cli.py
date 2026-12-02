"""Tests for the CLI entry point."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "agent", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_run_arithmetic():
    proc = _run_cli("run", "What is 124 * 37?")
    assert proc.returncode == 0
    assert "4588" in proc.stdout


def test_cli_run_verbose_shows_trace():
    proc = _run_cli("run", "What is 124 * 37?", "--verbose")
    assert proc.returncode == 0
    assert "Thought:" in proc.stdout
    assert "Action:" in proc.stdout
    assert "Observation:" in proc.stdout


def test_cli_tools_lists_all_tools():
    proc = _run_cli("tools")
    assert proc.returncode == 0
    for name in ("calculator", "file_search", "web_search"):
        assert name in proc.stdout
