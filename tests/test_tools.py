"""Tests for the tools: calculator, file search, web-search stub."""

from pathlib import Path

import pytest

from agent.tools import CalculatorTool, FileSearchTool, WebSearchTool, default_tools

DATA = Path(__file__).resolve().parent.parent / "data"


def test_calculator_basic():
    calc = CalculatorTool()
    assert calc.run("124 * 37") == "4588"
    assert calc.run("(15 + 27) * 3") == "126"
    assert calc.run("10 / 4") == "2.5"


def test_calculator_rejects_non_arithmetic():
    assert "Error" in CalculatorTool().run("import os; os.system('ls')")
    assert "Error" in CalculatorTool().run("1 / 0")


def test_file_search_finds_refund_policy():
    tool = FileSearchTool(data_dir=DATA)
    result = tool.run("refund policy")
    assert "30 days" in result
    assert "handbook.md" in result


def test_file_search_no_match():
    assert "No matches" in FileSearchTool(data_dir=DATA).run("zxqvkj")


def test_web_search_stub_is_labelled_offline():
    tool = WebSearchTool(index_path=DATA / "web_index.json")
    result = tool.run("Python 3.13 release date")
    assert "October 2024" in result
    assert "bundled web index" in result
    assert "No results" in tool.run("zxqvkj")


def test_default_tools_cover_all_three():
    assert [t.name for t in default_tools()] == ["calculator", "file_search", "web_search"]
