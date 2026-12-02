"""Tests for the ReAct loop and the MockLLM backend."""

from agent.agent import make_agent
from agent.llm import MockLLM


def test_agent_solves_pure_arithmetic():
    result = make_agent().run("What is 124 * 37?")
    assert "4588" in result.answer
    assert len(result.steps) == 1
    assert result.steps[0].tool_name == "calculator"


def test_agent_solves_file_fact():
    result = make_agent().run("According to the handbook, what is the refund policy window?")
    assert "30 days" in result.answer


def test_agent_solves_web_stub_fact():
    result = make_agent().run("Search the web for the Python 3.13 release date.")
    assert "October 2024" in result.answer


def test_agent_solves_multi_step_percent_of_found_number():
    result = make_agent().run(
        "According to the handbook, the annual budget is listed there. "
        "What is 10% of the annual budget?"
    )
    assert "12000" in result.answer
    assert [s.tool_name for s in result.steps] == ["file_search", "calculator"]


def test_agent_solves_multi_step_double():
    result = make_agent().run(
        "According to the report, how many employees does Northwind Labs have? "
        "Double that number."
    )
    assert "170" in result.answer


def test_agent_reports_unanswerable_task():
    result = make_agent().run("What is the meaning of life?")
    assert "cannot answer" in result.answer
    assert result.success


def test_agent_respects_step_limit():
    agent = make_agent(max_steps=1)
    # A multi-step task cannot finish in one step; it must report that.
    result = agent.run(
        "According to the handbook, the annual budget is listed there. "
        "What is 10% of the annual budget?"
    )
    assert result.success is False
    assert "ran out of steps" in result.answer


def test_mock_llm_is_deterministic():
    agent = make_agent()
    task = "What is (15 + 27) * 3?"
    assert agent.run(task).answer == agent.run(task).answer == "126"
