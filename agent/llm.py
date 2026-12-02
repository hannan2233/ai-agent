"""Pluggable LLM backends.

The agent only ever talks to the :class:`LLMBackend` protocol:
``next_step(task, history) -> Step``.  Any backend that can produce a
``Step`` (thought + optional tool call, or a final answer) works.

* :class:`MockLLM` — the default.  Deterministic and rule-based: it
  classifies the task, picks the right tool, and — crucially — reads
  numbers back out of tool observations to build follow-up calculator
  calls (e.g. "10% of the budget found in the handbook").  No API key,
  no network, no randomness, so demos, tests and the evaluation are
  fully reproducible.
* :class:`OpenAICompatibleLLM` — optional.  Enabled only when
  ``LLM_PROVIDER=openai-compatible`` and ``LLM_API_KEY`` are set; it
  talks to any OpenAI-compatible chat-completions endpoint using only
  the standard library (``urllib``), so it adds no dependency.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from agent.tools import Tool

# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------


@dataclass
class Step:
    """One LLM decision: a thought, and either a tool call or a final answer."""

    thought: str
    tool_name: str | None = None
    tool_input: str = ""
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


@dataclass
class HistoryEntry:
    thought: str
    tool_name: str
    tool_input: str
    observation: str


class LLMBackend(Protocol):
    def next_step(self, task: str, history: list[HistoryEntry]) -> Step: ...


# ---------------------------------------------------------------------------
# Mock LLM — deterministic, rule-based reasoning over the tools
# ---------------------------------------------------------------------------

_ARITH_RE = re.compile(
    r"\(?\s*\d[\d,]*\.?\d*\s*(?:\s*[+\-*/×x%]\s*\(?\s*\d[\d,]*\.?\d*\s*\)?)+\)?"
)
_NUMBER_RE = re.compile(r"\$?(\d[\d,]*(?:\.\d+)?)")


def _find_arithmetic(text: str) -> str | None:
    """Return the first arithmetic expression found in *text*, if any."""
    match = _ARITH_RE.search(text.replace("×", "*"))
    if not match:
        return None
    expr = match.group(0)
    # Require an operator — a lone number is not a calculation.
    if not re.search(r"[+\-*/%]", expr):
        return None
    return expr.strip()


def _percent_of(task: str, observation: str) -> str | None:
    """Build e.g. '120000 * 0.10' when the task asks for X% of a found number."""
    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", task)
    if not pct:
        return None
    numbers = _NUMBER_RE.findall(observation)
    if not numbers:
        return None
    amount = float(numbers[0].replace(",", ""))
    return f"{amount:g} * {float(pct.group(1)) / 100:g}"


@dataclass
class MockLLM:
    """Rule-based backend: classify the task, use tools, combine results.

    Decision order (applied on every step, given the history so far):
    1. If a tool observation is already in hand and the task asks for a
       calculation on it (a %, "double", "triple", "total of" two found
       numbers, or an arithmetic expression), call the calculator.
    2. If the task is pure arithmetic, call the calculator.
    3. If the task asks about the web / latest news / a release, call
       the (offline stub) web search.
    4. If the task asks about company/product/policy facts, call file search.
    5. Otherwise finish with the best observation seen so far, or say
       the task cannot be answered with the available tools.
    """

    tools: list[Tool] = field(default_factory=list)

    def next_step(self, task: str, history: list[HistoryEntry]) -> Step:
        lowered = task.lower()
        last_obs = history[-1].observation if history else ""

        # A calculator result is itself the answer — never re-calculate it.
        if history and history[-1].tool_name == "calculator":
            return Step(
                thought="The calculator gave the result; I will answer with it.",
                final_answer=last_obs,
            )

        # -- 1. Follow-up calculation on an observation already obtained --
        if history:
            calc = self._follow_up_calculation(task, last_obs)
            if calc:
                return Step(
                    thought=f"The observation gives me the number I need; I will calculate {calc}.",
                    tool_name="calculator",
                    tool_input=calc,
                )
            # A fact question whose observation already answers it: finish.
            if history[-1].tool_name in {"file_search", "web_search"} and not self._needs_calculation(task):
                return Step(
                    thought="The tool observation answers the question; no further tool call is needed.",
                    final_answer=self._answer_from_observation(task, last_obs),
                )

        # -- 2. Pure arithmetic in the task itself --
        pct_of = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d[\d,]*(?:\.\d+)?)", task)
        if pct_of and not history:
            pct, base = float(pct_of.group(1)), float(pct_of.group(2).replace(",", ""))
            expr = f"{base:g} * {pct / 100:g}"
            return Step(
                thought=f"This asks for {pct:g}% of {base:g}; I will evaluate {expr}.",
                tool_name="calculator",
                tool_input=expr,
            )
        expr = _find_arithmetic(task)
        if expr and not history:
            return Step(
                thought=f"This is an arithmetic question; I will evaluate {expr}.",
                tool_name="calculator",
                tool_input=expr,
            )

        # -- 3. Web (stub) questions --
        if any(k in lowered for k in ("web", "online", "latest", "news", "release date", "release")):
            query = self._search_query(task)
            return Step(
                thought="This asks about external/latest information; I will search the bundled web index.",
                tool_name="web_search",
                tool_input=query,
            )

        # -- 4. Local-document fact questions --
        if any(k in lowered for k in (
            "according to", "handbook", "report", "policy", "price", "headquarters",
            "employees", "revenue", "budget", "company", "product", "document", "file",
        )):
            return Step(
                thought="This asks for a fact from the bundled documents; I will search them.",
                tool_name="file_search",
                tool_input=self._search_query(task),
            )

        # -- 5. Nothing applicable --
        if history and last_obs:
            return Step(
                thought="I have an observation; I will answer from it.",
                final_answer=self._answer_from_observation(task, last_obs),
            )
        return Step(
            thought="No available tool matches this task.",
            final_answer=(
                "I cannot answer that with the available tools "
                "(calculator, file_search, web_search over the bundled index)."
            ),
        )

    # -- helpers -----------------------------------------------------------

    def _needs_calculation(self, task: str) -> bool:
        lowered = task.lower()
        return bool(
            "%" in task
            or "double" in lowered
            or "triple" in lowered
            or "total" in lowered
            or "sum" in lowered
            or _find_arithmetic(task)
        )

    def _follow_up_calculation(self, task: str, observation: str) -> str | None:
        if not self._needs_calculation(task):
            return None
        lowered = task.lower()
        numbers = [float(n.replace(",", "")) for n in _NUMBER_RE.findall(observation)]
        if not numbers:
            return None
        if "%" in task:
            return _percent_of(task, observation)
        if "double" in lowered:
            return f"{numbers[0]:g} * 2"
        if "triple" in lowered:
            return f"{numbers[0]:g} * 3"
        if ("total" in lowered or "sum" in lowered) and len(numbers) >= 2:
            return " + ".join(f"{n:g}" for n in numbers[:2])
        expr = _find_arithmetic(task)
        return expr

    @staticmethod
    def _search_query(task: str) -> str:
        """Strip question scaffolding so the tool gets a keyword query."""
        text = re.sub(
            r"^(what is|what are|what was|according to (the )?|how many|tell me|find|search for)\b",
            "",
            task.strip(),
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\?.*$", "", text)  # drop trailing question / clause
        text = re.sub(r"\b(double|triple|total|sum|calculate|compute)\b.*$", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip(" .")
        return text or task

    @staticmethod
    def _answer_from_observation(task: str, observation: str) -> str:
        if observation.startswith("No matches") or observation.startswith("No results"):
            return f"I could not find that in the bundled documents or web index. {observation}"
        if observation.startswith("Error"):
            return observation
        # Observations are ranked best-first, so the first line is the answer.
        return observation.splitlines()[0] if observation.strip() else observation


# ---------------------------------------------------------------------------
# Optional external provider (OpenAI-compatible chat completions)
# ---------------------------------------------------------------------------


@dataclass
class OpenAICompatibleLLM:
    """LLM via any OpenAI-compatible ``/chat/completions`` endpoint.

    Enabled only when the caller sets it up explicitly (see
    :func:`llm_from_env`); never used by default and never required.
    Uses only the standard library.
    """

    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    tools: list[Tool] = field(default_factory=list)

    def next_step(self, task: str, history: list[HistoryEntry]) -> Step:
        tool_list = "\n".join(f"- {t.name}: {t.description}" for t in self.tools)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a ReAct agent. Reply with exactly one JSON object: "
                    '{"thought": "...", "tool_name": "<name>", "tool_input": "..."} '
                    'to call a tool, or {"thought": "...", "final_answer": "..."} '
                    "to finish. Available tools:\n" + tool_list
                ),
            },
            {"role": "user", "content": f"Task: {task}"},
        ]
        for entry in history:
            messages.append({"role": "assistant", "content": f"Thought: {entry.thought}\nAction: {entry.tool_name}({entry.tool_input})"})
            messages.append({"role": "user", "content": f"Observation: {entry.observation}"})
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode()
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read())
        content = payload["choices"][0]["message"]["content"]
        data = json.loads(content)
        return Step(
            thought=data.get("thought", ""),
            tool_name=data.get("tool_name"),
            tool_input=data.get("tool_input", ""),
            final_answer=data.get("final_answer"),
        )


def llm_from_env(tools: list[Tool]) -> LLMBackend:
    """Return the configured backend: external provider if env asks for it,
    otherwise the deterministic :class:`MockLLM` (the default)."""
    if os.environ.get("LLM_PROVIDER", "").lower() in {"openai", "openai-compatible"}:
        api_key = os.environ.get("LLM_API_KEY", "")
        if not api_key:
            raise ValueError("LLM_PROVIDER is set but LLM_API_KEY is missing.")
        return OpenAICompatibleLLM(
            api_key=api_key,
            base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            tools=tools,
        )
    return MockLLM(tools=tools)
