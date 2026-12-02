"""Tools the agent can call.

Every tool is a small, single-purpose class with a ``name``,
a ``description`` (shown to the LLM) and a ``run(input)`` method that
returns a plain-text observation.  Keeping tools behind this interface
means a new tool is one class + one line in :func:`default_tools`.

The web-search tool is deliberately an *offline stub*: it searches a
bundled local index (``data/web_index.json``) instead of the live web,
so the demo, tests and evaluation run with no network and no API key.
It is labelled as such everywhere it appears — never presented as a
live web search.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path

# Words too common to count as a keyword match ("the" would match
# almost every line and swamp the real keywords).
STOPWORDS = {
    "the", "what", "when", "where", "which", "that", "this", "with",
    "from", "does", "did", "how", "many", "much", "your", "our",
    "for", "and", "are", "was", "were", "into", "about", "per",
    "according", "search", "tell",
}


def _keywords(text: str) -> list[str]:
    return [w for w in re.split(r"\W+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


@dataclass
class Tool:
    """A callable tool. Subclasses implement :meth:`run`."""

    name: str
    description: str

    def run(self, tool_input: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Calculator — safe arithmetic, no eval() of arbitrary code
# ---------------------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate an arithmetic AST; only numbers and +-*/%** are allowed."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


@dataclass
class CalculatorTool(Tool):
    name: str = "calculator"
    description: str = (
        "Evaluate an arithmetic expression, e.g. '124 * 37' or '(15 + 27) * 3'. "
        "Input must be a single arithmetic expression using numbers and "
        "+ - * / % ** and parentheses."
    )

    def run(self, tool_input: str) -> str:
        expr = tool_input.strip().replace("×", "*").replace("x", "*")
        expr = expr.replace(",", "").replace("$", "")
        # Reject anything that is not arithmetic characters.
        if not re.fullmatch(r"[0-9\s\.\+\-\*/%\(\)]+", expr):
            return f"Error: '{tool_input}' is not a valid arithmetic expression."
        try:
            result = _safe_eval(ast.parse(expr, mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError) as exc:
            return f"Error: could not evaluate '{tool_input}': {exc}"
        # Print integers without a trailing ".0" for clean answers.
        return f"{result:g}" if result == int(result) else f"{result}"


# ---------------------------------------------------------------------------
# File search / read — over the bundled data/ folder only
# ---------------------------------------------------------------------------


@dataclass
class FileSearchTool(Tool):
    """Keyword search + read over the bundled ``data/`` folder."""

    name: str = "file_search"
    description: str = (
        "Search the bundled local documents in data/ (handbook, report, "
        "products) for a keyword or phrase, e.g. 'refund policy' or "
        "'Widget Pro price'. Returns the matching lines with their file. "
        "Use this for facts about the company, products and policies."
    )
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")

    def run(self, tool_input: str) -> str:
        query = tool_input.strip().lower()
        if not query:
            return "Error: file_search needs a search phrase."
        keywords = _keywords(query)
        scored: list[tuple[int, str]] = []
        for path in sorted(self.data_dir.glob("*.md")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("#"):
                    continue  # headings carry no facts; they only add noise
                lowered = line.lower()
                if query in lowered:
                    score = 99  # exact-phrase match wins
                else:
                    score = sum(k in lowered for k in keywords)
                if score >= 1:
                    scored.append((score, f"{path.name}: {line.strip()}"))
        # Best matches first so the answer (and any number in it) comes
        # from the most relevant line, not just the first file alphabetically.
        scored.sort(key=lambda item: -item[0])
        return "\n".join(line for _, line in scored[:8]) if scored else (
            f"No matches for '{tool_input}' in the bundled documents."
        )

    def read(self, filename: str) -> str:
        """Read one bundled file in full (used by tests / debugging)."""
        path = (self.data_dir / filename).resolve()
        if not str(path).startswith(str(self.data_dir.resolve())):
            return "Error: file must be inside data/."
        if not path.exists():
            return f"Error: no such file: {filename}"
        return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Web search — OFFLINE STUB over a bundled local index
# ---------------------------------------------------------------------------


@dataclass
class WebSearchTool(Tool):
    """Offline stub: searches ``data/web_index.json``, not the live web.

    This is intentional: the repo must run and be testable with no
    network access and no API key.  The stub's results are labelled
    "bundled web index" in every observation so nobody mistakes them
    for live results.  Swap this class for a real search-API client
    (same ``name``/``run`` interface) to go live.
    """

    name: str = "web_search"
    description: str = (
        "Search the web (OFFLINE STUB: searches a bundled local index in "
        "data/web_index.json, not the live internet). Input a query, e.g. "
        "'Python 3.13 release date'. Returns matching indexed snippets."
    )
    index_path: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "web_index.json"
    )

    def run(self, tool_input: str) -> str:
        try:
            entries = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"Error: could not load bundled web index: {exc}"
        query = tool_input.strip().lower()
        keywords = _keywords(query)
        scored: list[tuple[int, str]] = []
        for entry in entries:
            haystack = f"{entry.get('title', '')} {entry.get('snippet', '')}".lower()
            if query in haystack:
                score = 99  # exact-phrase match wins
            else:
                score = sum(k in haystack for k in keywords)
            if score >= 1:
                scored.append((score, f"[bundled web index] {entry['title']}: {entry['snippet']}"))
        if not scored:
            return f"No results for '{tool_input}' in the bundled web index (offline stub)."
        scored.sort(key=lambda item: -item[0])
        return "\n".join(line for _, line in scored[:5])


def default_tools(data_dir: Path | None = None) -> list[Tool]:
    """The standard tool set, in the order shown to the LLM."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    return [
        CalculatorTool(),
        FileSearchTool(data_dir=data_dir),
        WebSearchTool(index_path=data_dir / "web_index.json"),
    ]


def tool_by_name(tools: list[Tool], name: str) -> Tool | None:
    return next((t for t in tools if t.name == name), None)
