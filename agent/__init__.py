"""Tool-using ReAct agent package.

Public entry points:
- :class:`agent.agent.ReActAgent` — the reasoning loop.
- :class:`agent.llm.MockLLM` — deterministic, no-API-key backend (default).
- :class:`agent.llm.OpenAICompatibleLLM` — optional external provider.
- ``python -m agent run "task"`` — the CLI.
"""

from agent.agent import ReActAgent
from agent.llm import LLMBackend, MockLLM
from agent.tools import CalculatorTool, FileSearchTool, Tool, WebSearchTool

__all__ = [
    "CalculatorTool",
    "FileSearchTool",
    "LLMBackend",
    "MockLLM",
    "ReActAgent",
    "Tool",
    "WebSearchTool",
]
__version__ = "0.1.0"
