"""The ReAct loop: Thought -> Action -> Observation, repeated.

The loop itself is backend-agnostic: it asks the LLM backend for the
next step, executes the requested tool, feeds the observation back,
and stops when the backend returns a final answer or when
``max_steps`` is reached.  Every step is recorded in the returned
:class:`AgentResult` so runs are inspectable and evaluable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent.llm import HistoryEntry, LLMBackend, MockLLM
from agent.tools import Tool, default_tools, tool_by_name


@dataclass
class AgentResult:
    """The outcome of one :meth:`ReActAgent.run` call."""

    task: str
    answer: str
    steps: list[HistoryEntry] = field(default_factory=list)
    success: bool = True  # False only when the run hit the step limit

    def transcript(self) -> str:
        """Human-readable Thought/Action/Observation trace."""
        lines = [f"Task: {self.task}"]
        for i, step in enumerate(self.steps, 1):
            lines.append(f"\nStep {i}")
            lines.append(f"  Thought: {step.thought}")
            lines.append(f"  Action: {step.tool_name}({step.tool_input})")
            lines.append(f"  Observation: {step.observation}")
        lines.append(f"\nFinal answer: {self.answer}")
        return "\n".join(lines)


@dataclass
class ReActAgent:
    """Reason + Act loop over a tool set, driven by an LLM backend."""

    llm: LLMBackend
    tools: list[Tool] = field(default_factory=default_tools)
    max_steps: int = 6

    def run(self, task: str, verbose: bool = False) -> AgentResult:
        history: list[HistoryEntry] = []
        for _ in range(self.max_steps):
            step = self.llm.next_step(task, history)
            if verbose:
                print(f"Thought: {step.thought}")
            if step.is_final:
                return AgentResult(task=task, answer=step.final_answer or "", steps=history)
            tool = tool_by_name(self.tools, step.tool_name or "")
            if tool is None:
                observation = f"Error: no tool named '{step.tool_name}'."
            else:
                if verbose:
                    print(f"Action: {step.tool_name}({step.tool_input})")
                observation = tool.run(step.tool_input)
                if verbose:
                    print(f"Observation: {observation}\n")
            history.append(
                HistoryEntry(
                    thought=step.thought,
                    tool_name=step.tool_name or "",
                    tool_input=step.tool_input,
                    observation=observation,
                )
            )
        # Step budget exhausted: answer from the best observation we have.
        last = history[-1].observation if history else "No observations were made."
        return AgentResult(
            task=task,
            answer=f"I ran out of steps. Last observation: {last}",
            steps=history,
            success=False,
        )


def make_agent(max_steps: int = 6) -> ReActAgent:
    """Build the default agent: MockLLM backend + the standard tools."""
    tools = default_tools()
    return ReActAgent(llm=MockLLM(tools=tools), tools=tools, max_steps=max_steps)
