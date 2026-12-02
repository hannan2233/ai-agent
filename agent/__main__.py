"""CLI entry point: ``python -m agent run "task"``.

Also ``python -m agent tools`` to list the available tools.
"""

from __future__ import annotations

import argparse
import sys

from agent.llm import llm_from_env
from agent.tools import default_tools


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent", description="Tool-using ReAct agent")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the agent on one task")
    run_p.add_argument("task", help="The task to solve, e.g. 'What is 124 * 37?'")
    run_p.add_argument("--verbose", "-v", action="store_true", help="Print the Thought/Action/Observation trace")
    run_p.add_argument("--max-steps", type=int, default=6)

    sub.add_parser("tools", help="List the available tools")

    args = parser.parse_args(argv)

    if args.command == "tools":
        for tool in default_tools():
            print(f"{tool.name}: {tool.description}")
        return 0

    if args.command == "run":
        tools = default_tools()
        try:
            llm = llm_from_env(tools)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        from agent.agent import ReActAgent

        agent = ReActAgent(llm=llm, tools=tools, max_steps=args.max_steps)
        result = agent.run(args.task, verbose=args.verbose)
        if args.verbose:
            print(f"Final answer: {result.answer}")
        else:
            print(result.answer)
        return 0 if result.success else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
