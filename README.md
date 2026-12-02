# Tool-Using AI Agent (ReAct)

A small, complete ReAct-style AI agent in Python: it reasons in a
**Thought → Action → Observation** loop and calls tools to answer
multi-step tasks. Built as a GitHub portfolio project for an AI/ML
Engineer role — Python, LLMs, AI agents, REST-style tool interfaces,
evaluation, Docker and CI.

It runs with **no API keys and no network**: the default LLM backend is
a deterministic, rule-based mock that does real reasoning over the
tools (classifying the task, picking the right tool, and combining a
retrieved number with a follow-up calculation). An external
OpenAI-compatible provider is supported optionally via environment
variables, but is never required.

## How the ReAct loop works

```mermaid
flowchart TD
    U[User task] --> L[LLM backend: next_step]
    L -->|final_answer| A[Final answer]
    L -->|tool call| T[Execute tool]
    T --> O[Observation]
    O --> L
    L -->|max_steps reached| F[Step-limit answer]
```

1. The **LLM backend** (`agent/llm.py`) looks at the task and the
   history so far and returns one `Step`: a thought plus either a tool
   call or a final answer.
2. The **agent** (`agent/agent.py`) executes the requested tool and
   appends the observation to the history.
3. Steps 1–2 repeat until the backend returns a final answer or
   `max_steps` (default 6) is reached.
4. Every step is recorded in an `AgentResult`, so any run can be
   inspected (`--verbose`) and scored by the evaluator.

The agent only talks to the `LLMBackend` protocol (`next_step(task,
history) -> Step`), so swapping the backend is one line. Tools share a
single interface too (`name`, `description`, `run(input) -> str`), so
adding a tool is one class plus one line in `default_tools()`.

### Tools

| Tool | What it does |
| --- | --- |
| `calculator` | Safe arithmetic (AST-based, no `eval()` of arbitrary code), e.g. `(15 + 27) * 3` → `126` |
| `file_search` | Keyword search over the bundled local documents in `data/` (handbook, annual report, product catalogue), ranked by keyword overlap |
| `web_search` | **Offline stub** — searches a bundled local index (`data/web_index.json`), *not* the live web. Every result is labelled `[bundled web index]` so it is never mistaken for a live search. Swap this class for a real search-API client (same interface) to go live. |

### The mock LLM

`MockLLM` is rule-based, not random: it classifies the task
(arithmetic / local fact / external information), picks the matching
tool, and — for multi-step tasks — reads numbers back out of tool
observations to build follow-up calculator calls (e.g. it finds the
`$120,000` budget in the handbook, then computes `120000 * 0.1`).
That is what makes the demo, tests and evaluation fully reproducible.

## Project layout

```
ai-agent/
├── agent/            # the agent package
│   ├── __init__.py
│   ├── __main__.py   # CLI: python -m agent run "task"
│   ├── agent.py      # ReAct loop + AgentResult
│   ├── llm.py        # LLMBackend protocol, MockLLM, OpenAICompatibleLLM
│   └── tools.py      # calculator, file_search, web_search (offline stub)
├── data/             # bundled knowledge: handbook.md, report.md,
│                     #   products.md, web_index.json
├── eval/             # evaluation: tasks.json (10 tasks) + evaluate.py
├── tests/            # pytest suite
├── Dockerfile
├── .github/workflows/ci.yml   # CI: pytest + evaluation on every push/PR
├── requirements.txt  # pytest only — the agent itself uses the stdlib
├── LICENSE           # MIT
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pytest only; the agent needs no deps
```

## Usage

```bash
# Run one task (default backend: MockLLM, no key needed)
python -m agent run "What is 124 * 37?"
# 4588

# Show the Thought / Action / Observation trace
python -m agent run "What is 124 * 37?" --verbose

# List the tools
python -m agent tools
```

### Optional: use a real LLM backend

Set these environment variables to use any OpenAI-compatible
chat-completions endpoint instead of the mock. If they are unset, the
mock is used — the agent never requires a key.

```bash
export LLM_PROVIDER=openai-compatible
export LLM_API_KEY=sk-...
export LLM_BASE_URL=https://api.openai.com/v1   # optional
export LLM_MODEL=gpt-4o-mini                    # optional
python -m agent run "What is 124 * 37?"
```

### Docker

```bash
docker build -t ai-agent .
docker run --rm ai-agent
```

## Example tasks (real outputs)

```bash
$ python -m agent run "What is 124 * 37?"
4588

$ python -m agent run "According to the handbook, what is the refund policy window?"
handbook.md: Customers may request a full refund within 30 days of purchase. After 30 days, refunds are issued as store credit only.

$ python -m agent run "Search the web for the quantum computing breakthrough in 2024."
[bundled web index] Quantum computing breakthrough 2024: Researchers demonstrated a quantum error-correction milestone in 2024, running a logical qubit for over an hour.

$ python -m agent run "According to the handbook, the annual budget is listed there. What is 10% of the annual budget?"
12000
```

A multi-step trace (`--verbose`) for the last one:

```
Thought: This asks for a fact from the bundled documents; I will search them.
Action: file_search(handbook, the annual budget is listed there. What is 10% of the annual budget)
Observation: handbook.md: The annual operating budget for Northwind Labs is $120,000.

Thought: The observation gives me the number I need; I will calculate 120000 * 0.1.
Action: calculator(120000 * 0.1)
Observation: 12000

Final answer: 12000
```

## Evaluation — measured results

`eval/evaluate.py` runs the agent on the 10 bundled tasks in
`eval/tasks.json` (3 calculator, 3 file-search, 2 web-search-stub,
2 multi-step) and passes a task when the expected answer appears in
the agent's final answer. Measured on this machine (Python 3.12.3,
2026-12-02, mock backend, no API key):

```
Success rate: 10/10 = 100.0%
  calculator: 3/3
  file_search: 3/3
  web_search: 2/2
  multi-step: 2/2
```

Run it yourself:

```bash
python -m eval.evaluate
```

## Tests

```bash
python -m pytest tests/ -q
# 19 passed
```

The suite (19 tests) covers the calculator (including rejection of
non-arithmetic input), file search, the labelled offline web stub,
the ReAct loop (single-step, multi-step, step-limit, determinism),
the CLI, and the evaluation script itself.

## Limitations (honest notes)

- The default LLM is rule-based, so it handles the task shapes it was
  designed for (arithmetic, bundled-document facts, bundled-index
  lookup, and simple combinations) — not open-ended conversation.
  Point `LLM_PROVIDER` at a real model for that.
- `web_search` is an offline stub over bundled data, by design. It is
  labelled as such in code, docs and every observation.
- The bundled `data/` documents describe a fictional company
  (Northwind Labs) created for the demo.
