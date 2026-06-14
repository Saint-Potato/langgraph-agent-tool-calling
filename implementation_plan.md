# GitHub Repo Agent — LangGraph Tool Calling Learning Project

## Goal

Build a **CLI-based AI agent** that can explore and interact with any GitHub repository using natural language. The project is designed as a **learning exercise** to deeply understand:

1. **Tool Calling** — How LLMs decide which tools to invoke, with what arguments, and how results flow back
2. **Agent Loops (ReAct)** — The Reason → Act → Observe cycle that powers autonomous agents
3. **LangGraph** — State management, graph construction, nodes, edges, and conditional routing

The agent will behave like a mini IDE agent — you give it a GitHub repo URL and ask questions like *"What does this project do?"*, *"Find all files related to authentication"*, or *"Show me the main entry point"*, and it autonomously calls GitHub API tools to answer.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                    CLI Interface                     │
│              (Rich interactive prompt)               │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│               LangGraph StateGraph                   │
│                                                      │
│  ┌──────────┐    ┌───────────┐    ┌──────────────┐  │
│  │  START    │───▶│  Agent    │───▶│  Should      │  │
│  │          │    │  Node     │    │  Continue?   │  │
│  └──────────┘    │ (LLM call)│    └──────┬───────┘  │
│                  └───────────┘       ┌───┴───┐      │
│                       ▲              │       │      │
│                       │            tools    END     │
│                       │              │              │
│                  ┌────┴────┐         │              │
│                  │  Tool   │◀────────┘              │
│                  │  Node   │                        │
│                  │(execute)│                        │
│                  └─────────┘                        │
└─────────────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│              GitHub Tools (PyGithub)                  │
│                                                      │
│  • get_repo_info      • list_repo_tree              │
│  • read_file_content  • search_code                 │
│  • list_branches      • get_commit_history          │
│  • create_issue                                     │
└─────────────────────────────────────────────────────┘
```

---

## User Review Required

> [!IMPORTANT]
> **LLM Provider Choice**: The plan defaults to **OpenAI (`gpt-4o`)** via `langchain-openai`. If you prefer a different provider (Anthropic Claude, Google Gemini, Groq, etc.), let me know — the code is easy to swap since LangGraph is provider-agnostic.

> [!IMPORTANT]
> **GitHub Token**: You will need a [GitHub Personal Access Token](https://github.com/settings/tokens) with `repo` scope. The project reads it from a `.env` file. No token is committed to source control.

> [!WARNING]
> **Write Operations**: The `create_issue` tool can create real issues on repos you have access to. It's included as a learning example of a write tool — if you prefer read-only, I can remove it.

---

## Open Questions

1. **Which LLM provider do you want to use?** (OpenAI, Anthropic, Google, Groq, or local via Ollama?)
2. **Do you want the write tool (`create_issue`) included**, or keep it strictly read-only?
3. **Do you want a Streamlit/Gradio web UI** in addition to the CLI, or is CLI-only fine for learning?

---

## Proposed Changes

### Project Structure

```
DRE-demo/
├── .env.example              # Template for API keys
├── .gitignore                 # Ignore .env, __pycache__, etc.
├── README.md                  # Project overview + learning guide
├── requirements.txt           # All dependencies
│
├── src/
│   ├── __init__.py
│   │
│   ├── tools/                 # 📌 LEARN: Tool definitions
│   │   ├── __init__.py
│   │   ├── repo_tools.py      # GitHub read tools (list tree, read file, search, etc.)
│   │   └── write_tools.py     # GitHub write tools (create issue)
│   │
│   ├── agent/                 # 📌 LEARN: Agent construction
│   │   ├── __init__.py
│   │   ├── state.py           # AgentState TypedDict definition
│   │   ├── graph.py           # Custom StateGraph (manual nodes + edges)
│   │   └── prebuilt_agent.py  # Comparison: create_react_agent (one-liner)
│   │
│   └── cli/                   # CLI interface
│       ├── __init__.py
│       └── app.py             # Rich-powered interactive CLI
│
├── docs/
│   └── HOW_IT_WORKS.md        # Deep-dive educational doc
│
└── examples/
    └── example_session.md     # Sample conversation transcript
```

---

### Dependencies

#### [NEW] [requirements.txt](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/requirements.txt)

```
langgraph>=0.4.0
langchain-core>=0.3.0
langchain-openai>=0.3.0
PyGithub>=2.6.0
python-dotenv>=1.1.0
rich>=14.0.0
```

---

### Tools — The Core Learning Area

#### [NEW] [repo_tools.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/tools/repo_tools.py)

This is where you learn **how tool calling works**. Each function:
- Uses the `@tool` decorator from `langchain_core.tools`
- Has a **detailed docstring** (this is what the LLM reads to decide when to call it)
- Has **typed parameters** (these become the JSON schema the LLM fills in)
- Returns a **string** (this is what the LLM sees as the tool result)

**Tools defined:**

| Tool | Purpose | Parameters | What it teaches |
|------|---------|------------|-----------------|
| `get_repo_info` | Get repo metadata (description, stars, language, etc.) | `repo_full_name` | Simplest tool — single param, returns structured data |
| `list_repo_tree` | List files/dirs at a path in the repo | `repo_full_name`, `path` (optional), `branch` (optional) | Shows how optional params work |
| `read_file_content` | Read a specific file's content | `repo_full_name`, `file_path`, `branch` (optional) | The core "read" operation — like an IDE's `view_file` |
| `search_code` | Search for code patterns in the repo | `query`, `repo_full_name` | Shows GitHub search API + how agents use search |
| `list_branches` | List all branches | `repo_full_name` | Simple listing tool |
| `get_commit_history` | Get recent commits | `repo_full_name`, `count` (optional) | Shows limiting/pagination patterns |

#### [NEW] [write_tools.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/tools/write_tools.py)

| Tool | Purpose | Parameters | What it teaches |
|------|---------|------------|-----------------|
| `create_issue` | Create a GitHub issue | `repo_full_name`, `title`, `body`, `labels` (optional) | Write operations, more complex schemas |

---

### Agent — Graph Construction

#### [NEW] [state.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/agent/state.py)

Defines `AgentState` using `TypedDict` with `Annotated[list, add_messages]`. Educational comments explain:
- Why state is a dict and not a class
- What `add_messages` reducer does (append vs overwrite)
- How state flows through the graph

#### [NEW] [graph.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/agent/graph.py) — **The main learning file**

Builds the agent **from scratch** using `StateGraph` to expose all internals:

1. **`call_model` node** — Invokes the LLM with the current message history + bound tools
2. **`tool_node`** — Uses `ToolNode` from `langgraph.prebuilt` to execute tool calls
3. **`should_continue` conditional edge** — Checks if the last message has `tool_calls`; if yes → route to tools, if no → route to END
4. **Graph assembly** — `StateGraph` → `add_node` → `add_edge` → `add_conditional_edges` → `compile()`

Every section has detailed comments explaining the "why", not just the "how".

#### [NEW] [prebuilt_agent.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/agent/prebuilt_agent.py)

A **comparison file** that does the same thing in ~10 lines using `create_react_agent`. This shows the student what `graph.py` is doing under the hood — and proves they're equivalent.

---

### CLI Interface

#### [NEW] [app.py](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/src/cli/app.py)

Interactive CLI using the `rich` library:

- Prompts for a GitHub repo URL at startup
- Enter natural language queries in a loop
- Displays agent reasoning steps in real-time (shows tool calls as they happen)
- Pretty-prints tool inputs/outputs in panels
- Supports switching between the custom graph and prebuilt agent (`/switch` command)
- `/graph` command to print the Mermaid diagram of the current graph
- `/help` command
- Ctrl+C to exit gracefully

---

### Documentation

#### [NEW] [HOW_IT_WORKS.md](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/docs/HOW_IT_WORKS.md)

A deep-dive educational document covering:

1. **What is Tool Calling?** — JSON schemas, function calling vs completion, how the LLM "sees" tools
2. **The ReAct Loop** — Reason → Act → Observe, with diagrams
3. **LangGraph Concepts** — State, Nodes, Edges, Conditional Edges, Compilation
4. **How This Project Maps to IDE Agents** — Drawing parallels between our GitHub tools and what Cursor/Copilot do locally
5. **Key Takeaways** — What you should understand after building this

#### [NEW] [README.md](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/README.md)

Setup instructions, usage examples, and project overview.

#### [NEW] [example_session.md](file:///c:/Users/aryan/OneDrive/Desktop/DRE-demo/examples/example_session.md)

A sample conversation showing the agent exploring a real repo, so you can see expected behavior before running it.

---

## Verification Plan

### Manual Verification
1. **Install dependencies**: `pip install -r requirements.txt`
2. **Set up `.env`** with `GITHUB_TOKEN` and `OPENAI_API_KEY`
3. **Run the CLI**: `python -m src.cli.app`
4. **Test each tool** by asking the agent:
   - *"What does this repo do?"* → should call `get_repo_info`
   - *"Show me the file structure"* → should call `list_repo_tree`
   - *"Read the README.md"* → should call `read_file_content`
   - *"Find all files that import pandas"* → should call `search_code`
   - *"What branches exist?"* → should call `list_branches`
   - *"Show me the last 5 commits"* → should call `get_commit_history`
5. **Test multi-step reasoning**: *"Find the main entry point and explain what it does"* → should call `list_repo_tree` first, then `read_file_content`
6. **Compare agents**: Use `/switch` to toggle between custom graph and prebuilt agent — verify identical behavior
7. **Visualize graph**: Use `/graph` to see the Mermaid diagram

### Code Review
- Verify all educational comments are accurate and helpful
- Ensure error handling returns useful messages to the agent (not crashes)
- Confirm `.env` is in `.gitignore`
