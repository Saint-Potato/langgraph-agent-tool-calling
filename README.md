# 🤖 GitHub Repo Agent

**A LangGraph-powered AI agent that explores GitHub repositories using natural language — built as a learning project to understand LLM tool calling, ReAct agents, and graph-based workflows.**

> This is a hands-on learning project. Every file is heavily commented to explain the "why", not just the "what". Read `docs/HOW_IT_WORKS.md` for the full conceptual deep-dive.

---

## What This Project Teaches

| Concept | Where to Look |
|---------|--------------|
| **Tool Calling** — `@tool` decorator, JSON schemas, docstrings as LLM interface | `src/tools/repo_tools.py` |
| **Write Tools** — Safety patterns, error handling | `src/tools/write_tools.py` |
| **Agent State** — `TypedDict`, reducers, `add_messages` | `src/agent/state.py` |
| **Custom Graph** — `StateGraph`, nodes, edges, conditional routing | `src/agent/graph.py` |
| **Prebuilt Agent** — `create_react_agent` vs manual graph | `src/agent/prebuilt_agent.py` |
| **Streaming + CLI** — Watching tool calls in real-time | `src/cli/app.py` |
| **Conceptual Deep Dive** | `docs/HOW_IT_WORKS.md` |

---

## Project Structure

```
DRE-demo/
├── .env.example           # Template for API keys (copy to .env)
├── .gitignore
├── requirements.txt
├── README.md
│
├── src/
│   ├── tools/
│   │   ├── repo_tools.py  # 📌 READ THIS FIRST: 6 GitHub read tools
│   │   └── write_tools.py # 1 GitHub write tool (create issue)
│   │
│   ├── agent/
│   │   ├── state.py           # AgentState TypedDict
│   │   ├── graph.py           # 📌 Custom StateGraph (main learning file)
│   │   └── prebuilt_agent.py  # Same agent in ~10 lines (for comparison)
│   │
│   └── cli/
│       └── app.py         # Interactive terminal UI
│
├── docs/
│   └── HOW_IT_WORKS.md    # 📌 Conceptual deep dive — read this!
│
└── examples/
    └── example_session.md # Sample conversation transcript
```

---

## Quick Start

### 1. Clone and Install

```bash
cd DRE-demo
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
copy .env.example .env
```

Edit `.env` and fill in:
- `OPENAI_API_KEY` — from [platform.openai.com](https://platform.openai.com)
- `GITHUB_TOKEN` — from [github.com/settings/tokens](https://github.com/settings/tokens) (needs `repo` scope for private repos; `public_repo` for public only)

### 3. Run the Agent

```bash
python -m src.cli.app
```

You'll be prompted for a repository. Try `langchain-ai/langgraph` or any public repo.

---

## Example Session

```
Repository: langchain-ai/langgraph

You: What does this repo do?

🔧 Calling: get_repo_info
  repo_full_name: 'langchain-ai/langgraph'

✅ Result from get_repo_info:
  Repository: langchain-ai/langgraph
  Description: Build resilient language agents as graphs.
  Stars: 12,000
  Language: Python
  ...

─── Agent Response ────────────────────────────────
LangGraph is a library for building stateful, multi-actor applications with
LLMs, used to create agent and multi-agent workflows. It extends LangChain
and provides graph-based orchestration for complex agent loops...
```

```
You: Show me the file structure

🔧 Calling: list_repo_tree
  repo_full_name: 'langchain-ai/langgraph'
  path: ''

✅ Result from list_repo_tree:
  📁 docs/
  📁 examples/
  📁 langgraph/
  📁 tests/
  📄 README.md  (12,345 bytes)
  ...

─── Agent Response ────────────────────────────────
The repository has a clean Python package structure:
- `langgraph/` — the main library source code
- `docs/` — documentation and tutorials
- `examples/` — Jupyter notebook examples
...
```

---

## Agent Tools

| Tool | What it does |
|------|-------------|
| `get_repo_info` | Metadata: description, stars, language, topics |
| `list_repo_tree` | File tree at any path — like `ls` in a terminal |
| `read_file_content` | Full text content of any file |
| `search_code` | Code search via GitHub's search API |
| `list_branches` | All branches with latest commit SHA |
| `get_commit_history` | Recent commits with author + message |
| `create_issue` | Create a GitHub issue (write — requires token with write access) |

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `/switch` | Toggle between custom `StateGraph` and `create_react_agent` |
| `/graph` | Print the Mermaid diagram of the current agent graph |
| `/reset` | Clear conversation history |
| `/help` | Show available commands |
| `Ctrl+C` | Exit |

---

## Using an Alternative LLM

The project defaults to OpenAI `gpt-4o`. To switch providers:

### Anthropic Claude

```bash
pip install langchain-anthropic
```

In `src/agent/graph.py` and `src/agent/prebuilt_agent.py`, replace:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", ...)
```
with:
```python
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", ...)
```

And add `ANTHROPIC_API_KEY` to your `.env`.

### Google Gemini

```bash
pip install langchain-google-genai
```

```python
from langchain_google_genai import ChatGoogleGenerativeAI
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", ...)
```

---

## Recommended Reading Order

1. `docs/HOW_IT_WORKS.md` — Understand the concepts first
2. `src/tools/repo_tools.py` — See how tools are defined
3. `src/agent/state.py` — Understand agent memory
4. `src/agent/graph.py` — See the full graph construction
5. `src/agent/prebuilt_agent.py` — Compare with the one-liner version
6. `src/cli/app.py` — See how streaming and display work

---

## Next Steps (Extend the Project)

Once you understand this project, try these extensions:

- **Add persistence**: Use `MemorySaver` as a checkpointer so conversation history survives restarts
- **Add human-in-the-loop**: Use `interrupt_before=["tools"]` to ask for approval before write operations
- **Add a second agent**: Create a "code reviewer" agent that reads diffs and suggests improvements
- **Add RAG**: Embed all repo files and add a semantic search tool using vector embeddings
- **Switch to MCP**: Replace direct tool definitions with a GitHub MCP server
