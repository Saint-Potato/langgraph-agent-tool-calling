# How It Works: A Deep Dive into LLM Tool Calling & LangGraph

> This document explains the concepts behind the GitHub Repo Agent so you can understand **why** things are built the way they are, not just **what** they do.

---

## 1. What is Tool Calling?

Tool calling (also called "function calling") is a feature of modern LLMs that lets the model:
1. **Declare** it wants to call a specific function
2. **Specify** the exact arguments to pass
3. **Receive** the result and incorporate it into its reasoning

### The JSON Schema Contract

When you define a tool with `@tool`, LangChain converts it into a JSON Schema that gets sent to the LLM on every API call:

```json
{
  "name": "read_file_content",
  "description": "Read and return the full text content of a specific file...",
  "parameters": {
    "type": "object",
    "properties": {
      "repo_full_name": {
        "type": "string",
        "description": "The full repository name in 'owner/repo' format."
      },
      "file_path": {
        "type": "string",
        "description": "The path to the file inside the repo..."
      },
      "branch": {
        "type": "string",
        "description": "The branch name to read from."
      }
    },
    "required": ["repo_full_name", "file_path"]
  }
}
```

The LLM uses the `description` field to decide **when** to call the tool, and the `parameters` schema to know **what to fill in**.

### The Message Flow

```
User: "What does this repo do?"
         │
         ▼
┌─────────────────────────────┐
│  LLM API Call               │
│  Input: [system prompt]     │
│          [user message]     │
│          [tool schemas x6]  │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  LLM Response (tool call)   │
│  {                          │
│    "tool_calls": [{         │
│      "name": "get_repo_info"│
│      "args": {              │
│        "repo_full_name":    │
│          "openai/openai-py" │
│      }                      │
│    }]                       │
│  }                          │
└────────────┬────────────────┘
             │
             ▼  (LangGraph executes the Python function)
┌─────────────────────────────┐
│  Tool Result (ToolMessage)  │
│  "Repository: openai/...    │
│   Stars: 24,000             │
│   Language: Python ..."     │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  LLM API Call (2nd)         │
│  Input: [system prompt]     │
│          [user message]     │
│          [AIMessage w/ tc]  │
│          [ToolMessage]      │
│          [tool schemas x6]  │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  Final LLM Response (text)  │
│  "This is the official      │
│   OpenAI Python SDK. It     │
│   has 24k stars and is..."  │
└─────────────────────────────┘
```

**Key insight**: The LLM never directly calls your Python functions. It outputs a structured JSON message requesting a call, and your framework (LangGraph) does the actual execution. The LLM is just generating structured output.

---

## 2. The ReAct Loop (Reasoning + Acting)

ReAct is the pattern behind almost every AI coding agent. The cycle is:

```
      ┌──────────┐
      │  REASON  │  ← LLM thinks about what information it needs
      └────┬─────┘
           │
           ▼
      ┌──────────┐
      │   ACT    │  ← Calls a tool to get that information
      └────┬─────┘
           │
           ▼
      ┌──────────┐
      │ OBSERVE  │  ← Sees the tool result
      └────┬─────┘
           │
           ▼
      More info needed? ──yes──▶ REASON again
           │
          no
           │
           ▼
      ┌──────────┐
      │  ANSWER  │  ← Synthesizes all observations into a final response
      └──────────┘
```

### A Real Example Trace

Query: *"Find the main entry point and explain what it does"*

```
REASON: I need to find the main entry point. Let me look at the repo structure first.
ACT:    list_repo_tree(repo_full_name="owner/repo", path="")
OBSERVE: src/, tests/, main.py, README.md, setup.py

REASON: I can see main.py at the root — that's likely the entry point. Let me read it.
ACT:    read_file_content(repo_full_name="owner/repo", file_path="main.py")
OBSERVE: [file contents shown]

REASON: I now have enough information to answer.
ANSWER: "The main entry point is main.py. It initializes a FastAPI application,
         sets up database connections, and registers route handlers for..."
```

This trace is literally the conversation history — every tool call and result is stored as a message in `AgentState.messages`.

---

## 3. LangGraph: State, Nodes, Edges

### State — The Agent's Memory

```python
class AgentState(dict):
    messages: Annotated[list[BaseMessage], add_messages]
```

State is a shared dictionary that every node can read and update. The `add_messages` reducer ensures messages are **appended** to the list (not replaced) when a node returns `{"messages": [new_msg]}`.

Think of it as the conversation's "tape" — an ever-growing list of:
- `HumanMessage` (user input)
- `AIMessage` (LLM response, may include tool_calls)
- `ToolMessage` (tool execution result)

### Nodes — Workers

Each node is a Python function `(state) -> dict`:

```
call_model(state)  →  calls LLM, returns {"messages": [ai_response]}
ToolNode           →  reads tool_calls from ai_response, runs functions,
                      returns {"messages": [tool_result_1, tool_result_2]}
```

### Edges — Flow Control

```
START ──────────────────────▶ agent
agent ──(conditional)───────▶ tools   (if last message has tool_calls)
                         └──▶ END     (if last message is a text response)
tools ──────────────────────▶ agent   (always loop back after tool execution)
```

### The Compiled Graph

After calling `workflow.compile()`, you get an object that behaves like a function:
- `.invoke({"messages": [...]})` → runs the full graph, returns final state
- `.stream({"messages": [...]})` → yields state snapshots after each node runs

---

## 4. How This Maps to IDE Coding Agents

| Our GitHub Agent | IDE Agent (Cursor, Copilot) |
|---|---|
| `get_repo_info` | `get_workspace_info` |
| `list_repo_tree` | `list_directory` |
| `read_file_content` | `view_file` / `read_file` |
| `search_code` | `semantic_search` / `grep` |
| `create_issue` | `write_file` / `run_terminal` |
| GitHub REST API | Local filesystem / LSP |
| `AgentState.messages` | Conversation context window |
| `StateGraph` | Agent control loop |
| `should_continue` | "Does the LLM want more tools?" check |

The architecture is **identical** — the only difference is what the tools connect to (GitHub API vs local files).

---

## 5. Key Takeaways

After building this project, you should understand:

1. **Tools are just Python functions** — the `@tool` decorator converts them into JSON schemas the LLM can reason about.

2. **Docstrings are the LLM's interface** — the model reads your docstring to decide WHEN and HOW to call each tool. Better docstrings = better tool selection.

3. **The LLM doesn't run your code** — it outputs structured JSON requesting a call; LangGraph (via `ToolNode`) executes the real function.

4. **State is append-only conversation history** — every tool call and result is a message in the state list, which the LLM reads on each turn.

5. **Graphs are just routing logic** — nodes do work, edges decide where to go next, conditional edges make decisions based on state.

6. **ReAct is just a loop** — the agent loops between `call_model` and `tool_execution` until the LLM produces a response without tool calls.

7. **create_react_agent abstracts steps 1-6** — but the underlying mechanism is the same manual graph we built in `graph.py`.
