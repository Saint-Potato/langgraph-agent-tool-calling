"""
================================================================================
  PREBUILT AGENT (for comparison)  (src/agent/prebuilt_agent.py)
================================================================================

📚 LEARNING: create_react_agent vs. custom StateGraph

In graph.py we built the agent manually from scratch — state, nodes, edges,
conditional routing. That's ~120 lines of code for the core logic.

THIS file does the EXACT same thing in ~10 lines using create_react_agent.

Why does this matter?
  → It proves you now understand what create_react_agent does under the hood.
  → You can choose the right level of abstraction for your project.
  → For custom behavior (custom state, multiple agents, special routing),
    you need the manual approach from graph.py.
  → For standard ReAct loops, create_react_agent is perfectly fine.

Rule of thumb:
  - Learning / custom logic → manual StateGraph (graph.py)
  - Standard chatbot agent → create_react_agent (this file)

Try running both with the same question — they should give identical answers.
================================================================================
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from src.tools.repo_tools import ALL_REPO_TOOLS
from src.tools.write_tools import ALL_WRITE_TOOLS

load_dotenv()

# The same system prompt from graph.py — same behavior, different construction
SYSTEM_PROMPT = """You are an expert GitHub repository analyst. You help users 
understand, explore, and work with GitHub repositories.

You have access to tools that let you:
  - Get repository metadata (get_repo_info)
  - Explore the file tree (list_repo_tree)
  - Read file contents (read_file_content)
  - Search for code patterns (search_code)
  - List branches (list_branches)
  - View commit history (get_commit_history)
  - Create issues (create_issue) — only when explicitly requested

GUIDELINES:
1. Before answering questions about code, explore the repo structure first.
2. When asked to "explain" a file or function, actually READ the file first.
3. For "find" queries, use search_code before guessing file paths.
4. Always use repo_full_name in 'owner/repo' format (e.g. 'langchain-ai/langgraph').
5. After gathering information with tools, synthesize it into a clear, helpful answer.
6. Only create issues when the user explicitly asks — never proactively.

Be concise but thorough. Show your reasoning by explaining what each tool call found."""


def build_prebuilt_agent():
    """
    Build the same GitHub repo agent using LangGraph's create_react_agent helper.

    📚 LEARNING: What create_react_agent does internally

    create_react_agent(model, tools, prompt) is equivalent to:
      1. Creates a StateGraph with MessagesState (same as our AgentState)
      2. Adds an "agent" node that calls model.bind_tools(tools)
      3. Adds a "tools" node using ToolNode(tools)
      4. Adds START → agent edge
      5. Adds agent → conditional edge (checks for tool_calls)
      6. Adds tools → agent edge
      7. Compiles and returns

    Source code: github.com/langchain-ai/langgraph/blob/main/langgraph/prebuilt/chat_agent_executor.py

    The 'prompt' parameter wraps every invocation with a system message —
    equivalent to our SystemMessage(content=SYSTEM_PROMPT) in call_model().
    """
    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,
        streaming=True,
    )

    all_tools = ALL_REPO_TOOLS + ALL_WRITE_TOOLS

    # This single call builds the entire graph from graph.py
    agent = create_react_agent(
        model=llm,
        tools=all_tools,
        prompt=SYSTEM_PROMPT,
    )

    return agent
