"""
================================================================================
  CUSTOM LANGGRAPH AGENT  (src/agent/graph.py)
================================================================================

📚 LEARNING: Building a ReAct Agent Graph from Scratch

This file is the heart of the learning project. We build a tool-calling agent
manually using LangGraph's StateGraph, exposing every component:

  ┌─────────┐    ┌─────────────────┐    ┌───────────────────┐
  │  START  │───▶│   agent node    │───▶│  should_continue  │
  └─────────┘    │  (LLM decides   │    │  (conditional     │
                 │   next action)  │    │   routing logic)  │
                 └─────────────────┘    └────────┬──────────┘
                         ▲                       │
                         │                  ┌────┴────┐
                         │               "tools"    "end"
                         │                  │         │
                    ┌────┴─────┐            ▼         ▼
                    │ tool node │◀───────(execute)  (STOP)
                    │ (runs the │
                    │  functions│
                    └───────────┘

The loop continues until the LLM produces a message with NO tool calls,
at which point should_continue returns END and we get the final answer.

This is the ReAct (Reasoning + Acting) pattern:
  Reason → Act (call tool) → Observe (see result) → Reason → ... → Final Answer

Compare this to src/agent/prebuilt_agent.py which does the same thing in ~5 lines.
================================================================================
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.state import AgentState
from src.tools.repo_tools import ALL_REPO_TOOLS
from src.tools.write_tools import ALL_WRITE_TOOLS

load_dotenv()


# ==============================================================================
# SYSTEM PROMPT
# ==============================================================================
# The system prompt is the agent's "personality" and operational manual.
# It tells the LLM:
#   - What role it plays
#   - What tools it has and when to use them
#   - How to format its responses
#   - Any constraints or guidelines
#
# 📚 LEARNING: Good system prompts are critical for agent behavior.
# Compare this to how IDE agents have system prompts telling them to:
#   - Always read a file before editing it
#   - Use the terminal to verify changes
#   - Not modify files outside the project directory
# ==============================================================================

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
6. If a file is too large and truncated, focus on the visible portion and mention the truncation.
7. Only create issues when the user explicitly asks — never proactively.

Be concise but thorough. Show your reasoning by explaining what each tool call found."""


# ==============================================================================
# LLM INITIALIZATION
# ==============================================================================

def _create_llm():
    """
    Create and return the LLM with tools bound to it.

    📚 LEARNING: bind_tools()

    bind_tools() modifies the LLM's API call to include tool schemas in
    every request. The LLM can then respond with either:
      a) A regular text response  →  AIMessage(content="Hello")
      b) A tool call request      →  AIMessage(tool_calls=[{name: ..., args: ...}])

    The LLM chooses (b) when it thinks a tool is needed to answer the question.
    The LangGraph ToolNode detects (b) and executes the actual Python functions.

    tool_choice="auto" (the default) means the LLM decides whether to use tools.
    tool_choice="required" would force the LLM to always call at least one tool.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )

    all_tools = ALL_REPO_TOOLS + ALL_WRITE_TOOLS

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0,  # 0 = deterministic, better for tool calling
        streaming=True,  # Enables token-by-token output in the CLI
    )

    # Bind tools — this adds tool schemas to every API call
    return llm.bind_tools(all_tools), all_tools


# ==============================================================================
# NODE DEFINITIONS
# ==============================================================================
# Nodes are Python functions with this signature:
#   def node_name(state: AgentState) -> dict
#
# They receive the current state and return a PARTIAL UPDATE (a dict).
# LangGraph merges the update back into the state using the reducers.


def create_agent_node(llm_with_tools):
    """
    Factory that creates the 'agent' node function.

    📚 LEARNING: Why a factory function?
    We need to close over the LLM object. The node function itself must
    match the signature (state) -> dict, so we use a closure to capture
    the pre-built LLM.
    """
    def call_model(state: AgentState) -> dict:
        """
        The agent node: calls the LLM with the full conversation history.

        Input:  current state (contains all messages so far)
        Output: {"messages": [ai_response]} — the LLM's next message

        The LLM sees:
          - The system prompt (first message in every call)
          - All previous human/AI/tool messages (the conversation history)

        It returns either:
          - A plain text response (if it has enough info to answer)
          - An AIMessage with tool_calls (if it needs to call a tool)
        """
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        # Return only the new message — the add_messages reducer will append it
        return {"messages": [response]}

    return call_model


# ==============================================================================
# CONDITIONAL EDGE — THE ROUTING LOGIC
# ==============================================================================
# This is what makes the graph "intelligent" — it decides whether to loop
# back (call more tools) or stop (return the final answer to the user).


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """
    The conditional edge function — decides where to route after the agent node.

    📚 LEARNING: Conditional Edges

    A normal edge always goes from A → B.
    A conditional edge runs a function on the current state to decide:
      - Which node to go to next, OR
      - Whether to end the graph

    This function is the "should I call another tool?" decision point.

    Logic:
      - If the last LLM message contains tool_calls → route to "tools" node
      - Otherwise → route to END (return the answer)

    Returns:
      "tools"    — LangGraph routes to the ToolNode
      "__end__"  — LangGraph stops; the final state is returned to the caller
    """
    last_message = state["messages"][-1]

    # AIMessage.tool_calls is a list of tool call requests from the LLM.
    # It's empty [] when the LLM gives a final answer instead of calling a tool.
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "__end__"


# ==============================================================================
# GRAPH CONSTRUCTION
# ==============================================================================

def build_graph():
    """
    Assemble the StateGraph and compile it into a runnable agent.

    📚 LEARNING: StateGraph Construction Steps

    1. Create a StateGraph with your State class
       → This defines the "shape" of shared data

    2. Add nodes — each node is a function that transforms the state
       → workflow.add_node("name", function)

    3. Add edges — connections between nodes
       → workflow.add_edge("from", "to")          # always goes A → B
       → workflow.add_conditional_edges("from", fn) # fn decides where to go

    4. Set the entry point
       → workflow.add_edge(START, "first_node")

    5. Compile — validates the graph and returns a runnable Pregel object
       → app = workflow.compile()

    The compiled app has .invoke() and .stream() methods, just like an LLM.
    """
    llm_with_tools, all_tools = _create_llm()

    # ── 1. Initialize the graph with our state schema ──────────────────────────
    workflow = StateGraph(AgentState)

    # ── 2. Add nodes ───────────────────────────────────────────────────────────

    # Agent node: the LLM that decides what to do
    workflow.add_node("agent", create_agent_node(llm_with_tools))

    # Tool node: executes the tool functions the LLM chose to call
    # ToolNode is a prebuilt LangGraph component that:
    #   - Reads the tool_calls from the last AIMessage
    #   - Finds the matching Python function by name
    #   - Calls it with the provided arguments
    #   - Wraps results in ToolMessage objects
    #   - Returns {"messages": [ToolMessage, ToolMessage, ...]}
    workflow.add_node("tools", ToolNode(all_tools))

    # ── 3. Add edges ───────────────────────────────────────────────────────────

    # START → agent: every invocation begins with the agent node
    workflow.add_edge(START, "agent")

    # agent → (conditional): after the agent node, decide where to go
    # should_continue is called with the current state and returns the next node
    workflow.add_conditional_edges("agent", should_continue)

    # tools → agent: after executing tools, always go back to the agent
    # The agent will see the tool results and decide what to do next
    workflow.add_edge("tools", "agent")

    # ── 4. Compile ─────────────────────────────────────────────────────────────
    # checkpointer=None means no persistence (stateless between .invoke() calls)
    # For multi-turn persistence, you'd use: checkpointer=MemorySaver()
    app = workflow.compile()

    return app


# ==============================================================================
# CONVENIENCE: Get graph visualization (Mermaid)
# ==============================================================================

def get_graph_mermaid() -> str:
    """
    Returns the Mermaid diagram source for the agent graph.

    📚 LEARNING: Graph Visualization
    LangGraph can introspect the compiled graph and generate a Mermaid
    flowchart diagram. This is incredibly useful for:
      - Understanding the control flow visually
      - Debugging unexpected routing
      - Sharing architecture diagrams in documentation

    Paste the output into https://mermaid.live to see the diagram.
    """
    app = build_graph()
    return app.get_graph().draw_mermaid()
