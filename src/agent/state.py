"""
================================================================================
  AGENT STATE  (src/agent/state.py)
================================================================================

📚 LEARNING: What is State in LangGraph?

State is the "memory" of your agent. It's a Python dictionary that gets passed
through every node in the graph. When a node runs, it receives the current state,
does its work, and returns a partial update to the state.

LangGraph merges that update back into the master state using "reducers" —
functions that define HOW to combine the old value with the new value.

Think of it like a Redux store in React, or a database that every node can
read from and write to.

Key concept: State is IMMUTABLE in the sense that nodes never modify it directly.
They return a dict of changes, and LangGraph applies those changes using the
reducer functions you specify.

Why TypedDict?
  - Gives you type hints for free
  - Makes the state's shape explicit and self-documenting
  - LangGraph uses it to validate state updates
================================================================================
"""

from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(dict):
    """
    The shared state dictionary passed between all nodes in our agent graph.

    📚 LEARNING: The 'messages' field

    This is the conversation history — a list of messages from different sources:
      - HumanMessage: What the user said
      - AIMessage: What the LLM responded (may include tool_calls)
      - ToolMessage: The result of a tool execution

    The key magic is: Annotated[list, add_messages]

    'Annotated' attaches metadata to the type hint — specifically the REDUCER
    function 'add_messages'. When a node returns {"messages": [new_msg]},
    LangGraph calls:
        add_messages(current_messages, [new_msg])
    which APPENDS the new message instead of REPLACING the whole list.

    Without a reducer, returning {"messages": [new_msg]} would wipe out
    all previous messages! The reducer prevents that.

    add_messages is smart enough to:
      - Append new messages to the list
      - Update existing messages if they share the same ID (for streaming)
      - Handle deduplication
    """

    messages: Annotated[list[BaseMessage], add_messages]
