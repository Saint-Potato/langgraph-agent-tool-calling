"""
================================================================================
  INTERACTIVE CLI  (src/cli/app.py)
================================================================================

A Rich-powered terminal interface for the GitHub Repo Agent.

Features:
  • Real-time streaming of LLM responses
  • Live display of tool calls as they happen (like watching an IDE agent work)
  • Toggle between custom graph and prebuilt agent (/switch)
  • Print the Mermaid graph diagram (/graph)
  • Session memory within a single run
  • Color-coded message types (user / AI / tool call / tool result)

Run with:
  python -m src.cli.app
================================================================================
"""

import sys
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich import print as rprint
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.syntax import Syntax
from rich.text import Text

load_dotenv()

console = Console()


# ==============================================================================
# DISPLAY HELPERS
# ==============================================================================

def display_welcome():
    """Show the startup banner."""
    console.print()
    console.print(Panel.fit(
        "[bold cyan]🤖 GitHub Repo Agent[/bold cyan]\n"
        "[dim]Powered by LangGraph + OpenAI + PyGithub[/dim]\n\n"
        "[white]This agent can explore any GitHub repository using natural language.\n"
        "It uses tool calling to autonomously read files, search code, and more.[/white]\n\n"
        "[bold]Commands:[/bold]\n"
        "  [cyan]/switch[/cyan]   — Toggle between custom graph and prebuilt agent\n"
        "  [cyan]/graph[/cyan]    — Print the Mermaid diagram of the current agent graph\n"
        "  [cyan]/reset[/cyan]    — Clear conversation history\n"
        "  [cyan]/help[/cyan]     — Show this help message\n"
        "  [cyan]Ctrl+C[/cyan]    — Exit",
        title="[bold cyan]GitHub Repo Agent[/bold cyan]",
        border_style="cyan",
    ))
    console.print()


def display_help():
    """Display help information."""
    console.print(Panel(
        "[bold]Available Commands[/bold]\n\n"
        "[cyan]/switch[/cyan]  — Toggle between the [yellow]custom StateGraph[/yellow] "
        "(graph.py) and [green]prebuilt agent[/green] (prebuilt_agent.py)\n\n"
        "[cyan]/graph[/cyan]   — Print the Mermaid flowchart source for the current "
        "agent graph. Paste it at [link=https://mermaid.live]mermaid.live[/link] to visualize.\n\n"
        "[cyan]/reset[/cyan]   — Clear the conversation history (start fresh)\n\n"
        "[bold]Example queries:[/bold]\n"
        "  • [italic]What does this repo do?[/italic]\n"
        "  • [italic]Show me the file structure[/italic]\n"
        "  • [italic]Read the main entry point file[/italic]\n"
        "  • [italic]Find all files that use the word 'authentication'[/italic]\n"
        "  • [italic]What branches exist?[/italic]\n"
        "  • [italic]Show me the last 5 commits[/italic]\n"
        "  • [italic]Find where the database connection is configured[/italic]\n\n"
        "[dim]The agent will automatically call the right tools — watch the "
        "tool calls appear in real-time as it works![/dim]",
        title="[bold]Help[/bold]",
        border_style="dim",
    ))


def display_tool_call(tool_name: str, tool_args: dict):
    """Display a tool call being made by the agent."""
    args_display = "\n".join(
        f"  [dim]{k}:[/dim] [yellow]{v!r}[/yellow]"
        for k, v in tool_args.items()
    )
    console.print(Panel(
        f"[bold yellow]🔧 Calling:[/bold yellow] [cyan]{tool_name}[/cyan]\n{args_display}",
        border_style="yellow",
        padding=(0, 1),
    ))


def display_tool_result(tool_name: str, result: str):
    """Display the result returned from a tool."""
    # Truncate very long results for display purposes
    display_result = result if len(result) < 1500 else result[:1500] + "\n... [dim](truncated for display)[/dim]"
    console.print(Panel(
        f"[bold green]✅ Result from[/bold green] [cyan]{tool_name}[/cyan]:\n\n{display_result}",
        border_style="green",
        padding=(0, 1),
    ))


def display_ai_message(content: str):
    """Display the final AI response using Markdown rendering."""
    console.print()
    console.print(Rule("[bold cyan]Agent Response[/bold cyan]", style="cyan"))
    console.print(Markdown(content))
    console.print()


def display_agent_mode(mode: str):
    """Show which agent mode is active."""
    if mode == "custom":
        console.print(
            "[dim]Agent mode:[/dim] [yellow]Custom StateGraph[/yellow] "
            "[dim](src/agent/graph.py)[/dim]"
        )
    else:
        console.print(
            "[dim]Agent mode:[/dim] [green]Prebuilt create_react_agent[/green] "
            "[dim](src/agent/prebuilt_agent.py)[/dim]"
        )


# ==============================================================================
# AGENT RUNNER
# ==============================================================================

def run_agent_query(app, messages: list, query: str) -> list:
    """
    Send a query to the agent and display tool calls + response in real-time.

    📚 LEARNING: Streaming vs. Invoke

    app.stream() yields a sequence of events as the graph runs. Each event
    is a dict like {"agent": {"messages": [...]}} or {"tools": {"messages": [...]}}.

    The key is the dict key — it tells us WHICH node just produced output:
      - "agent" → the LLM produced a message (may have tool calls)
      - "tools" → the ToolNode executed tools and returned results

    This lets us display tool calls as they happen, giving the user visibility
    into the agent's reasoning process — exactly like watching Cursor's agent
    mode work through your codebase.

    Returns the updated messages list.
    """
    # Append the new user message to history
    messages = messages + [HumanMessage(content=query)]

    console.print()
    console.print(Rule("[bold]Agent Working...[/bold]", style="dim"))

    final_response = ""
    tool_call_count = 0

    # Stream events from the graph
    for event in app.stream({"messages": messages}, stream_mode="values"):
        last_message = event["messages"][-1]

        # ── Agent node produced output ──────────────────────────────────────
        if isinstance(last_message, AIMessage):
            if last_message.tool_calls:
                # The LLM decided to call tools — display each one
                for tc in last_message.tool_calls:
                    tool_call_count += 1
                    display_tool_call(tc["name"], tc.get("args", {}))
            elif last_message.content:
                # The LLM produced a final text response — this is the answer
                final_response = last_message.content

        # ── Tool node produced output ───────────────────────────────────────
        elif isinstance(last_message, ToolMessage):
            display_tool_result(last_message.name, last_message.content)

    # Display the final answer
    if final_response:
        display_ai_message(final_response)

    if tool_call_count > 0:
        console.print(
            f"[dim]ℹ️  Agent made {tool_call_count} tool call(s) to answer your question.[/dim]\n"
        )

    # Return the updated message history (for multi-turn conversation)
    return event["messages"]


# ==============================================================================
# MAIN CLI LOOP
# ==============================================================================

def main():
    """Main entry point for the interactive CLI."""
    display_welcome()

    # Ask for the GitHub repository to work with
    console.print("[bold]Which GitHub repository do you want to explore?[/bold]")
    console.print("[dim]Enter in 'owner/repo' format, e.g. 'langchain-ai/langgraph'[/dim]")
    repo_input = Prompt.ask("\n[cyan]Repository[/cyan]").strip()

    # Handle full URLs like https://github.com/owner/repo
    if "github.com/" in repo_input:
        parts = repo_input.split("github.com/")[-1].rstrip("/")
        repo_full_name = "/".join(parts.split("/")[:2])
    else:
        repo_full_name = repo_input

    console.print(
        f"\n[green]✓ Target repo:[/green] [bold]{repo_full_name}[/bold]\n"
    )

    # Build both agents (lazy — only used when needed)
    # We import here to avoid slow startup if there are config errors
    console.print("[dim]Initializing agents...[/dim]")

    try:
        from src.agent.graph import build_graph
        from src.agent.prebuilt_agent import build_prebuilt_agent

        custom_app = build_graph()
        prebuilt_app = build_prebuilt_agent()
    except ValueError as e:
        console.print(f"[red]❌ Configuration error:[/red] {e}")
        console.print("[dim]Make sure your .env file has OPENAI_API_KEY and GITHUB_TOKEN.[/dim]")
        sys.exit(1)

    console.print("[green]✓ Agents ready![/green]\n")

    # Track state
    agent_mode = "custom"  # Start with the custom graph
    app = custom_app
    messages = []  # Conversation history (accumulates across turns)

    display_agent_mode(agent_mode)
    console.print(
        f"[dim]Context: All queries apply to [bold]{repo_full_name}[/bold]. "
        "The agent will use this repo in its tool calls.[/dim]\n"
    )

    # Build the context injection prefix
    # This prepends the repo name to every query so the user doesn't have to
    # repeat it every time.
    repo_context = (
        f"[Working with repository: {repo_full_name}] "
    )

    # ── Main conversation loop ─────────────────────────────────────────────────
    while True:
        try:
            user_input = Prompt.ask("[bold cyan]You[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye! 👋[/dim]")
            break

        if not user_input:
            continue

        # ── Handle slash commands ──────────────────────────────────────────────
        if user_input.lower() == "/switch":
            if agent_mode == "custom":
                agent_mode = "prebuilt"
                app = prebuilt_app
            else:
                agent_mode = "custom"
                app = custom_app
            console.print()
            display_agent_mode(agent_mode)
            console.print(
                "[dim]Note: Switching agents resets the conversation history "
                "(different state objects).[/dim]\n"
            )
            messages = []
            continue

        elif user_input.lower() == "/graph":
            console.print()
            console.print(Panel(
                "[bold]Mermaid diagram source (paste at mermaid.live to visualize):[/bold]\n\n"
                + app.get_graph().draw_mermaid(),
                title="[bold]Agent Graph Structure[/bold]",
                border_style="cyan",
            ))
            console.print()
            continue

        elif user_input.lower() == "/reset":
            messages = []
            console.print("[green]✓ Conversation history cleared.[/green]\n")
            continue

        elif user_input.lower() in ("/help", "/?"):
            display_help()
            continue

        elif user_input.startswith("/"):
            console.print(
                f"[red]Unknown command:[/red] {user_input}. "
                "Type [cyan]/help[/cyan] for available commands.\n"
            )
            continue

        # ── Run the agent with the user's query ───────────────────────────────
        # Prepend repo context so the agent knows which repo to work with
        full_query = repo_context + user_input

        try:
            messages = run_agent_query(app, messages, full_query)
        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️  Query interrupted. Ready for next question.[/yellow]\n")
        except Exception as e:
            console.print(f"\n[red]❌ Error:[/red] {e}\n")
            console.print("[dim]This might be an API rate limit or network issue. Try again.[/dim]\n")


if __name__ == "__main__":
    main()
