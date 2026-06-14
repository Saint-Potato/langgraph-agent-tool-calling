"""
================================================================================
  GITHUB WRITE TOOLS  (src/tools/write_tools.py)
================================================================================

📚 LEARNING: Write Tools vs Read Tools

Read tools (repo_tools.py) are safe to call at any time — they only observe.
Write tools change state in the world — they have real consequences.

In IDE agents like Cursor, write tools include:
  - write_file (creates/modifies local files)
  - run_terminal_command (executes shell commands)
  - apply_diff (patches code)

Here we have one write tool: create_issue. It creates a real GitHub issue on
the repository. This demonstrates:
  1. How write tools are defined exactly the same way as read tools (@tool)
  2. How the LLM decides when write operations are appropriate
  3. How to handle confirmation/safety in a write tool

⚠️  WARNING: This tool creates REAL issues on GitHub repositories.
    It will only succeed if your GITHUB_TOKEN has write access to the repo.
    For repos you don't own, this will fail gracefully with an error message.
================================================================================
"""

import os
from typing import Optional

from github import GithubException
from langchain_core.tools import tool

# Reuse the cached client from repo_tools
from src.tools.repo_tools import _get_repo


@tool
def create_issue(
    repo_full_name: str,
    title: str,
    body: str,
    labels: Optional[list[str]] = None,
) -> str:
    """
    Create a new GitHub issue in a repository.

    Use this tool only when the user explicitly asks to create an issue,
    report a bug, or add a feature request. Do NOT use this proactively.
    Always confirm with the user before creating an issue.

    Returns the URL of the created issue on success.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
                        You must have write access to this repository.
        title: The issue title. Should be concise and descriptive.
               Example: "Bug: TypeError in authentication module"
        body: The full issue body in Markdown format. Include:
              - What the problem is / what feature is requested
              - Steps to reproduce (for bugs)
              - Expected vs actual behavior (for bugs)
        labels: Optional list of label names to apply to the issue.
                Examples: ["bug"], ["enhancement", "good first issue"]
                Labels must already exist in the repository.
    """
    try:
        repo = _get_repo(repo_full_name)

        # Prepare label objects if provided
        label_objects = []
        if labels:
            for label_name in labels:
                try:
                    label_objects.append(repo.get_label(label_name))
                except GithubException:
                    # Label doesn't exist — skip it rather than crashing
                    pass

        issue = repo.create_issue(
            title=title,
            body=body,
            labels=label_objects if label_objects else [],
        )

        return (
            f"✅ Issue created successfully!\n"
            f"Title: {issue.title}\n"
            f"Number: #{issue.number}\n"
            f"URL: {issue.html_url}\n"
            f"Status: {issue.state}"
        )

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        if e.status == 403:
            return (
                f"Permission denied: Your GitHub token does not have write access "
                f"to '{repo_full_name}'. Issue was NOT created."
            )
        if e.status == 404:
            return f"Repository '{repo_full_name}' not found. Issue was NOT created."
        return f"GitHub API error: {e.data.get('message', str(e))}"


# Write tools list — keep separate from read tools so the agent can be
# configured to use only read tools in safe/demo mode
ALL_WRITE_TOOLS = [
    create_issue,
]
