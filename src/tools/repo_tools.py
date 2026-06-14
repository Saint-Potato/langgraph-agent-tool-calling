"""
================================================================================
  GITHUB REPOSITORY TOOLS  (src/tools/repo_tools.py)
================================================================================

📚 LEARNING: What are Tools in the context of LLM agents?

Tools are functions that an LLM can choose to call during its reasoning loop.
The LLM does NOT call them directly — instead it produces a structured JSON
message saying "I want to call this function with these arguments", and the
agent framework (LangGraph) intercepts that message and runs the actual code.

Here's the flow:
  1. We define a tool (a Python function with a @tool decorator).
  2. LangGraph converts the function signature + docstring into a JSON schema.
  3. The JSON schema is sent to the LLM alongside the conversation history.
  4. The LLM decides whether to call a tool, and if so: which one + what args.
  5. LangGraph's ToolNode executes the real Python function.
  6. The result is appended to the conversation as a ToolMessage.
  7. The LLM sees the result and reasons further.

This is exactly what IDE agents like Cursor or GitHub Copilot do — except
they use tools like read_local_file, list_directory, run_terminal, etc.
We replicate that pattern here against the GitHub API.

Key insight: The docstring is read by the LLM to understand WHEN and HOW
to use each tool. A bad docstring = an agent that misuses or ignores tools.
================================================================================
"""

import os
from functools import lru_cache
from typing import Optional

from github import Github, Auth, GithubException
from langchain_core.tools import tool


# ==============================================================================
# GITHUB CLIENT INITIALIZATION
# ==============================================================================
# We use lru_cache so we only create one GitHub client per token value.
# This avoids reconnecting on every tool call.

@lru_cache(maxsize=1)
def _get_github_client() -> Github:
    """
    Returns a cached GitHub API client.

    📚 LEARNING: Why use a cached client?
    Tools are called many times during a single agent session. Creating a new
    GitHub connection on each call would be wasteful. We cache the client
    so it's created once and reused throughout the session.
    """
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise ValueError(
            "GITHUB_TOKEN environment variable is not set. "
            "Copy .env.example to .env and add your GitHub Personal Access Token."
        )
    auth = Auth.Token(token)
    return Github(auth=auth)


def _get_repo(repo_full_name: str):
    """Helper to get a GitHub repo object, with a helpful error message."""
    try:
        return _get_github_client().get_repo(repo_full_name)
    except GithubException as e:
        if e.status == 404:
            raise ValueError(
                f"Repository '{repo_full_name}' not found. "
                "Make sure the format is 'owner/repo-name' (e.g. 'openai/openai-python')."
            )
        raise


# ==============================================================================
# TOOL DEFINITIONS
# ==============================================================================
#
# 📚 LEARNING: The @tool decorator
#
# @tool does three things:
#   1. Wraps the function so LangChain/LangGraph recognizes it as a callable tool.
#   2. Extracts the function signature to build a JSON schema the LLM sees.
#   3. Uses the docstring as the tool's description — the LLM reads this to
#      decide when to call the tool.
#
# The JSON schema generated from get_repo_info looks like:
# {
#   "name": "get_repo_info",
#   "description": "Get metadata about a GitHub repository...",
#   "parameters": {
#     "type": "object",
#     "properties": {
#       "repo_full_name": {"type": "string", "description": "..."}
#     },
#     "required": ["repo_full_name"]
#   }
# }
#
# The LLM fills in this schema when it decides to call the tool.
# ==============================================================================


@tool
def get_repo_info(repo_full_name: str) -> str:
    """
    Get high-level metadata about a GitHub repository.

    Returns the repository description, primary programming language, star
    count, fork count, open issue count, default branch, topics/tags, and
    the repository URL.

    Use this tool when the user asks what a repo is about, its popularity,
    its tech stack, or wants a general overview before diving deeper.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
                        Examples: 'openai/openai-python', 'langchain-ai/langgraph',
                        'facebook/react'
    """
    try:
        repo = _get_repo(repo_full_name)
        # Build a human-readable summary string. This is what the LLM will see.
        info = [
            f"Repository: {repo.full_name}",
            f"Description: {repo.description or 'No description provided'}",
            f"Language: {repo.language or 'Not specified'}",
            f"Stars: {repo.stargazers_count:,}",
            f"Forks: {repo.forks_count:,}",
            f"Open Issues: {repo.open_issues_count:,}",
            f"Default Branch: {repo.default_branch}",
            f"Topics: {', '.join(repo.topics) if repo.topics else 'None'}",
            f"License: {repo.license.name if repo.license else 'Not specified'}",
            f"URL: {repo.html_url}",
            f"Created: {repo.created_at.strftime('%Y-%m-%d')}",
            f"Last Updated: {repo.updated_at.strftime('%Y-%m-%d')}",
        ]
        return "\n".join(info)
    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        return f"GitHub API error: {e.data.get('message', str(e))}"


@tool
def list_repo_tree(
    repo_full_name: str,
    path: str = "",
    branch: Optional[str] = None,
) -> str:
    """
    List the files and directories at a given path inside a GitHub repository.

    This is equivalent to running 'ls' or looking at the file tree in an IDE.
    Use this tool to understand the project structure before reading specific files.
    Start with path="" to see the root directory, then navigate deeper.

    Returns a formatted list showing whether each item is a file or directory,
    along with file sizes for files.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
        path: The directory path inside the repo to list. Use "" (empty string)
              for the root directory. Use forward slashes for subdirectories,
              e.g. "src/components" or "tests".
        branch: The branch name to read from. If not specified, uses the
                repository's default branch (usually 'main' or 'master').
    """
    try:
        repo = _get_repo(repo_full_name)
        ref = branch or repo.default_branch

        contents = repo.get_contents(path, ref=ref)

        # get_contents returns a list when path is a directory, single item if file
        if not isinstance(contents, list):
            return f"'{path}' is a file, not a directory. Use read_file_content to read it."

        if not contents:
            return f"Directory '{path}' is empty."

        # Sort: directories first, then files, both alphabetically
        dirs = sorted([c for c in contents if c.type == "dir"], key=lambda x: x.name)
        files = sorted([c for c in contents if c.type == "file"], key=lambda x: x.name)

        lines = [f"Contents of '{path or '/'}' (branch: {ref}):"]
        lines.append("")

        for d in dirs:
            lines.append(f"  📁 {d.name}/")

        for f in files:
            size_str = f"{f.size:,} bytes" if f.size else "0 bytes"
            lines.append(f"  📄 {f.name}  ({size_str})")

        lines.append(f"\nTotal: {len(dirs)} directories, {len(files)} files")
        return "\n".join(lines)

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        if e.status == 404:
            return f"Path '{path}' not found in repository '{repo_full_name}'."
        return f"GitHub API error: {e.data.get('message', str(e))}"


@tool
def read_file_content(
    repo_full_name: str,
    file_path: str,
    branch: Optional[str] = None,
) -> str:
    """
    Read and return the full text content of a specific file in a GitHub repository.

    This is the primary tool for examining code — equivalent to opening a file
    in an IDE. Use it to read source code, configuration files, documentation,
    requirements files, etc.

    For large files (>50KB), returns the first 8000 characters with a note
    about truncation. Use search_code to find specific sections in large files.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
        file_path: The path to the file inside the repo, using forward slashes.
                   Examples: 'README.md', 'src/main.py', 'config/settings.json'
        branch: The branch name to read from. Defaults to the repo's default branch.
    """
    try:
        repo = _get_repo(repo_full_name)
        ref = branch or repo.default_branch

        file_obj = repo.get_contents(file_path, ref=ref)

        # Handle the case where path points to a directory
        if isinstance(file_obj, list):
            return (
                f"'{file_path}' is a directory, not a file. "
                "Use list_repo_tree to see its contents."
            )

        # Decode the base64-encoded file content from GitHub's API
        # 📚 LEARNING: GitHub API returns file content as base64-encoded bytes.
        # decoded_content gives us the raw bytes, then we decode to UTF-8 text.
        try:
            content = file_obj.decoded_content.decode("utf-8")
        except UnicodeDecodeError:
            return f"'{file_path}' appears to be a binary file (e.g., image, compiled code) and cannot be displayed as text."

        # Truncate very large files to avoid filling the LLM's context window
        MAX_CHARS = 8000
        truncated = False
        if len(content) > MAX_CHARS:
            content = content[:MAX_CHARS]
            truncated = True

        header = f"File: {file_path} (branch: {ref}, size: {file_obj.size:,} bytes)"
        if truncated:
            header += f"\n⚠️  File truncated to {MAX_CHARS} characters (first portion shown)"

        separator = "─" * 60
        return f"{header}\n{separator}\n{content}"

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        if e.status == 404:
            return f"File '{file_path}' not found in repository '{repo_full_name}'."
        return f"GitHub API error: {e.data.get('message', str(e))}"


@tool
def search_code(
    query: str,
    repo_full_name: str,
) -> str:
    """
    Search for code patterns, function names, or text within a GitHub repository.

    This uses GitHub's code search API to find files containing specific
    text or patterns. Returns matching file paths and a snippet of each match.

    Use this when you need to find where a specific function is defined,
    where a certain import is used, or locate configuration values — without
    knowing the file path in advance.

    Examples of good search queries:
      - "def authenticate" (find where a function is defined)
      - "import pandas" (find files using a library)
      - "DATABASE_URL" (find where a config value is used)
      - "TODO" (find all TODO comments)
      - "class UserModel" (find a class definition)

    Args:
        query: The text or code pattern to search for.
        repo_full_name: The full repository name in 'owner/repo' format.
                        Search is scoped to this repository.
    """
    try:
        g = _get_github_client()
        # GitHub search API qualifier: "repo:owner/name" scopes the search
        search_query = f"{query} repo:{repo_full_name}"
        results = g.search_code(search_query)

        # GitHub code search returns a PaginatedList — we limit to 10 results
        # to avoid overwhelming the LLM's context window
        hits = []
        for item in results[:10]:
            hits.append(f"  📄 {item.path}  (repository: {item.repository.full_name})")

        if not hits:
            return f"No results found for '{query}' in {repo_full_name}."

        total = results.totalCount
        output = [
            f"Search results for '{query}' in {repo_full_name}:",
            f"(Showing up to 10 of {total} total matches)",
            "",
        ]
        output.extend(hits)
        output.append(
            "\nTip: Use read_file_content to examine any of these files in detail."
        )
        return "\n".join(output)

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        # Rate limit hit is common with code search
        if e.status == 403:
            return (
                "GitHub code search rate limit reached. "
                "Wait a moment and try again, or use list_repo_tree + read_file_content instead."
            )
        return f"GitHub API error: {e.data.get('message', str(e))}"


@tool
def list_branches(repo_full_name: str) -> str:
    """
    List all branches in a GitHub repository.

    Returns branch names along with the SHA of the latest commit on each branch.
    The default branch is marked clearly.

    Use this when the user asks what branches exist, wants to explore a specific
    feature branch, or needs to know the default branch name.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
    """
    try:
        repo = _get_repo(repo_full_name)
        branches = list(repo.get_branches())

        if not branches:
            return f"No branches found in '{repo_full_name}'."

        default = repo.default_branch
        lines = [f"Branches in {repo_full_name}:", ""]

        for branch in branches:
            marker = " ← (default)" if branch.name == default else ""
            short_sha = branch.commit.sha[:7]  # Show first 7 chars of commit hash
            lines.append(f"  🌿 {branch.name}  (latest commit: {short_sha}){marker}")

        lines.append(f"\nTotal: {len(branches)} branches")
        return "\n".join(lines)

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        return f"GitHub API error: {e.data.get('message', str(e))}"


@tool
def get_commit_history(
    repo_full_name: str,
    count: int = 10,
    branch: Optional[str] = None,
) -> str:
    """
    Get the recent commit history for a GitHub repository.

    Returns commit SHA, author name, date, and commit message for each commit.
    Useful for understanding recent changes, seeing who worked on the project,
    or checking how active the repository is.

    Args:
        repo_full_name: The full repository name in 'owner/repo' format.
        count: Number of recent commits to return. Defaults to 10. Maximum 30.
        branch: Branch to get history from. Defaults to the repo's default branch.
    """
    try:
        repo = _get_repo(repo_full_name)
        ref = branch or repo.default_branch

        # Clamp count to a reasonable range to avoid huge outputs
        count = max(1, min(count, 30))

        commits = list(repo.get_commits(sha=ref)[:count])

        if not commits:
            return f"No commits found on branch '{ref}' of '{repo_full_name}'."

        lines = [f"Recent {len(commits)} commits on '{ref}' branch:", ""]

        for commit in commits:
            sha = commit.sha[:7]
            author = commit.commit.author.name
            date = commit.commit.author.date.strftime("%Y-%m-%d")
            # Take only the first line of the commit message (subject line)
            message = commit.commit.message.split("\n")[0][:80]
            lines.append(f"  {sha}  {date}  [{author}]  {message}")

        return "\n".join(lines)

    except ValueError as e:
        return f"Error: {e}"
    except GithubException as e:
        return f"GitHub API error: {e.data.get('message', str(e))}"


# ==============================================================================
# TOOL REGISTRY
# ==============================================================================
# Collect all read tools into a single list for easy import by the agent.
# The agent will bind these to the LLM using llm.bind_tools(ALL_REPO_TOOLS).

ALL_REPO_TOOLS = [
    get_repo_info,
    list_repo_tree,
    read_file_content,
    search_code,
    list_branches,
    get_commit_history,
]
