"""
Google ADK Supreme Category Champion MoA Engine (v1 Standalone Package).
------------------------------------------------------------------------
Self-contained, zero-cloud, zero-regex Mixture of Agents package with:
- Native Google ADK (LlmAgent, Runner, InMemorySessionService, FunctionTool)
- Official `adk web` compatibility (`root_agent` exported)
- DisjunctiveJTMS & EpistemicBlackboard
- Local Metal MPS llama-server inference manager
- Official A2A Protocol Server (a2a-sdk / JSON-RPC 2.0)
- Official MCP Protocol Server (Stdio & Streamable HTTP JSON-RPC 2.0)
"""

from .agent import root_agent
from .engine import ArchitectureOutput, GoogleAdkSupremeCategoryHybridMoA
from .llama_server import LlamaServerManager, query_llama_server
from .workspace_tool import (
    WorkspaceFileManager,
    append_workspace_file,
    get_workspace_file_manager,
    get_workspace_tools,
    list_workspace_files,
    read_workspace_file,
    workspace_append_file_tool,
    workspace_list_files_tool,
    workspace_read_file_tool,
    workspace_write_file_tool,
    write_workspace_file,
)

__all__ = [
    "root_agent",
    "ArchitectureOutput",
    "GoogleAdkSupremeCategoryHybridMoA",
    "LlamaServerManager",
    "query_llama_server",
    "WorkspaceFileManager",
    "get_workspace_file_manager",
    "read_workspace_file",
    "write_workspace_file",
    "append_workspace_file",
    "list_workspace_files",
    "workspace_read_file_tool",
    "workspace_write_file_tool",
    "workspace_append_file_tool",
    "workspace_list_files_tool",
    "get_workspace_tools",
]
