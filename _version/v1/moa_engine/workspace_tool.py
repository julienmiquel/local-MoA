"""
Autonomous Google ADK Workspace File Reading & Writing Tool (`workspace_fs`).
----------------------------------------------------------------------------
Provides secure, workspace-bounded file operations for Google ADK LlmAgents:
- `read_workspace_file`: Reads text files within the designated workspace directory.
- `write_workspace_file`: Writes/appends text files within the designated workspace directory.
- `list_workspace_files`: Lists files and directories within the workspace.
- Path traversal defense: Strictly enforces sandbox boundaries using `os.path.realpath`
  and `os.path.commonpath`. Rejects any path escaping the authorized workspace directory.
"""

from __future__ import annotations

import os
import time
from typing import List, Optional
from google.adk.tools import FunctionTool

DEFAULT_V1_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WORKSPACE_DIR = os.path.join(DEFAULT_V1_DIR, "work")


class WorkspaceFileManager:
    """Secure, sandboxed workspace filesystem manager for Google ADK."""

    def __init__(self, workspace_dir: Optional[str] = None):
        if workspace_dir is None:
            workspace_dir = os.environ.get("MOA_WORKSPACE_DIR", DEFAULT_WORKSPACE_DIR)
        self.workspace_dir = os.path.realpath(workspace_dir)
        os.makedirs(self.workspace_dir, exist_ok=True)

    def _resolve_safe_path(self, relative_or_abs_path: str) -> str:
        """
        Resolves path and guarantees it remains strictly inside `self.workspace_dir`.
        Raises PermissionError if path traversal is detected.
        """
        clean_path = (relative_or_abs_path or "").strip()
        if not clean_path:
            return self.workspace_dir

        if clean_path.startswith("/") or clean_path.startswith("\\"):
            clean_path = clean_path.lstrip("/\\")

        target = os.path.realpath(os.path.join(self.workspace_dir, clean_path))
        try:
            common = os.path.commonpath([self.workspace_dir, target])
        except ValueError:
            raise PermissionError(
                f"Path traversal detected: '{relative_or_abs_path}' escapes workspace '{self.workspace_dir}'"
            )

        if common != self.workspace_dir:
            raise PermissionError(
                f"Path traversal detected: '{relative_or_abs_path}' escapes workspace '{self.workspace_dir}'"
            )
        return target

    def read_file(self, file_path: str, max_bytes: int = 131072) -> str:
        """Reads a text file inside the workspace directory."""
        try:
            target = self._resolve_safe_path(file_path)
            if not os.path.exists(target):
                return f"Error: File '{file_path}' does not exist in workspace."
            if not os.path.isfile(target):
                return f"Error: Path '{file_path}' is a directory, not a file."

            file_size = os.path.getsize(target)
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_bytes)

            truncated_msg = f"\n[... Truncated: showing {max_bytes} of {file_size} bytes]" if file_size > max_bytes else ""
            return f"[Workspace File Read: {file_path} ({len(content)} chars)]\n{content}{truncated_msg}"
        except PermissionError as pe:
            return f"Security Error: {pe}"
        except Exception as e:
            return f"Error reading '{file_path}': {e}"

    def write_file(self, file_path: str, content: str, append: bool = False) -> str:
        """Writes or appends text content to a file inside the workspace directory."""
        try:
            target = self._resolve_safe_path(file_path)
            parent_dir = os.path.dirname(target)
            os.makedirs(parent_dir, exist_ok=True)

            mode = "a" if append else "w"
            with open(target, mode, encoding="utf-8") as f:
                f.write(content)

            verb = "appended to" if append else "written to"
            size = os.path.getsize(target)
            return (
                f"Success: Successfully {verb} workspace file '{file_path}' "
                f"({len(content)} chars written, total file size: {size} bytes)."
            )
        except PermissionError as pe:
            return f"Security Error: {pe}"
        except Exception as e:
            return f"Error writing to '{file_path}': {e}"

    def list_files(self, subpath: str = "") -> str:
        """Lists files and directories inside the workspace or a given subfolder."""
        try:
            target = self._resolve_safe_path(subpath)
            if not os.path.exists(target):
                return f"Error: Path '{subpath}' does not exist in workspace."
            if not os.path.isdir(target):
                return f"Error: Path '{subpath}' is a file, not a directory."

            entries = []
            for root, dirs, files in os.walk(target):
                rel_root = os.path.relpath(root, self.workspace_dir)
                prefix = "" if rel_root == "." else f"{rel_root}/"
                for d in sorted(dirs):
                    entries.append(f"📁 {prefix}{d}/")
                for f in sorted(files):
                    fp = os.path.join(root, f)
                    sz = os.path.getsize(fp)
                    entries.append(f"📄 {prefix}{f} ({sz} bytes)")

            display_path = subpath if subpath else "."
            if not entries:
                return f"[Workspace Directory '{display_path}'] (Empty directory)"

            header = f"[Workspace Directory '{display_path}'] ({len(entries)} items):"
            return header + "\n" + "\n".join(entries)
        except PermissionError as pe:
            return f"Security Error: {pe}"
        except Exception as e:
            return f"Error listing '{subpath}': {e}"


# Global default manager singleton
_DEFAULT_WORKSPACE_MGR: Optional[WorkspaceFileManager] = None


def get_workspace_file_manager() -> WorkspaceFileManager:
    global _DEFAULT_WORKSPACE_MGR
    if _DEFAULT_WORKSPACE_MGR is None:
        _DEFAULT_WORKSPACE_MGR = WorkspaceFileManager()
    return _DEFAULT_WORKSPACE_MGR


def read_workspace_file(file_path: str) -> str:
    """
    Lit le contenu textuel d'un fichier situé dans le répertoire de travail sécurisé (`work/`).
    Empêche tout accès hors de l'espace de travail autorisé.
    """
    return get_workspace_file_manager().read_file(file_path=file_path)


def write_workspace_file(file_path: str, content: str) -> str:
    """
    Écrit ou remplace le contenu textuel d'un fichier dans le répertoire de travail sécurisé (`work/`).
    Crée automatiquement les sous-dossiers nécessaires dans le répertoire de travail.
    """
    return get_workspace_file_manager().write_file(file_path=file_path, content=content, append=False)


def append_workspace_file(file_path: str, content: str) -> str:
    """
    Ajoute du contenu textuel à la fin d'un fichier dans le répertoire de travail sécurisé (`work/`).
    """
    return get_workspace_file_manager().write_file(file_path=file_path, content=content, append=True)


def list_workspace_files(subpath: str = "") -> str:
    """
    Liste les fichiers et répertoires présents dans le répertoire de travail sécurisé (`work/`).
    """
    return get_workspace_file_manager().list_files(subpath=subpath)


# Official Google ADK FunctionTools
workspace_read_file_tool = FunctionTool(func=read_workspace_file)
workspace_write_file_tool = FunctionTool(func=write_workspace_file)
workspace_append_file_tool = FunctionTool(func=append_workspace_file)
workspace_list_files_tool = FunctionTool(func=list_workspace_files)


def get_workspace_tools() -> List[FunctionTool]:
    """Returns the list of ADK FunctionTools for workspace filesystem interaction."""
    return [
        workspace_read_file_tool,
        workspace_write_file_tool,
        workspace_append_file_tool,
        workspace_list_files_tool,
    ]
