#!/usr/bin/env python3
"""
Root Executable Entrypoint for Official Google ADK A2A (Agent-to-Agent) Server.
"""

import os
import sys

# Auto re-exec inside local .venv if not already active
venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
if os.path.exists(venv_python) and os.path.abspath(sys.executable) != os.path.abspath(venv_python):
    os.execv(venv_python, [venv_python] + sys.argv)

from local_llm_adk.a2a.server import main

if __name__ == "__main__":
    main()
