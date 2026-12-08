"""HR Compass — entry point: one command for everything.

    python main.py                                     the final agent (= agentic chat), on the data already prepared
    python main.py --employee CR-001                   ... for another demo employee (UA-001, US-001, CR-001)
    python main.py "How many vacation days do I get?"  one question to the agent
    python main.py chat                                the classic RAG chat (one search, an answer with citations)
    python main.py run                                 the full RAG pipeline: documents -> chunks -> index -> RAG chat
    python main.py run --check                         + lint the testset and gate the search quality first
    python main.py ingest | index | search | eval      a single step (hr-compass <command>)
    python main.py agents ask | eval | lint            the HR agents with tools
    python main.py mcp serve | tools | ask | eval      the HR Compass MCP server and its host
    python main.py agentic chat | eval | lint          agentic RAG with memory

The chat reads the chunks the pipeline wrote (data/data_clean) and the cached vectors, so it starts in seconds.

If the current Python has no project dependencies (e.g. the system Python in a fresh shell) but `.venv` exists,
the script re-runs itself with the `.venv` Python, so `python main.py` works without activating the environment.
"""

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
COMMANDS = {"run", "ingest", "index", "search", "chat", "eval", "agents", "mcp", "agentic", "-h", "--help"}
SETUP_HINT = """Dependencies are not installed. Run once:
  python -m venv .venv
  .venv\\Scripts\\pip install -r requirements.txt      (Linux/macOS: .venv/bin/pip install -r requirements.txt)
  copy .env.example .env                              (then put OPENROUTER_API_KEY into .env)
and then again: python main.py"""


def _dependencies_missing() -> bool:
    return any(find_spec(name) is None for name in ("dotenv", "httpx", "pydantic", "qdrant_client", "mcp_types"))


def _run_in_venv() -> int:
    if not VENV_PYTHON.is_file() or Path(sys.executable).resolve() == VENV_PYTHON.resolve():
        print(SETUP_HINT, file=sys.stderr)
        return 2
    try:
        return subprocess.call([str(VENV_PYTHON), str(ROOT / "main.py"), *sys.argv[1:]])
    except KeyboardInterrupt:  # Ctrl+C reaches the child too; it handles it, we just exit quietly
        return 130


def cli_args(argv: list[str]) -> list[str]:
    """`main.py [question] [options]` is `hr-compass agentic chat ...`: the final agent, the same as `make run`.
    A command name (`main.py chat` for the RAG chat, `main.py run` for the full pipeline ...) passes through."""
    return argv if argv and argv[0] in COMMANDS else ["agentic", "chat", *argv]


if __name__ == "__main__":
    if _dependencies_missing():
        sys.exit(_run_in_venv())

    from hr_compass.cli.main import main

    sys.exit(main(cli_args(sys.argv[1:])))
