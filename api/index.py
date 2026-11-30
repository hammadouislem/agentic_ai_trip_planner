"""Vercel serverless entry point: the FastAPI app in CPU-only, offline-model mode.

Vercel functions have no GPU and a 250 MB bundle limit, so torch / transformers / chromadb are not installed.
The agent then falls back on its own: rule-based extraction, heuristic ranking, lexical RAG, direct tool calls.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("LLM_BACKEND", "rule")  # no Qwen on Vercel
os.environ.setdefault("USE_MCP", "0")         # call tools directly (no in-memory MCP server per request)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import app  # noqa: E402  (path and env must be set first)

__all__ = ["app"]
