"""Calls MCP tools from the agent (in-memory FastMCP client), with a direct-call fallback and a call log."""
import asyncio
import concurrent.futures
import json

from agent import tools
from config import USE_MCP

TOOL_NAMES = ["get_weather", "get_distance", "get_attraction"]


async def _call_async(name, args):
    """Open an in-memory MCP session with the server and call one tool."""
    from fastmcp import Client
    from agent.mcp_server import mcp
    async with Client(mcp) as client:
        result = await client.call_tool(name, args)
    content = getattr(result, "content", result)
    return json.loads(content[0].text)


def _run(coro):
    """Run a coroutine even if an event loop is already running (Jupyter / Colab)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def call_tool(name, args, log=None):
    """Execute a tool by name; invalid names/arguments return an error dict and are logged as invalid."""
    entry = {"tool": name, "args": args, "valid": False}
    if name not in TOOL_NAMES or not isinstance(args, dict):
        result = {"error": f"unknown tool '{name}' or bad arguments; tools are {TOOL_NAMES}"}
    else:
        try:
            result = _run(_call_async(name, args)) if USE_MCP else getattr(tools, name)(**args)
            entry["valid"] = "unknown" not in str(result.get("error", ""))  # hallucinated id/city = invalid
        except Exception as e:  # wrong argument names or MCP failure
            result = {"error": f"{type(e).__name__}: {e}"}
    entry["result"] = result
    if log is not None:
        log.append(entry)
    return result
