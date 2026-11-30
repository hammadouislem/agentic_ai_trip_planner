"""MCP server exposing get_weather, get_distance and get_attraction (run: python -m agent.mcp_server)."""
from fastmcp import FastMCP

from agent import tools

mcp = FastMCP("algeria-travel-tools")


@mcp.tool()
def get_weather(city: str, date: str) -> dict:
    """Daily weather forecast (max temperature, precipitation, rain flag) for a city on YYYY-MM-DD."""
    return tools.get_weather(city, date)


@mcp.tool()
def get_distance(place_a: str, place_b: str) -> dict:
    """Distance in km and travel time in hours between two attraction ids or city names."""
    return tools.get_distance(place_a, place_b)


@mcp.tool()
def get_attraction(id: str) -> dict:
    """Catalog record of an Algerian attraction: city, category, price_dzd, opening_hours, duration."""
    return tools.get_attraction(id)


if __name__ == "__main__":
    mcp.run()  # stdio transport, usable from Claude Desktop / MCP Inspector / any MCP client
