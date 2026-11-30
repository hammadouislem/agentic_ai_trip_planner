"""Test setup: offline backend, direct tool calls, and no network (weather is stubbed)."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "rule"
os.environ["USE_MCP"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Stub Open-Meteo: dry weather unless a test overrides tools.get_weather."""
    from agent import tools
    monkeypatch.setattr(tools, "get_weather",
                        lambda city, date: {"city": city, "date": date, "rain": False, "precip_mm": 0.0})


@pytest.fixture
def prefs():
    """A typical 2-day solo history trip to Batna."""
    return {"destination": "Batna", "days": 2, "budget_dzd": 30000, "interests": ["history"], "group": "solo"}
