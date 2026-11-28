import pytest

from quarto_benchmark.players.base import BaseModel
from quarto_benchmark.players.registry import AGENT_FACTORIES, PRESETS, create_agent, create_preset


@pytest.mark.parametrize("agent_name", list(AGENT_FACTORIES))
def test_create_agent_valid(agent_name: str) -> None:
    """Every registered agent factory should return a fresh BaseModel with the expected name."""
    agent_a = create_agent(agent_name)
    agent_b = create_agent(agent_name)

    assert isinstance(agent_a, BaseModel)
    assert agent_a.name == agent_name
    assert agent_a is not agent_b


def test_create_agent_unknown_raises() -> None:
    """Requesting an unregistered agent name must raise KeyError."""
    with pytest.raises(KeyError, match="Unknown agent"):
        create_agent("NonExistentAI")


@pytest.mark.parametrize("preset_name", list(PRESETS))
def test_create_preset_valid(preset_name: str) -> None:
    """Every preset should instantiate all expected agents in order."""
    agents = create_preset(preset_name)

    assert [agent.name for agent in agents] == list(PRESETS[preset_name])


def test_create_preset_unknown_raises() -> None:
    """Requesting an unknown preset name must raise KeyError."""
    with pytest.raises(KeyError, match="Unknown preset"):
        create_preset("unknown")
