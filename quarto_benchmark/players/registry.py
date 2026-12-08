from collections.abc import Callable

from quarto_benchmark.players.ai.mcts import MCTS
from quarto_benchmark.players.ai.minimax.evaluator import SimpleEvaluator
from quarto_benchmark.players.ai.minimax.minimax import Minimax
from quarto_benchmark.players.ai.random_ai import RandomAI
from quarto_benchmark.players.base import BaseModel

AgentFactory = Callable[[], BaseModel]

AGENT_FACTORIES: dict[str, AgentFactory] = {
    "RandomAI": lambda: RandomAI("RandomAI"),
    "MCTS-100": lambda: MCTS(simulations=100, name="MCTS-100"),
    "MCTS-1000": lambda: MCTS(simulations=1_000, name="MCTS-1000"),
    "MCTS-10000": lambda: MCTS(simulations=10_000, name="MCTS-10000"),
    "Minimax-d2": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=2, use_alpha_beta=False, name="Minimax-d2"
    ),
    "Minimax-d2-AB": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=2, use_alpha_beta=True, name="Minimax-d2-AB"
    ),
    "Minimax-d3": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=3, use_alpha_beta=False, name="Minimax-d3"
    ),
    "Minimax-d3-AB": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=3, use_alpha_beta=True, name="Minimax-d3-AB"
    ),
    "Minimax-d4": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=4, use_alpha_beta=False, name="Minimax-d4"
    ),
    "Minimax-d4-AB": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=4, use_alpha_beta=True, name="Minimax-d4-AB"
    ),
    "Minimax-d5-AB": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=5, use_alpha_beta=True, name="Minimax-d5-AB"
    ),
    "Minimax-d6-AB": lambda: Minimax(
        evaluator=SimpleEvaluator(), depth=6, use_alpha_beta=True, name="Minimax-d6-AB"
    ),
}

PRESETS: dict[str, tuple[str, ...]] = {
    "tournament": (
        "RandomAI",
        "MCTS-100",
        "MCTS-1000",
        "Minimax-d2-AB",
        "Minimax-d3-AB",
        "Minimax-d4-AB",
    ),
    "benchmark-quick": (
        "RandomAI",
        "MCTS-100",
        "MCTS-1000",
        "Minimax-d2-AB",
        "Minimax-d3-AB",
        "Minimax-d4-AB",
        "Minimax-d5-AB",
    ),
    "benchmark-full": (
        "RandomAI",
        "MCTS-100",
        "MCTS-1000",
        "MCTS-10000",
        "Minimax-d3-AB",
        "Minimax-d4-AB",
        "Minimax-d5-AB",
        "Minimax-d6-AB",
    ),
}


def create_agent(name: str) -> BaseModel:
    """Instantiate a registered AI agent by name."""
    if name not in AGENT_FACTORIES:
        available = ", ".join(AGENT_FACTORIES)
        raise KeyError(f"Unknown agent '{name}'. Available agents: {available}")
    return AGENT_FACTORIES[name]()


def create_preset(preset: str) -> list[BaseModel]:
    """
    Instantiate fresh agent instances for a named preset.
    Available presets: 'tournament', 'benchmark-quick', 'benchmark-full'.
    """
    if preset not in PRESETS:
        available = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset '{preset}'. Available presets: {available}")
    return [create_agent(name) for name in PRESETS[preset]]
