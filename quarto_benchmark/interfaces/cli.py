import logging
import sys
from collections.abc import Callable

from quarto_benchmark.players.base import BaseModel
from quarto_benchmark.players.human import HumanPlayer
from quarto_benchmark.players.registry import create_agent
from quarto_benchmark.runners.game_runner import GameRunner

logger = logging.getLogger("quarto_benchmark.cli")

ModeFactory = Callable[[], tuple[BaseModel, BaseModel]]

GAME_MODES: dict[int, tuple[str, ModeFactory]] = {
    1: ("Human vs Human", lambda: (HumanPlayer("Human 1"), HumanPlayer("Human 2"))),
    2: ("Human vs RandomAI", lambda: (HumanPlayer("Human"), create_agent("RandomAI"))),
    3: ("Human vs MCTS", lambda: (HumanPlayer("Human"), create_agent("MCTS-1000"))),
    4: ("Human vs Minimax", lambda: (HumanPlayer("Human"), create_agent("Minimax-d3-AB"))),
    5: ("RandomAI vs MCTS", lambda: (create_agent("RandomAI"), create_agent("MCTS-1000"))),
    6: ("RandomAI vs Minimax", lambda: (create_agent("RandomAI"), create_agent("Minimax-d3-AB"))),
    7: ("MCTS-100 vs MCTS-1000", lambda: (create_agent("MCTS-100"), create_agent("MCTS-1000"))),
    8: ("MCTS vs Minimax", lambda: (create_agent("MCTS-1000"), create_agent("Minimax-d3-AB"))),
    9: (
        "Minimax-d2 vs Minimax-d3",
        lambda: (create_agent("Minimax-d2-AB"), create_agent("Minimax-d3-AB")),
    ),
}


def display_menu() -> None:
    """Display available game modes."""
    logger.info("=== Quarto CLI ===")
    logger.info("Select a game mode:")
    for key, (label, _) in GAME_MODES.items():
        logger.info(f"{key}. {label}")


def main() -> None:
    """CLI entry point for Quarto."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    display_menu()

    try:
        try:
            choice = int(input("Enter your choice: ").strip())
            label, player_factory = GAME_MODES[choice]
        except (ValueError, KeyError):
            logger.error("Invalid choice. Exiting.")
            sys.exit(1)

        logger.info(f"Starting game: {label}\n")
        runner = GameRunner(*player_factory())
        runner.run()
    except (KeyboardInterrupt, EOFError):
        logger.info("\nExiting.")
        sys.exit(0)


if __name__ == "__main__":
    main()
