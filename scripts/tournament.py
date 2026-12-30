import logging
import sys
from collections.abc import Callable

from quarto_benchmark.players.registry import PRESETS, create_agent, create_preset
from quarto_benchmark.runners.exporter import ConsoleExporter
from quarto_benchmark.runners.tournament_runner import TournamentRunner

logger = logging.getLogger("quarto_benchmark.tournament")

TOURNAMENT_AGENTS: tuple[str, ...] = PRESETS["tournament"]

TOURNAMENT_MODES: dict[int, str] = {
    1: "1v1 Matchup",
    2: f"Championship ({' vs '.join(TOURNAMENT_AGENTS)})",
    3: "Exit",
}


def display_menu() -> None:
    """Display available tournament modes."""
    logger.info("=== Quarto Tournament CLI ===")
    logger.info("Select a mode:")
    for key, label in TOURNAMENT_MODES.items():
        logger.info(f"{key}. {label}")


def _prompt_settings() -> tuple[int, bool]:
    """Prompt the user for games per side and parallel processing."""
    try:
        games = int(input("Games per matchup side (default: 10): ").strip() or "10")
        use_parallel = input("Use parallel processing? (Y/n): ").strip().lower() != "n"
    except ValueError:
        logger.error("Invalid input. Exiting.")
        sys.exit(1)
    return games, use_parallel


def _run_matchup() -> None:
    """Run a 1v1 matchup between two chosen agents."""
    logger.info("\nAvailable agents:")
    for i, name in enumerate(TOURNAMENT_AGENTS, start=1):
        logger.info(f"  {i}. {name}")

    try:
        choice_a = int(input("Select agent 1 (number): ").strip())
        choice_b = int(input("Select agent 2 (number): ").strip())
    except ValueError:
        logger.error("Invalid selection. Exiting.")
        sys.exit(1)

    if not (1 <= choice_a <= len(TOURNAMENT_AGENTS) and 1 <= choice_b <= len(TOURNAMENT_AGENTS)):
        logger.error(
            "Invalid selection. Please choose a number between 1 and "
            f"{len(TOURNAMENT_AGENTS)}. Exiting."
        )
        sys.exit(1)

    player_a = create_agent(TOURNAMENT_AGENTS[choice_a - 1])
    player_b = create_agent(TOURNAMENT_AGENTS[choice_b - 1])

    games, use_parallel = _prompt_settings()
    runner = TournamentRunner()

    logger.info(f"\nStarting 1v1: {player_a.name} vs {player_b.name}...")
    result = runner.run_matchup(player_a, player_b, games, parallel=use_parallel)
    ConsoleExporter.print_matchup_report(result, seed=runner.seed)


def _run_championship() -> None:
    """Run a round-robin championship across all registered tournament agents."""
    games, use_parallel = _prompt_settings()

    players = create_preset("tournament")
    runner = TournamentRunner()

    logger.info("\nStarting Championship...")
    results = runner.run_championship(players, games, parallel=use_parallel)
    ConsoleExporter.print_championship_report(
        results["leaderboard"], seed=results["tournament_seed"]
    )


def _run_exit() -> None:
    """Exit the tournament CLI."""
    logger.info("Exiting.")
    sys.exit(0)


HANDLERS: dict[int, Callable[[], None]] = {
    1: _run_matchup,
    2: _run_championship,
    3: _run_exit,
}


def main() -> None:
    """CLI entry point for the Quarto tournament runner."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    display_menu()

    try:
        try:
            choice = int(input("Enter choice: ").strip())
            if choice not in HANDLERS:
                raise ValueError
        except ValueError:
            logger.error("Invalid choice. Exiting.")
            sys.exit(1)

        HANDLERS[choice]()
    except (KeyboardInterrupt, EOFError):
        logger.info("\nExiting.")
        sys.exit(0)


if __name__ == "__main__":
    main()
