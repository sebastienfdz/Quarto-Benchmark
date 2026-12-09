import itertools
import logging
import random
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import AbstractContextManager, nullcontext
from typing import TypedDict

from tqdm import tqdm

from quarto_benchmark.game.types import GameResult
from quarto_benchmark.players.base import BaseModel
from quarto_benchmark.runners.elo import EloMatchupResult, EloSystem
from quarto_benchmark.runners.game_runner import GameRunner

logger = logging.getLogger("quarto_benchmark.tournament")


class MatchupResult(EloMatchupResult):
    games_per_side: int
    starter_wins: int
    follower_wins: int


class LeaderboardEntry(TypedDict):
    player: BaseModel
    wins: int
    draws: int
    losses: int
    total_games: int
    elo: float


class ChampionshipResult(TypedDict):
    tournament_seed: int
    leaderboard: list[LeaderboardEntry]
    matchups: list[MatchupResult]


def _run_single_game_worker(args: tuple[BaseModel, BaseModel, int]) -> tuple[bool, bool, bool]:
    """
    Worker function executed by ProcessPoolExecutor in child processes.
    Takes a tuple (p0, p1, game_seed) and runs a single game.

    :return: Tuple of (is_p0_win, is_p1_win, is_draw).
    """
    p0, p1, game_seed = args
    logging.getLogger("quarto_benchmark").setLevel(logging.WARNING)
    runner = GameRunner(p0, p1, game_seed)
    runner.run()
    res = runner.game.result
    return (
        res == GameResult.PLAYER_1,
        res == GameResult.PLAYER_2,
        res == GameResult.DRAW,
    )


class TournamentRunner:
    """Runner that schedules matches between different AIs and collects statistics."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed: int = seed if seed is not None else random.Random().randrange(2**32)
        self._rng = random.Random(self.seed)

    def _record_game_outcome(
        self,
        results: MatchupResult,
        a_is_starter: bool,
        is_p0_win: bool,
        is_p1_win: bool,
        is_draw: bool,
    ) -> None:
        """Helper to record the outcome of a single game in results dictionary."""
        if is_draw:
            results["draws"] += 1
        elif is_p0_win:
            results["starter_wins"] += 1
            if a_is_starter:
                results["a_wins"] += 1
            else:
                results["b_wins"] += 1
        elif is_p1_win:
            results["follower_wins"] += 1
            if a_is_starter:
                results["b_wins"] += 1
            else:
                results["a_wins"] += 1

    def _run_parallel_tasks(
        self,
        executor: ProcessPoolExecutor,
        tasks: list[tuple[BaseModel, BaseModel, int, bool]],
        results: MatchupResult,
        pbar: tqdm,
    ) -> None:
        """Submits matchup tasks to a process pool and aggregates completed results."""
        future_to_starter = {
            executor.submit(_run_single_game_worker, (p0, p1, game_seed)): a_is_starter
            for p0, p1, game_seed, a_is_starter in tasks
        }

        for future in as_completed(future_to_starter):
            a_is_starter = future_to_starter[future]
            is_p0_win, is_p1_win, is_draw = future.result()
            self._record_game_outcome(results, a_is_starter, is_p0_win, is_p1_win, is_draw)
            pbar.update(1)

    def run_matchup(
        self,
        player_a: BaseModel,
        player_b: BaseModel,
        games_per_side: int,
        max_workers: int | None = None,
        parallel: bool = True,
        executor: ProcessPoolExecutor | None = None,
    ) -> MatchupResult:
        """
        Runs a series of games between two players.
        Each player gets to start (Player 1) exactly games_per_side times.

        :param player_a: First player model.
        :param player_b: Second player model.
        :param games_per_side: Number of games each player starts.
        :param max_workers: Maximum process pool workers (None for default CPU count).
        :param parallel: Whether to use multiprocessing.
        :param executor: Optional shared ProcessPoolExecutor to reuse across matchups.
        :return: Dict of results.
        """
        if games_per_side <= 0:
            raise ValueError("games_per_side must be at least 1.")

        tasks: list[tuple[BaseModel, BaseModel, int, bool]] = [
            (player_a, player_b, self._rng.randrange(2**32), True) for _ in range(games_per_side)
        ] + [(player_b, player_a, self._rng.randrange(2**32), False) for _ in range(games_per_side)]

        results: MatchupResult = {
            "player_a_name": player_a.name,
            "player_b_name": player_b.name,
            "games_per_side": games_per_side,
            "total_games": len(tasks),
            "a_wins": 0,
            "b_wins": 0,
            "draws": 0,
            "starter_wins": 0,
            "follower_wins": 0,
        }

        desc = f"Matchup: {player_a.name} vs {player_b.name}"

        engine_logger = logging.getLogger("quarto_benchmark")
        original_level = engine_logger.level
        engine_logger.setLevel(logging.WARNING)

        try:
            with tqdm(total=len(tasks), desc=desc, unit="game") as pbar:
                if parallel:
                    if executor is not None:
                        self._run_parallel_tasks(executor, tasks, results, pbar)
                    else:
                        with ProcessPoolExecutor(max_workers=max_workers) as local_executor:
                            self._run_parallel_tasks(local_executor, tasks, results, pbar)
                else:
                    for p0, p1, game_seed, a_is_starter in tasks:
                        is_p0_win, is_p1_win, is_draw = _run_single_game_worker((p0, p1, game_seed))
                        self._record_game_outcome(
                            results, a_is_starter, is_p0_win, is_p1_win, is_draw
                        )
                        pbar.update(1)
        finally:
            engine_logger.setLevel(original_level)

        return results

    def _update_leaderboard_stats(
        self,
        leaderboard: dict[str, LeaderboardEntry],
        player_a: BaseModel,
        player_b: BaseModel,
        results: MatchupResult,
    ) -> None:
        """Helper to update championship stats for a pair of players after a matchup."""
        a_name, b_name = player_a.name, player_b.name
        wins_a = results["a_wins"]
        wins_b = results["b_wins"]
        draws = results["draws"]
        total = results["total_games"]

        leaderboard[a_name]["wins"] += wins_a
        leaderboard[a_name]["draws"] += draws
        leaderboard[a_name]["losses"] += wins_b
        leaderboard[a_name]["total_games"] += total

        leaderboard[b_name]["wins"] += wins_b
        leaderboard[b_name]["draws"] += draws
        leaderboard[b_name]["losses"] += wins_a
        leaderboard[b_name]["total_games"] += total

    def run_championship(
        self,
        players: Sequence[BaseModel],
        games_per_matchup: int,
        max_workers: int | None = None,
        parallel: bool = True,
    ) -> ChampionshipResult:
        """
        Runs a round-robin tournament where every player plays every other player once.
        Each pair matchup runs games_per_matchup per side.

        :param players: List of AI players.
        :param games_per_matchup: Games per side for each unique player pair.
        :param max_workers: Maximum process pool workers.
        :param parallel: Whether to use multiprocessing.
        :return: Sorted leaderboard list and matchups.
        """
        if len(players) < 2:
            raise ValueError("Championship requires at least 2 players.")

        player_names = [p.name for p in players]
        if len(player_names) != len(set(player_names)):
            raise ValueError("All players in a championship must have unique names.")

        leaderboard: dict[str, LeaderboardEntry] = {
            p.name: {
                "player": p,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "total_games": 0,
                "elo": EloSystem.INITIAL_RATING,
            }
            for p in players
        }

        all_matchups: list[MatchupResult] = []

        pool_ctx: AbstractContextManager[ProcessPoolExecutor | None] = (
            ProcessPoolExecutor(max_workers=max_workers) if parallel else nullcontext()
        )
        with pool_ctx as executor:
            for p_a, p_b in itertools.combinations(players, 2):
                results = self.run_matchup(
                    p_a,
                    p_b,
                    games_per_matchup,
                    max_workers=max_workers,
                    parallel=parallel,
                    executor=executor,
                )
                all_matchups.append(results)
                self._update_leaderboard_stats(leaderboard, p_a, p_b, results)

        # Batch Elo calculation across all completed matchups
        ratings = EloSystem.calculate_ratings(all_matchups)
        for name, elo in ratings.items():
            leaderboard[name]["elo"] = elo

        sorted_leaderboard = sorted(
            leaderboard.values(), key=lambda x: (x["elo"], x["wins"]), reverse=True
        )
        return {
            "tournament_seed": self.seed,
            "leaderboard": sorted_leaderboard,
            "matchups": all_matchups,
        }
