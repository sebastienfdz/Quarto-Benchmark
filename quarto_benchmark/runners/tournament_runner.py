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
from quarto_benchmark.runners.game_runner import GameRunner, GameSummary

logger = logging.getLogger("quarto_benchmark.tournament")


class MatchupResult(EloMatchupResult):
    games_per_side: int
    starter_wins: int
    follower_wins: int
    a_avg_move_ms: float
    b_avg_move_ms: float
    a_p95_move_ms: float
    b_p95_move_ms: float


class LeaderboardEntry(TypedDict):
    player: BaseModel
    wins: int
    draws: int
    losses: int
    total_games: int
    elo: float
    avg_move_ms: float
    median_move_ms: float
    p95_move_ms: float


class ChampionshipResult(TypedDict):
    tournament_seed: int
    leaderboard: list[LeaderboardEntry]
    matchups: list[MatchupResult]


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Compute the q-th percentile (0 <= q <= 100) via linear interpolation."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (q / 100.0) * (len(sorted_values) - 1)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = pos - low
    return sorted_values[low] + fraction * (sorted_values[high] - sorted_values[low])


def _compute_latency_stats(times_sec: Sequence[float]) -> tuple[float, float, float]:
    """
    Compute (avg_ms, median_ms, p95_ms) from move durations in seconds.

    Returns (0.0, 0.0, 0.0) if the sequence is empty.
    """
    if not times_sec:
        return (0.0, 0.0, 0.0)

    ms_values = sorted(t * 1000.0 for t in times_sec)
    avg_ms = sum(ms_values) / len(ms_values)
    median_ms = _percentile(ms_values, 50.0)
    p95_ms = _percentile(ms_values, 95.0)
    return (avg_ms, median_ms, p95_ms)


def _run_single_game_worker(args: tuple[BaseModel, BaseModel, int]) -> GameSummary:
    """
    Worker function executed by ProcessPoolExecutor in child processes.
    Takes a tuple (p0, p1, game_seed) and runs a single game.

    :return: GameSummary containing the game outcome and per-move latencies.
    """
    p0, p1, game_seed = args
    logging.getLogger("quarto_benchmark").setLevel(logging.WARNING)
    runner = GameRunner(p0, p1, game_seed)
    return runner.run()


class TournamentRunner:
    """Runner that schedules matches between different AIs and collects statistics."""

    def __init__(self, seed: int | None = None) -> None:
        self.seed: int = seed if seed is not None else random.Random().randrange(2**32)
        self._rng = random.Random(self.seed)

    def _record_game_outcome(
        self,
        results: MatchupResult,
        a_is_starter: bool,
        summary: GameSummary,
        a_move_times: list[float],
        b_move_times: list[float],
    ) -> None:
        """Record the outcome and per-move durations of a single game."""
        if summary.result == GameResult.DRAW:
            results["draws"] += 1
        elif summary.result == GameResult.PLAYER_1:
            results["starter_wins"] += 1
            if a_is_starter:
                results["a_wins"] += 1
            else:
                results["b_wins"] += 1
        elif summary.result == GameResult.PLAYER_2:
            results["follower_wins"] += 1
            if a_is_starter:
                results["b_wins"] += 1
            else:
                results["a_wins"] += 1

        if a_is_starter:
            a_move_times.extend(summary.p0_move_times)
            b_move_times.extend(summary.p1_move_times)
        else:
            a_move_times.extend(summary.p1_move_times)
            b_move_times.extend(summary.p0_move_times)

    def _run_parallel_tasks(
        self,
        executor: ProcessPoolExecutor,
        tasks: list[tuple[BaseModel, BaseModel, int, bool]],
        results: MatchupResult,
        a_move_times: list[float],
        b_move_times: list[float],
        pbar: tqdm,
    ) -> None:
        """Submits matchup tasks to a process pool and aggregates completed results."""
        future_to_starter = {
            executor.submit(_run_single_game_worker, (p0, p1, game_seed)): a_is_starter
            for p0, p1, game_seed, a_is_starter in tasks
        }

        for future in as_completed(future_to_starter):
            a_is_starter = future_to_starter[future]
            summary = future.result()
            self._record_game_outcome(results, a_is_starter, summary, a_move_times, b_move_times)
            pbar.update(1)

    def _execute_matchup(
        self,
        player_a: BaseModel,
        player_b: BaseModel,
        games_per_side: int,
        max_workers: int | None = None,
        parallel: bool = True,
        executor: ProcessPoolExecutor | None = None,
    ) -> tuple[MatchupResult, list[float], list[float]]:
        """
        Execute all games of a 1v1 matchup and collect raw per-move durations.

        :param player_a: First player model.
        :param player_b: Second player model.
        :param games_per_side: Number of games each player starts.
        :param max_workers: Maximum process pool workers (None for default CPU count).
        :param parallel: Whether to use multiprocessing.
        :param executor: Optional shared ProcessPoolExecutor to reuse across matchups.
        :return: Tuple of (MatchupResult, a_move_times_sec, b_move_times_sec).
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
            "a_avg_move_ms": 0.0,
            "b_avg_move_ms": 0.0,
            "a_p95_move_ms": 0.0,
            "b_p95_move_ms": 0.0,
        }
        a_move_times: list[float] = []
        b_move_times: list[float] = []

        desc = f"Matchup: {player_a.name} vs {player_b.name}"

        engine_logger = logging.getLogger("quarto_benchmark")
        original_level = engine_logger.level
        engine_logger.setLevel(logging.WARNING)

        try:
            with tqdm(total=len(tasks), desc=desc, unit="game") as pbar:
                if parallel:
                    if executor is not None:
                        self._run_parallel_tasks(
                            executor, tasks, results, a_move_times, b_move_times, pbar
                        )
                    else:
                        with ProcessPoolExecutor(max_workers=max_workers) as local_executor:
                            self._run_parallel_tasks(
                                local_executor, tasks, results, a_move_times, b_move_times, pbar
                            )
                else:
                    for p0, p1, game_seed, a_is_starter in tasks:
                        summary = _run_single_game_worker((p0, p1, game_seed))
                        self._record_game_outcome(
                            results, a_is_starter, summary, a_move_times, b_move_times
                        )
                        pbar.update(1)
        finally:
            engine_logger.setLevel(original_level)

        a_avg, _, a_p95 = _compute_latency_stats(a_move_times)
        b_avg, _, b_p95 = _compute_latency_stats(b_move_times)
        results["a_avg_move_ms"] = a_avg
        results["b_avg_move_ms"] = b_avg
        results["a_p95_move_ms"] = a_p95
        results["b_p95_move_ms"] = b_p95

        return results, a_move_times, b_move_times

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
        :return: Dict of results including per-move latency metrics.
        """
        results, _, _ = self._execute_matchup(
            player_a,
            player_b,
            games_per_side,
            max_workers=max_workers,
            parallel=parallel,
            executor=executor,
        )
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
                "avg_move_ms": 0.0,
                "median_move_ms": 0.0,
                "p95_move_ms": 0.0,
            }
            for p in players
        }
        move_times_by_player: dict[str, list[float]] = {p.name: [] for p in players}
        all_matchups: list[MatchupResult] = []

        pool_ctx: AbstractContextManager[ProcessPoolExecutor | None] = (
            ProcessPoolExecutor(max_workers=max_workers) if parallel else nullcontext()
        )
        with pool_ctx as executor:
            for p_a, p_b in itertools.combinations(players, 2):
                results, a_times, b_times = self._execute_matchup(
                    p_a,
                    p_b,
                    games_per_matchup,
                    max_workers=max_workers,
                    parallel=parallel,
                    executor=executor,
                )
                all_matchups.append(results)
                self._update_leaderboard_stats(leaderboard, p_a, p_b, results)
                move_times_by_player[p_a.name].extend(a_times)
                move_times_by_player[p_b.name].extend(b_times)

        for name, times in move_times_by_player.items():
            avg_ms, median_ms, p95_ms = _compute_latency_stats(times)
            leaderboard[name]["avg_move_ms"] = avg_ms
            leaderboard[name]["median_move_ms"] = median_ms
            leaderboard[name]["p95_move_ms"] = p95_ms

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
