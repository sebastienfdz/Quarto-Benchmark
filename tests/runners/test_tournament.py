import pytest

from quarto_benchmark.players.ai.random_ai import RandomAI
from quarto_benchmark.runners.tournament_runner import (
    TournamentRunner,
    _compute_latency_stats,
)


@pytest.fixture
def runner() -> TournamentRunner:
    """Fixture for TournamentRunner instance."""
    return TournamentRunner(seed=42)


@pytest.fixture
def player_a() -> RandomAI:
    """Fixture for first RandomAI player."""
    return RandomAI("AI-A")


@pytest.fixture
def player_b() -> RandomAI:
    """Fixture for second RandomAI player."""
    return RandomAI("AI-B")


@pytest.mark.parametrize("parallel", [True, False])
def test_run_matchup_success(
    runner: TournamentRunner, player_a: RandomAI, player_b: RandomAI, parallel: bool
) -> None:
    """Verify that a matchup runs the correct number of games and aggregates stats."""
    games_per_side = 2
    results = runner.run_matchup(player_a, player_b, games_per_side, parallel=parallel)

    assert results["player_a_name"] == "AI-A"
    assert results["player_b_name"] == "AI-B"
    assert results["games_per_side"] == games_per_side
    assert results["total_games"] == games_per_side * 2

    total_outcomes = results["a_wins"] + results["b_wins"] + results["draws"]
    assert total_outcomes == results["total_games"]

    total_bias_outcomes = results["starter_wins"] + results["follower_wins"] + results["draws"]
    assert total_bias_outcomes == results["total_games"]

    assert results["a_avg_move_ms"] >= 0.0
    assert results["b_avg_move_ms"] >= 0.0
    assert results["a_p95_move_ms"] >= 0.0
    assert results["b_p95_move_ms"] >= 0.0


def test_run_matchup_self_play(runner: TournamentRunner, player_a: RandomAI) -> None:
    """A self-play matchup (same player name on both sides) must track wins accurately."""
    results = runner.run_matchup(player_a, player_a, games_per_side=2, parallel=False)

    assert results["total_games"] == 4
    assert results["a_wins"] + results["b_wins"] + results["draws"] == 4
    assert results["starter_wins"] + results["follower_wins"] + results["draws"] == 4


def test_run_matchup_invalid_inputs(
    runner: TournamentRunner, player_a: RandomAI, player_b: RandomAI
) -> None:
    """Verify that invalid games_per_side input raises a ValueError."""
    with pytest.raises(ValueError, match="games_per_side must be at least 1"):
        runner.run_matchup(player_a, player_b, 0)


@pytest.mark.parametrize("parallel", [True, False])
def test_run_championship_success(
    runner: TournamentRunner, player_a: RandomAI, player_b: RandomAI, parallel: bool
) -> None:
    """Verify that a championship runs matches between all pairs and sorts the leaderboard."""
    player_c = RandomAI("AI-3")
    players = [player_a, player_b, player_c]
    games_per_matchup = 3

    results = runner.run_championship(players, games_per_matchup, parallel=parallel)
    leaderboard = results["leaderboard"]

    assert len(leaderboard) == 3
    for entry in leaderboard:
        assert entry["total_games"] == 12
        assert entry["avg_move_ms"] >= 0.0
        assert entry["median_move_ms"] >= 0.0
        assert entry["p95_move_ms"] >= entry["median_move_ms"]

    for i in range(len(leaderboard) - 1):
        current_entry, next_entry = leaderboard[i], leaderboard[i + 1]

        assert current_entry["elo"] >= next_entry["elo"]
        if current_entry["elo"] == next_entry["elo"]:
            assert current_entry["wins"] >= next_entry["wins"]


def test_run_championship_invalid_inputs(runner: TournamentRunner, player_a: RandomAI) -> None:
    """Verify that championship with less than 2 players raises a ValueError."""
    with pytest.raises(ValueError, match="Championship requires at least 2 players"):
        runner.run_championship([player_a], 1)


def test_run_championship_duplicate_names_raises(runner: TournamentRunner) -> None:
    """Verify that duplicate player names in a championship raise a ValueError."""
    players = [RandomAI("SameAI"), RandomAI("SameAI")]
    with pytest.raises(ValueError, match="unique names"):
        runner.run_championship(players, 1)


def test_championship_is_reproducible_with_set_seeds(
    player_a: RandomAI, player_b: RandomAI
) -> None:
    """
    Verify that a championship with the same seed produces identical game outcomes and Elo
    ratings with and without multiprocessing.
    """
    runner_1 = TournamentRunner(seed=42)
    runner_2 = TournamentRunner(seed=42)

    player_c = RandomAI("AI-3")
    players = [player_a, player_b, player_c]
    games_per_matchup = 5

    results_1 = runner_1.run_championship(players, games_per_matchup, parallel=True)
    results_2 = runner_2.run_championship(players, games_per_matchup, parallel=False)

    assert results_1["tournament_seed"] == results_2["tournament_seed"]
    assert [
        (m["a_wins"], m["b_wins"], m["draws"], m["starter_wins"], m["follower_wins"])
        for m in results_1["matchups"]
    ] == [
        (m["a_wins"], m["b_wins"], m["draws"], m["starter_wins"], m["follower_wins"])
        for m in results_2["matchups"]
    ]
    assert [
        (e["player"].name, e["wins"], e["draws"], e["losses"], e["elo"])
        for e in results_1["leaderboard"]
    ] == [
        (e["player"].name, e["wins"], e["draws"], e["losses"], e["elo"])
        for e in results_2["leaderboard"]
    ]


def test_championship_is_random_with_different_seeds(
    player_a: RandomAI, player_b: RandomAI
) -> None:
    """Verify that a championship with different seeds produces different game outcomes."""
    runner_1 = TournamentRunner(seed=42)
    runner_2 = TournamentRunner(seed=1)

    player_c = RandomAI("AI-3")
    players = [player_a, player_b, player_c]
    games_per_matchup = 5

    results_1 = runner_1.run_championship(players, games_per_matchup, parallel=True)
    results_2 = runner_2.run_championship(players, games_per_matchup, parallel=True)

    outcomes_1 = [(m["a_wins"], m["b_wins"], m["draws"]) for m in results_1["matchups"]]
    outcomes_2 = [(m["a_wins"], m["b_wins"], m["draws"]) for m in results_2["matchups"]]
    assert outcomes_1 != outcomes_2


def test_tournament_runner_accepts_seed_0() -> None:
    """Passing seed=0 must preserve 0 instead of falling back to a random seed."""
    assert TournamentRunner(seed=0).seed == 0


def test_compute_latency_stats_empty() -> None:
    """An empty list of durations should return zeros."""
    assert _compute_latency_stats([]) == (0.0, 0.0, 0.0)


def test_compute_latency_stats_single_value() -> None:
    """A single duration should equal avg, median, and p95 in milliseconds."""
    assert _compute_latency_stats([0.005]) == pytest.approx((5.0, 5.0, 5.0))


def test_compute_latency_stats_distribution() -> None:
    """Verify avg, median, and p95 conversion to ms on a known distribution."""
    # 0ms, 1ms, ..., 100ms (101 samples -> exact median = 50.0ms, exact p95 = 95.0ms)
    durations_sec = [i / 1000.0 for i in range(101)]
    avg_ms, median_ms, p95_ms = _compute_latency_stats(durations_sec)

    assert avg_ms == pytest.approx(50.0)
    assert median_ms == pytest.approx(50.0)
    assert p95_ms == pytest.approx(95.0)
