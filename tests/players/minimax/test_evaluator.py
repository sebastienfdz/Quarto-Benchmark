import pytest

from quarto_benchmark.game.state import GameState
from quarto_benchmark.game.types import GameResult
from quarto_benchmark.players.ai.minimax.evaluator import WIN_SCORE, SimpleEvaluator


# Fixture Evaluator
@pytest.fixture
def new_game() -> GameState:
    """A fresh game in SELECTION phase, current player: PLAYER_1."""
    return GameState()


@pytest.fixture
def simple_evaluator() -> SimpleEvaluator:
    return SimpleEvaluator()


# SimpleEvaluator Tests
def test_simple_evaluator_empty_board(new_game: GameState, simple_evaluator: SimpleEvaluator):
    """An empty board has no threats: score must be exactly 0.0."""
    assert simple_evaluator.evaluate(new_game) == 0.0


def test_simple_evaluator_terminal_win_p1(new_game: GameState, simple_evaluator: SimpleEvaluator):
    """PLAYER_1 win should return +WIN_SCORE."""
    new_game.result = GameResult.PLAYER_1
    assert simple_evaluator.evaluate(new_game) == WIN_SCORE


def test_simple_evaluator_terminal_win_p2(new_game: GameState, simple_evaluator: SimpleEvaluator):
    """PLAYER_2 win should return -WIN_SCORE."""
    new_game.result = GameResult.PLAYER_2
    assert simple_evaluator.evaluate(new_game) == -WIN_SCORE


def test_simple_evaluator_terminal_draw(new_game: GameState, simple_evaluator: SimpleEvaluator):
    """A draw should return 0.0."""
    new_game.result = GameResult.DRAW
    assert simple_evaluator.evaluate(new_game) == 0.0


def test_simple_evaluator_threat_placement_p1(
    new_game: GameState, simple_evaluator: SimpleEvaluator
):
    """
    If there is a threat and PLAYER_1 is about to place, it benefits PLAYER_1 (positive).
    """
    new_game.select_piece(new_game.remaining_pieces[0])  # P1 selects
    new_game.place_piece(0, 0)  # P2 places
    new_game.select_piece(new_game.remaining_pieces[2])  # P2 selects
    new_game.place_piece(0, 1)  # P1 places
    new_game.select_piece(new_game.remaining_pieces[4])  # P1 selects
    new_game.place_piece(0, 2)  # P2 places
    new_game.select_piece(new_game.remaining_pieces[6])  # P2 selects, P1 to place

    score = simple_evaluator.evaluate(new_game)
    assert score > 0


def test_simple_evaluator_threat_placement_p2(
    new_game: GameState, simple_evaluator: SimpleEvaluator
):
    """
    If there is a threat and PLAYER_2 is about to place, it benefits PLAYER_2 (negative).
    """
    new_game.select_piece(new_game.remaining_pieces[0])  # P1 selects
    new_game.place_piece(0, 0)  # P2 places
    new_game.select_piece(new_game.remaining_pieces[2])  # P2 selects
    new_game.place_piece(0, 1)  # P1 places
    new_game.select_piece(new_game.remaining_pieces[4])  # P1 selects, P2 to place

    score = simple_evaluator.evaluate(new_game)
    assert score < 0


def test_simple_evaluator_threat_selection_p1(
    new_game: GameState, simple_evaluator: SimpleEvaluator
):
    """
    If there is a threat and PLAYER_1 is selecting, PLAYER_2 will place. Score should be negative.
    """
    new_game.select_piece(new_game.remaining_pieces[0])  # P1 selects
    new_game.place_piece(0, 0)  # P2 places
    new_game.select_piece(new_game.remaining_pieces[2])  # P2 selects
    new_game.place_piece(0, 1)  # P1 places, P1 to select

    score = simple_evaluator.evaluate(new_game)
    assert score < 0
