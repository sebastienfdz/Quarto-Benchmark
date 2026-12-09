import pytest

from quarto_benchmark.game.piece import Piece
from quarto_benchmark.game.state import GameState
from quarto_benchmark.players.ai.random_ai import RandomAI


@pytest.fixture
def new_game() -> GameState:
    """Create a new game of Quarto."""
    game = GameState()
    return game


@pytest.fixture
def winning_game() -> GameState:
    """
    Create a new game of Quarto with a winning move.
    Adding the piece (0, 0, 0, 0) in the square (0, 0) is winning.
    """
    game = GameState()
    pieces = game.get_remaining_pieces()

    for x in range(1, 4):
        game.select_piece(pieces[x])
        game.place_piece(x, 0)

    assert game.result is None
    return game


def test_choose_piece_valid(new_game: GameState):
    """Return a piece that is still available in the game state."""
    player = RandomAI()
    piece = player.choose_piece(new_game)
    assert piece in new_game.get_remaining_pieces()


def test_choose_position_valid(new_game: GameState):
    """Return a valid and currently available board position."""
    player = RandomAI()
    piece = new_game.get_remaining_pieces()[0]
    new_game.select_piece(piece)
    x, y = player.choose_position(new_game, piece)
    assert (x, y) in new_game.board.get_available_positions()


def test_choose_position_winning(winning_game: GameState):
    """Select the winning move when one is immediately available."""
    player = RandomAI()
    piece = winning_game.get_remaining_pieces()[0]
    winning_game.select_piece(piece)

    x, y = player.choose_position(winning_game, piece)
    assert (x, y) == (0, 0)

    winning_game.place_piece(x, y)
    assert winning_game.result is not None
    assert winning_game.board.check_victory()


def test_is_winning_move_false(new_game: GameState):
    """Return False when placing the piece doesn't results in a victory."""
    player = RandomAI()
    piece = Piece(0, 0, 0, 0)
    is_winning = player._is_winning_move(new_game.board, 0, 0, piece)
    assert not is_winning


def test_is_winning_move_true(winning_game: GameState):
    """Return True when placing the piece results in a victory."""
    player = RandomAI()
    piece = Piece(0, 0, 0, 0)
    is_winning = player._is_winning_move(winning_game.board, 0, 0, piece)
    assert is_winning


def test_is_winning_move_unavailable(winning_game: GameState):
    """Return False when placing the piece is not possible."""
    player = RandomAI()
    piece = Piece(0, 0, 0, 0)
    is_winning = player._is_winning_move(winning_game.board, 1, 0, piece)
    assert not is_winning


def test_is_winning_move_not_modify_board(new_game: GameState):
    """Ensure the board state remains unchanged after simulating a move."""
    board_before = str(new_game.board)
    available_before = new_game.board.get_available_positions()
    player = RandomAI()
    piece = Piece(0, 0, 0, 0)

    is_winning = player._is_winning_move(new_game.board, 0, 0, piece)

    assert not is_winning
    assert str(new_game.board) == board_before
    assert new_game.board.get_available_positions() == available_before


def test_randomai_is_reproducible_with_set_seeds(new_game: GameState):
    """Setting the same seed for two RandomAI instances should make the actions reproducible."""
    random_1 = RandomAI(seed=42)
    random_2 = RandomAI(seed=42)

    piece_player_1 = random_1.choose_piece(new_game)
    piece_player_2 = random_2.choose_piece(new_game)
    assert piece_player_1 == piece_player_2

    new_game.select_piece(piece_player_1)

    position_player_1 = random_1.choose_position(new_game, piece_player_1)
    position_player_2 = random_2.choose_position(new_game, piece_player_2)
    assert position_player_1 == position_player_2


def test_randomai_is_random_with_different_seeds(new_game: GameState):
    """Setting different seeds for multiple RandomAI instances should make the actions different."""
    player_1 = RandomAI(seed=42)
    player_2 = RandomAI(seed=1)

    piece_player_1 = player_1.choose_piece(new_game)
    piece_player_2 = player_2.choose_piece(new_game)
    assert piece_player_1 != piece_player_2

    new_game.select_piece(piece_player_1)

    position_player_1 = player_1.choose_position(new_game, piece_player_1)
    position_player_2 = player_2.choose_position(new_game, piece_player_1)
    assert position_player_1 != position_player_2


def test_randomai_is_random_without_seeds(new_game: GameState):
    """Not setting seeds for multiple RandomAI instances should make the actions different."""
    pieces = set()

    for _ in range(32):
        player = RandomAI()
        piece = player.choose_piece(new_game)
        pieces.add(piece)

    assert len(pieces) > 1


def test_randomai_is_reproducible_with_reseed(new_game: GameState):
    """Resetting the seed of a RandomAI instance should make the actions reproducible."""
    player = RandomAI(seed=42)

    piece_1 = player.choose_piece(new_game)
    player.reseed(42)
    piece_2 = player.choose_piece(new_game)
    assert piece_1 == piece_2

    new_game.select_piece(piece_1)

    player.reseed(42)
    position_1 = player.choose_position(new_game, piece_1)
    player.reseed(42)
    position_2 = player.choose_position(new_game, piece_2)
    assert position_1 == position_2
