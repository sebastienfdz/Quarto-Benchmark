import re

import pytest

from quarto_benchmark.game.board import Board, evaluate_line
from quarto_benchmark.game.exceptions import InvalidSquareError
from quarto_benchmark.game.piece import Piece, generate_all_pieces


@pytest.fixture
def empty_board() -> Board:
    """Create a new empty Quarto board."""
    board = Board()
    return board


@pytest.fixture
def full_board() -> Board:
    """Create a board fully filled with valid pieces."""
    board = Board()
    pieces = generate_all_pieces()
    for x in range(4):
        for y in range(4):
            board.place_piece(x, y, pieces.pop())
    return board


def test_place_piece_valid(empty_board: Board):
    """A piece can be placed on an empty square."""
    piece = Piece(0, 0, 0, 0)
    empty_board.place_piece(0, 0, piece)


def test_place_piece_invalid_square_raises(empty_board: Board):
    """Placing a piece on an occupied square raises an error."""
    piece = Piece(0, 0, 0, 0)
    piece2 = Piece(1, 0, 1, 0)
    empty_board.place_piece(0, 0, piece)

    with pytest.raises(InvalidSquareError, match=r".* not available"):
        empty_board.place_piece(0, 0, piece2)


@pytest.mark.parametrize(
    ("x", "y"),
    [(-1, 0), (0, -1), (-1, -1), (4, 0), (0, 4), (4, 4)],
)
def test_place_piece_out_of_bounds_raises(empty_board: Board, x: int, y: int):
    """Placing a piece outside the 4x4 grid must raise InvalidSquareError."""
    piece = Piece(0, 0, 0, 0)
    with pytest.raises(InvalidSquareError, match="out of bounds"):
        empty_board.place_piece(x, y, piece)


def test_get_piece_out_of_bounds_raises(empty_board: Board):
    """Reading a square outside the 4x4 grid must raise InvalidSquareError."""
    with pytest.raises(InvalidSquareError, match="out of bounds"):
        empty_board.get_piece(-1, 0)


def test_board_clone_independence(empty_board: Board):
    """Cloning a board produces an independent grid that preserves existing pieces."""
    initial_piece = Piece(0, 0, 0, 0)
    empty_board.place_piece(0, 0, initial_piece)

    cloned = empty_board.clone()
    assert cloned is not empty_board
    assert cloned.game_board is not empty_board.game_board
    assert cloned.get_piece(0, 0) is initial_piece

    cloned.place_piece(1, 1, Piece(1, 1, 1, 1))
    assert empty_board.get_piece(1, 1) is None
    assert cloned.get_piece(1, 1) is not None


def test_is_full_false(empty_board: Board):
    """An empty board is not full."""
    assert not empty_board.is_full()


def test_is_full_true(full_board: Board):
    """A fully filled board is reported as full."""
    assert full_board.is_full()


def test_get_lines(full_board: Board):
    """The board returns all rows(4), columns(4) and diagonals(2)."""
    lines = full_board.get_lines()
    assert len(lines) == 10


def test_has_quarto_false(empty_board: Board):
    """A line containing an empty square cannot form a Quarto."""
    lines = empty_board.get_lines()
    assert not empty_board.has_quarto(lines[0])


def test_has_quarto_true(full_board: Board):
    """A full line with shared attributes forms a Quarto."""
    lines = full_board.get_lines()
    assert full_board.has_quarto(lines[0])


def test_check_victory_false(empty_board: Board):
    """An empty board does not trigger a victory."""
    assert not empty_board.check_victory()


def test_check_victory_true(full_board: Board):
    """A board with a full line sharing attributes forms a Quarto and a victory."""
    assert full_board.check_victory()


def test_empty_board_to_str(empty_board: Board):
    """The string representation of an empty board should match the expected layout."""
    printed_board = ".. | .. | .. | ..\n.. | .. | .. | ..\n.. | .. | .. | ..\n.. | .. | .. | .."
    assert str(empty_board) == printed_board


def test_full_board_to_str(full_board: Board):
    """The string representation of a full board should match the expected structure."""
    regex = re.compile(r"\d\d \| \d\d \| \d\d \| \d\d")
    lines = str(full_board).splitlines()
    assert len(lines) == 4
    for line in lines:
        assert regex.match(line) is not None


# Evaluate Line Tests
def test_evaluate_line_empty():
    """An empty line should return 0."""
    assert evaluate_line([None, None, None, None]) == 0


def test_evaluate_line_one_piece():
    """A line with one piece trivially shares all its attributes, returning 1."""
    assert evaluate_line([Piece(0, 0, 0, 0), None, None, None]) == 1


def test_evaluate_line_two_pieces_shared():
    """Two pieces sharing at least one attribute should return 2."""
    assert evaluate_line([Piece(0, 1, 1, 1), Piece(0, 0, 0, 0), None, None]) == 2
    assert evaluate_line([Piece(0, 1, 0, 0), Piece(1, 1, 1, 1), None, None]) == 2


def test_evaluate_line_two_pieces_not_shared():
    """Two pieces with no shared attributes should return 0 (dead line)."""
    assert evaluate_line([Piece(0, 0, 0, 0), Piece(1, 1, 1, 1), None, None]) == 0


def test_evaluate_line_three_pieces_shared():
    """Three pieces sharing at least one attribute should return 3."""
    line = [Piece(1, 0, 0, 0), Piece(1, 1, 1, 1), Piece(1, 1, 0, 0), None]
    assert evaluate_line(line) == 3


def test_evaluate_line_three_pieces_not_shared():
    """Three pieces where no single attribute is shared by ALL of them should return 0."""
    line = [Piece(0, 0, 0, 0), Piece(1, 1, 1, 1), Piece(1, 1, 0, 0), None]
    assert evaluate_line(line) == 0


def test_evaluate_line_four_pieces_shared():
    """Four pieces sharing an attribute constitutes a Quarto and should return 4."""
    line: list[Piece | None] = [
        Piece(0, 0, 0, 0),
        Piece(1, 0, 0, 0),
        Piece(0, 1, 0, 0),
        Piece(1, 1, 0, 0),
    ]
    assert evaluate_line(line) == 4


def test_evaluate_line_four_pieces_not_shared():
    """Four pieces with no shared attribute should return 0 (dead line)."""
    line: list[Piece | None] = [
        Piece(0, 0, 0, 0),
        Piece(0, 0, 1, 1),
        Piece(1, 1, 0, 0),
        Piece(1, 1, 1, 1),
    ]
    assert evaluate_line(line) == 0
