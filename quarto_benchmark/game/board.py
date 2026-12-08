from .exceptions import InvalidSquareError
from .piece import Piece


def evaluate_line(line: list[Piece | None]) -> int:
    """
    Returns the threat level of a single line (row, column, or diagonal).

    A line is "alive" if all placed pieces share at least one binary attribute,
    meaning a Quarto could still theoretically be formed along it. Uses bitwise
    operations for O(1) shared-attribute detection per piece.

    :param line: A list of 4 elements (Pieces or None).
    :returns: The number of placed pieces if the line is alive, 0 if dead or empty.
              3 means a one-move Quarto threat. 4 means a Quarto has been formed.
    """
    count = 0
    shared_ones = 0b1111
    shared_zeros = 0b1111

    for piece in line:
        if piece is not None:
            count += 1
            bits = piece.to_bits()
            shared_ones &= bits
            shared_zeros &= ~bits & 0b1111

    return count if count > 0 and (shared_ones | shared_zeros) > 0 else 0


class Board:
    """4x4 Quarto board stored as a native pure-Python 2D matrix."""

    def __init__(self) -> None:
        self.game_board: list[list[Piece | None]] = [[None] * 4 for _ in range(4)]

    def get_piece(self, x: int, y: int) -> Piece | None:
        """
        Returns the piece at (x, y), or None if the square is empty.

        :raises InvalidSquareError: If the coordinates are out of bounds.
        """
        if not (0 <= x < 4 and 0 <= y < 4):
            raise InvalidSquareError(f"Square ({x}, {y}) is out of bounds.")
        return self.game_board[x][y]

    def place_piece(self, x: int, y: int, piece: Piece) -> None:
        """
        Places a piece on the board.

        :raises InvalidSquareError: If the coordinates are out of bounds or the square is occupied.
        """
        if not (0 <= x < 4 and 0 <= y < 4):
            raise InvalidSquareError(f"Square ({x}, {y}) is out of bounds.")
        if self.game_board[x][y] is not None:
            raise InvalidSquareError(f"Square ({x}, {y}) not available.")
        self.game_board[x][y] = piece

    def clone(self) -> "Board":
        """Creates a fast shallow copy of the board with an independent 4x4 grid."""
        new_board = Board.__new__(Board)
        new_board.game_board = [row.copy() for row in self.game_board]
        return new_board

    def is_full(self) -> bool:
        """Checks if the board is full."""
        return all(cell is not None for row in self.game_board for cell in row)

    def get_available_positions(self) -> list[tuple[int, int]]:
        """Returns the list of available squares on the board."""
        return [(i, j) for i in range(4) for j in range(4) if self.game_board[i][j] is None]

    def get_lines(self) -> list[list[Piece | None]]:
        """Returns all rows, columns, and diagonals."""
        grid = self.game_board
        rows = [row.copy() for row in grid]
        cols = [[grid[r][c] for r in range(4)] for c in range(4)]
        diags = [
            [grid[i][i] for i in range(4)],
            [grid[i][3 - i] for i in range(4)],
        ]
        return rows + cols + diags

    def has_quarto(self, line: list[Piece | None]) -> bool:
        """Checks if a line forms a Quarto (4 pieces sharing at least 1 common attribute)."""
        return evaluate_line(line) == 4

    def check_victory(self) -> bool:
        """Returns True if a win condition is met, False otherwise."""
        return any(self.has_quarto(line) for line in self.get_lines())

    def __str__(self) -> str:
        """Simple display of the board."""
        return "\n".join(
            " | ".join(str(piece) if piece is not None else ".." for piece in row)
            for row in self.game_board
        )
