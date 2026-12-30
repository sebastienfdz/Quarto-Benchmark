import random

from quarto_benchmark.game.board import Board
from quarto_benchmark.game.exceptions import InvalidSquareError
from quarto_benchmark.game.piece import Piece
from quarto_benchmark.game.state import GameState
from quarto_benchmark.players.base import BaseModel


class RandomAI(BaseModel):
    """
    A simple AI that:
    - Plays a winning move if available
    - Otherwise, plays a random legal move
    - Chooses a random piece to give to the opponent
    """

    def __init__(self, name: str = "RandomAI", seed: int | None = None) -> None:
        """
        :param name: The display name of the agent.
        :param seed: The seed for random number generation, makes executions reproducible.
        """
        super().__init__(name)
        self._rng = random.Random(seed)

    def choose_piece(self, state: GameState) -> Piece:
        """Choose a random available piece to give to the opponent."""
        return self._rng.choice(state.get_remaining_pieces())

    def choose_position(self, state: GameState, piece: Piece) -> tuple[int, int]:
        """
        Choose where to place the given piece.
        If possible choose a winning move, if not choose a random position.
        """
        positions = state.board.get_available_positions()

        for x, y in positions:
            if self._is_winning_move(state.board, x, y, piece):
                return (x, y)
        return self._rng.choice(positions)

    def reseed(self, seed: int | None = None) -> None:
        """
        Resets the player's internal RNG.

        :param seed: The seed for random number generation, makes executions reproducible.
        """
        self._rng = random.Random(seed)

    def _is_winning_move(self, board: Board, x: int, y: int, piece: Piece) -> bool:
        """Simulate placing a piece on a lightweight board clone and check for victory."""
        board_copy = board.clone()
        try:
            board_copy.place_piece(x, y, piece)
        except InvalidSquareError:
            return False
        return board_copy.check_victory()
