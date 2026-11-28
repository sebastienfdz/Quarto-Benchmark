import abc
from typing import ClassVar

from quarto_benchmark.game.board import evaluate_line
from quarto_benchmark.game.state import GameState
from quarto_benchmark.game.types import GamePhase, GameResult, Player

WIN_SCORE: float = 10_000.0


class BaseEvaluator(abc.ABC):
    """
    Abstract base class for Minimax position evaluators.

    Follows the Strategy pattern: a Minimax accepts any BaseEvaluator,
    enabling benchmarking of different evaluation functions against each other.
    """

    @abc.abstractmethod
    def evaluate(self, state: GameState) -> float:
        """
        Scores the game state from PLAYER_1's absolute perspective.

        Positive values favour PLAYER_1; negative values favour PLAYER_2.
        The Minimax tree is responsible for sign interpretation — this method
        must not be aware of who is the maximizing player.

        :param state: The current game state to evaluate. Must not be mutated.
        :returns: A finite float score. Terminal wins return +WIN_SCORE or -WIN_SCORE,
                  allowing search algorithms to weight terminal outcomes by remaining depth.
        """


class SimpleEvaluator(BaseEvaluator):
    """
    A basic heuristic evaluator based on alive-line threat counts.

    Scores a board by summing weighted threat levels across all lines.
    Only 2-piece and 3-piece alive lines contribute to the score.
    """

    _THREE_THREAT_WEIGHT: ClassVar[float] = 5.0
    _TWO_THREAT_WEIGHT: ClassVar[float] = 1.0

    def evaluate(self, state: GameState) -> float:
        if state.result == GameResult.PLAYER_1:
            return WIN_SCORE
        if state.result == GameResult.PLAYER_2:
            return -WIN_SCORE
        if state.result == GameResult.DRAW:
            return 0.0

        if state.phase == GamePhase.PLACEMENT:
            placer = state.current_player
        else:
            placer = state.current_player.opponent
        sign = 1.0 if placer == Player.PLAYER_1 else -1.0
        score = 0.0

        for line in state.board.get_lines():
            threat = evaluate_line(line)
            if threat == 3:
                score += self._THREE_THREAT_WEIGHT
            elif threat == 2:
                score += self._TWO_THREAT_WEIGHT

        return sign * score
