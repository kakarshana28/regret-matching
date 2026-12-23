from __future__ import annotations

import numpy as np

from .games import validate_payoff_matrix
from .regret import validate_strategy


def exploitability(
    payoff_matrix: np.ndarray, row_strategy: np.ndarray, column_strategy: np.ndarray
) -> float:
    """Return the zero-sum saddle-point gap of a mixed-strategy pair."""
    matrix = validate_payoff_matrix(payoff_matrix)
    x = validate_strategy(row_strategy, matrix.shape[0], "row_strategy")
    y = validate_strategy(column_strategy, matrix.shape[1], "column_strategy")

    row_best_response = float(np.max(matrix @ y))
    column_best_response_in_row_payoffs = float(np.min(x @ matrix))
    gap = row_best_response - column_best_response_in_row_payoffs

    if gap < -1e-9:
        raise ArithmeticError("Exploitability is materially negative; check payoff and best-response signs.")
    return max(0.0, gap)


def payoff_span(payoff_matrix: np.ndarray) -> float:
    """Return max(A)-min(A), a uniform bound on each instantaneous regret magnitude."""
    matrix = validate_payoff_matrix(payoff_matrix)
    return float(np.max(matrix) - np.min(matrix))
