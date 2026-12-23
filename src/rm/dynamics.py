from __future__ import annotations

import numpy as np

from .games import validate_payoff_matrix
from .metrics import exploitability
from .regret import (
    full_information_regrets,
    strategy_from_regret,
    validate_strategy,
    update_cumulative_regret,
)


def run_self_play(
    payoff_matrix: np.ndarray,
    iterations: int,
    algorithm: str = "rm",
    initial_row_strategy: np.ndarray | None = None,
    initial_column_strategy: np.ndarray | None = None,
    checkpoints: list[int] | None = None,
) -> dict:
    """Run deterministic full-information two-player zero-sum self-play.

    Both algorithms use the same uniform arithmetic average of strategies actually played.
    RM+ changes only the cumulative-regret update; it does not change the averaging convention.
    """
    matrix = validate_payoff_matrix(payoff_matrix)
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if algorithm not in {"rm", "rm_plus"}:
        raise ValueError("algorithm must be 'rm' or 'rm_plus'.")

    n_rows, n_cols = matrix.shape
    row_state = np.zeros(n_rows, dtype=float)
    column_state = np.zeros(n_cols, dtype=float)
    # Raw cumulative regrets remain separate from RM+'s clamped update state.
    raw_row_regret = np.zeros(n_rows, dtype=float)
    raw_column_regret = np.zeros(n_cols, dtype=float)

    if initial_row_strategy is None:
        row_strategy = np.full(n_rows, 1.0 / n_rows)
    else:
        row_strategy = validate_strategy(initial_row_strategy, n_rows, "initial_row_strategy")
    if initial_column_strategy is None:
        column_strategy = np.full(n_cols, 1.0 / n_cols)
    else:
        column_strategy = validate_strategy(initial_column_strategy, n_cols, "initial_column_strategy")

    requested = set(checkpoints or [])
    if any((not isinstance(t, int) or t < 1 or t > iterations) for t in requested):
        raise ValueError("Every checkpoint must be an integer between 1 and iterations.")

    row_sum = np.zeros(n_rows, dtype=float)
    column_sum = np.zeros(n_cols, dtype=float)
    row_regret_history = np.zeros(iterations, dtype=float)
    column_regret_history = np.zeros(iterations, dtype=float)
    snapshots = {}

    for t in range(1, iterations + 1):
        row_sum += row_strategy
        column_sum += column_strategy

        row_r, column_r, _, _, _ = full_information_regrets(
            matrix, row_strategy, column_strategy
        )

        raw_row_regret += row_r
        raw_column_regret += column_r
        row_state = update_cumulative_regret(row_state, row_r, algorithm)
        column_state = update_cumulative_regret(column_state, column_r, algorithm)

        # Track external regret from un-clamped cumulative sums, including under RM+.
        row_regret_history[t - 1] = max(0.0, float(np.max(raw_row_regret)))
        column_regret_history[t - 1] = max(0.0, float(np.max(raw_column_regret)))

        if t in requested:
            average_row = row_sum / t
            average_column = column_sum / t
            snapshots[t] = {
                "average_row_strategy": average_row.copy(),
                "average_column_strategy": average_column.copy(),
                "exploitability": exploitability(matrix, average_row, average_column),
                "row_average_external_regret": row_regret_history[t - 1] / t,
                "column_average_external_regret": column_regret_history[t - 1] / t,
            }

        row_strategy = strategy_from_regret(row_state)
        column_strategy = strategy_from_regret(column_state)

    average_row = row_sum / iterations
    average_column = column_sum / iterations
    return {
        "algorithm": algorithm,
        "iterations": iterations,
        "average_row_strategy": average_row,
        "average_column_strategy": average_column,
        "next_row_strategy": row_strategy,
        "next_column_strategy": column_strategy,
        "exploitability": exploitability(matrix, average_row, average_column),
        "row_regret_history": row_regret_history,
        "column_regret_history": column_regret_history,
        "snapshots": snapshots,
        "averaging_scheme": "uniform_arithmetic_average_of_played_strategies",
    }
