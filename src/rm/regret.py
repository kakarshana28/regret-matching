from __future__ import annotations

import numpy as np

from .games import validate_payoff_matrix


def validate_strategy(strategy: np.ndarray, n_actions: int, name: str) -> np.ndarray:
    """Check that a mixed strategy is a finite probability vector."""
    vector = np.asarray(strategy, dtype=float)
    if vector.shape != (n_actions,):
        raise ValueError(f"{name} must have shape ({n_actions},).")
    if not np.isfinite(vector).all() or np.any(vector < -1e-12):
        raise ValueError(f"{name} must contain finite non-negative probabilities.")
    if not np.isclose(vector.sum(), 1.0, atol=1e-10):
        raise ValueError(f"{name} must sum to one.")
    # Tiny negative round-off is removed only after the probability check.
    vector = np.maximum(vector, 0.0)
    return vector / vector.sum()


def strategy_from_regret(cumulative_regret: np.ndarray) -> np.ndarray:
    """Choose proportional to positive cumulative regret, or uniform if none is positive."""
    regrets = np.asarray(cumulative_regret, dtype=float)
    if regrets.ndim != 1 or regrets.size < 2 or not np.isfinite(regrets).all():
        raise ValueError("Cumulative regrets must be a finite 1-D vector with at least two entries.")
    positive = np.maximum(regrets, 0.0)
    total = float(positive.sum())
    if total <= 0.0:
        return np.full(regrets.size, 1.0 / regrets.size)
    return positive / total


def full_information_regrets(
    payoff_matrix: np.ndarray, row_strategy: np.ndarray, column_strategy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute each pure action's expected payoff and instantaneous regret."""
    matrix = validate_payoff_matrix(payoff_matrix)
    n_rows, n_cols = matrix.shape
    x = validate_strategy(row_strategy, n_rows, "row_strategy")
    y = validate_strategy(column_strategy, n_cols, "column_strategy")

    row_action_payoffs = matrix @ y
    column_action_payoffs = -(matrix.T @ x)
    row_value = float(x @ matrix @ y)
    column_value = -row_value

    row_regrets = row_action_payoffs - row_value
    column_regrets = column_action_payoffs - column_value

    # Full-information regret is measured against the payoff of the mixed action actually played.
    if not np.isclose(x @ row_regrets, 0.0, atol=1e-10):
        raise ArithmeticError("Row instantaneous regrets do not average to zero under the played strategy.")
    if not np.isclose(y @ column_regrets, 0.0, atol=1e-10):
        raise ArithmeticError("Column instantaneous regrets do not average to zero under the played strategy.")

    return row_regrets, column_regrets, row_action_payoffs, column_action_payoffs, row_value


def update_cumulative_regret(
    cumulative_regret: np.ndarray, instantaneous_regret: np.ndarray, algorithm: str
) -> np.ndarray:
    """Apply the plain RM or non-negative RM+ cumulative-regret update."""
    old = np.asarray(cumulative_regret, dtype=float)
    instant = np.asarray(instantaneous_regret, dtype=float)
    if old.shape != instant.shape or old.ndim != 1:
        raise ValueError("Cumulative and instantaneous regret vectors must have matching 1-D shapes.")
    if not np.isfinite(old).all() or not np.isfinite(instant).all():
        raise ValueError("Regret vectors must contain finite values.")
    updated = old + instant
    if algorithm == "rm":
        return updated
    if algorithm == "rm_plus":
        return np.maximum(updated, 0.0)
    raise ValueError("algorithm must be 'rm' or 'rm_plus'.")
