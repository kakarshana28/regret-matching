from __future__ import annotations

import numpy as np


def validate_payoff_matrix(payoff_matrix: np.ndarray) -> np.ndarray:
    """Return a finite 2-D payoff matrix with at least two actions per player."""
    matrix = np.asarray(payoff_matrix, dtype=float)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError("A payoff matrix must be 2-D with at least two actions per player.")
    if not np.isfinite(matrix).all():
        raise ValueError("Payoff entries must all be finite.")
    return matrix


def standard_rps() -> np.ndarray:
    """Return the row player's standard Rock-Paper-Scissors payoff matrix."""
    return np.array(
        [[0.0, -1.0, 1.0],
         [1.0, 0.0, -1.0],
         [-1.0, 1.0, 0.0]],
        dtype=float,
    )


def biased_matching_pennies() -> np.ndarray:
    """Return a 2x2 zero-sum game with a non-uniform equilibrium."""
    return np.array([[2.0, 0.0], [0.0, 1.0]], dtype=float)


def generate_random_zero_sum_game(
    n_rows: int, n_cols: int, seed: int, scale: float = 1.0
) -> np.ndarray:
    """Generate a reproducible finite zero-sum payoff matrix."""
    if n_rows < 2 or n_cols < 2:
        raise ValueError("Each player must have at least two actions.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a finite positive number.")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=0.0, scale=scale, size=(n_rows, n_cols))
    return validate_payoff_matrix(matrix)
