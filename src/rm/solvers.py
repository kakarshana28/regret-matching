from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from .games import validate_payoff_matrix


def solve_zero_sum_lp(payoff_matrix: np.ndarray, tolerance: float = 1e-8) -> dict:
    """Solve both players' zero-sum matrix-game LPs and check their duality gap."""
    matrix = validate_payoff_matrix(payoff_matrix)
    n_rows, n_cols = matrix.shape

    # Row player: maximise v subject to A.T @ x >= v and sum(x)=1.
    row_objective = np.zeros(n_rows + 1)
    row_objective[-1] = -1.0
    row_inequalities = np.column_stack([-matrix.T, np.ones(n_cols)])
    row_equalities = np.array([[*np.ones(n_rows), 0.0]])
    row_result = linprog(
        row_objective,
        A_ub=row_inequalities,
        b_ub=np.zeros(n_cols),
        A_eq=row_equalities,
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * n_rows + [(None, None)],
        method="highs",
    )
    if not row_result.success:
        raise RuntimeError(f"Row-player LP failed: {row_result.message}")
    x = row_result.x[:n_rows]

    # Column player: minimise w subject to A @ y <= w and sum(y)=1.
    column_objective = np.zeros(n_cols + 1)
    column_objective[-1] = 1.0
    column_inequalities = np.column_stack([matrix, -np.ones(n_rows)])
    column_equalities = np.array([[*np.ones(n_cols), 0.0]])
    column_result = linprog(
        column_objective,
        A_ub=column_inequalities,
        b_ub=np.zeros(n_rows),
        A_eq=column_equalities,
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * n_cols + [(None, None)],
        method="highs",
    )
    if not column_result.success:
        raise RuntimeError(f"Column-player LP failed: {column_result.message}")
    y = column_result.x[:n_cols]

    row_security_value = float(np.min(x @ matrix))
    column_security_value = float(np.max(matrix @ y))
    duality_gap = column_security_value - row_security_value
    if duality_gap < -tolerance or duality_gap > tolerance:
        raise ArithmeticError(
            f"LP primal/dual strategies do not agree within tolerance: gap={duality_gap}"
        )

    return {
        "row_strategy": x,
        "column_strategy": y,
        "value": 0.5 * (row_security_value + column_security_value),
        "row_security_value": row_security_value,
        "column_security_value": column_security_value,
        "duality_gap": max(0.0, duality_gap),
        "row_solver_message": row_result.message,
        "column_solver_message": column_result.message,
    }
