import numpy as np

from rm.games import biased_matching_pennies, standard_rps
from rm.metrics import exploitability
from rm.solvers import solve_zero_sum_lp


def test_lp_profile_has_zero_exploitability():
    for matrix in [standard_rps(), biased_matching_pennies()]:
        solution = solve_zero_sum_lp(matrix)
        assert exploitability(matrix, solution["row_strategy"], solution["column_strategy"]) < 1e-8


def test_biased_lp_solution_is_not_uniform():
    solution = solve_zero_sum_lp(biased_matching_pennies())
    np.testing.assert_allclose(solution["row_strategy"], [1/3, 2/3], atol=1e-8)
    np.testing.assert_allclose(solution["column_strategy"], [1/3, 2/3], atol=1e-8)
    assert np.isclose(solution["value"], 2/3)
