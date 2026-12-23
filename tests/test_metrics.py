import numpy as np

from rm.games import biased_matching_pennies, standard_rps
from rm.metrics import exploitability


def test_uniform_rps_has_zero_exploitability():
    matrix = standard_rps()
    uniform = np.full(3, 1/3)
    assert np.isclose(exploitability(matrix, uniform, uniform), 0.0)


def test_exploitability_is_nonnegative_for_mixed_profiles():
    matrix = biased_matching_pennies()
    x = np.array([0.7, 0.3])
    y = np.array([0.6, 0.4])
    assert exploitability(matrix, x, y) >= 0.0
