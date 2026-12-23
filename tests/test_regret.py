import numpy as np
import pytest

from rm.games import standard_rps
from rm.regret import (
    full_information_regrets,
    strategy_from_regret,
    update_cumulative_regret,
)


def test_positive_regrets_are_normalised():
    actual = strategy_from_regret(np.array([-2.0, 1.0, 3.0]))
    np.testing.assert_allclose(actual, [0.0, 0.25, 0.75])


def test_uniform_fallback_when_no_regret_is_positive():
    actual = strategy_from_regret(np.array([-2.0, 0.0, -1.0]))
    np.testing.assert_allclose(actual, [1/3, 1/3, 1/3])


def test_rm_keeps_negative_cumulative_regret():
    actual = update_cumulative_regret(
        np.array([0.0, 2.0]), np.array([-3.0, 1.0]), "rm"
    )
    np.testing.assert_allclose(actual, [-3.0, 3.0])


def test_rm_plus_clamps_each_action_at_zero():
    actual = update_cumulative_regret(
        np.array([0.0, 2.0]), np.array([-3.0, 1.0]), "rm_plus"
    )
    np.testing.assert_allclose(actual, [0.0, 3.0])


def test_full_information_regrets_average_to_zero_under_played_strategy():
    matrix = standard_rps()
    uniform = np.full(3, 1/3)
    row_r, col_r, _, _, _ = full_information_regrets(matrix, uniform, uniform)
    assert np.isclose(uniform @ row_r, 0.0)
    assert np.isclose(uniform @ col_r, 0.0)


def test_invalid_algorithm_is_rejected():
    with pytest.raises(ValueError):
        update_cumulative_regret(np.zeros(2), np.ones(2), "sampled")
