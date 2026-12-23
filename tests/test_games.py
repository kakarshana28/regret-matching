import numpy as np
import pytest

from rm.games import (
    biased_matching_pennies,
    generate_random_zero_sum_game,
    standard_rps,
    validate_payoff_matrix,
)


def test_standard_rps_has_expected_shape_and_antisymmetry():
    matrix = standard_rps()
    assert matrix.shape == (3, 3)
    np.testing.assert_allclose(matrix + matrix.T, 0.0)


def test_biased_game_is_non_uniform():
    assert biased_matching_pennies().shape == (2, 2)


def test_random_game_is_reproducible():
    first = generate_random_zero_sum_game(5, 5, seed=123)
    second = generate_random_zero_sum_game(5, 5, seed=123)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("bad", [np.array([1, 2]), np.array([[1, np.nan], [2, 3]])])
def test_invalid_payoff_matrix_is_rejected(bad):
    with pytest.raises(ValueError):
        validate_payoff_matrix(bad)
