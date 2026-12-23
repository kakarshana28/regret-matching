import numpy as np

from rm.dynamics import run_self_play
from rm.games import standard_rps


def test_five_round_rm_matches_phase_one_hand_calculation():
    initial = np.array([1/2, 1/3, 1/6])
    result = run_self_play(
        standard_rps(), 5, "rm",
        initial_row_strategy=initial,
        initial_column_strategy=initial,
    )
    np.testing.assert_allclose(
        result["next_row_strategy"],
        [653/1219, 0.0, 566/1219],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result["average_row_strategy"],
        [4/29, 34/105, 1639/3045],
        atol=1e-12,
    )


def test_average_strategy_is_the_mean_of_played_strategies():
    initial = np.array([0.5, 1/3, 1/6])
    result = run_self_play(
        standard_rps(), 5, "rm",
        initial_row_strategy=initial,
        initial_column_strategy=initial,
    )
    assert np.isclose(result["average_row_strategy"].sum(), 1.0)
    assert np.isclose(result["average_column_strategy"].sum(), 1.0)


def test_rps_average_moves_towards_uniform_under_both_algorithms():
    matrix = standard_rps()
    initial = np.array([0.5, 1/3, 1/6])
    target = np.full(3, 1/3)
    for algorithm in ["rm", "rm_plus"]:
        result = run_self_play(
            matrix, 5000, algorithm,
            initial_row_strategy=initial,
            initial_column_strategy=initial,
        )
        assert np.linalg.norm(result["average_row_strategy"] - target) < 0.06
        assert np.linalg.norm(result["average_column_strategy"] - target) < 0.06
        assert result["exploitability"] < 0.08
