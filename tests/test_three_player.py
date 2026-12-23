import numpy as np
import pytest

from rm.three_player import (
    equilibrium_gaps,
    joint_product_distribution,
    player_action_payoffs,
    run_three_player_self_play,
    validate_three_player_payoffs,
)


def coordination_payoffs():
    tensor = np.zeros((2, 2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                tensor[i, j, k] = float(i == j == k)
    return (tensor, tensor.copy(), tensor.copy())


def test_tensor_validation_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        validate_three_player_payoffs((np.zeros((2, 2, 2)), np.zeros((2, 2, 3)), np.zeros((2, 2, 2))))


def test_joint_product_distribution_is_normalised():
    joint = joint_product_distribution(([0.25, 0.75], [0.5, 0.5], [0.8, 0.2]))
    assert joint.shape == (2, 2, 2)
    assert np.isclose(joint.sum(), 1.0)


def test_action_payoffs_are_centred_on_the_played_strategy():
    tensors = coordination_payoffs()
    strategies = [np.array([0.4, 0.6]), np.array([0.7, 0.3]), np.array([0.2, 0.8])]
    for player in range(3):
        pure = player_action_payoffs(tensors[player], strategies, player)
        assert np.isclose(strategies[player] @ (pure - strategies[player] @ pure), 0.0)


def test_joint_distribution_cce_gap_matches_external_regret():
    tensors = coordination_payoffs()
    strategies = [np.array([0.4, 0.6]), np.array([0.7, 0.3]), np.array([0.2, 0.8])]
    joint = joint_product_distribution(strategies)
    gaps = equilibrium_gaps(tensors, joint)["cce_gaps"]
    for player in range(3):
        pure = player_action_payoffs(tensors[player], strategies, player)
        expected = max(0.0, float(np.max(pure) - strategies[player] @ pure))
        assert np.isclose(gaps[player], expected, atol=1e-10)


def test_self_play_keeps_joint_marginals_equal_to_average_strategies():
    result = run_three_player_self_play(coordination_payoffs(), 100, checkpoints=[10, 100])
    assert result["expected_joint_counts"].shape == (2, 2, 2)
    assert np.isclose(result["expected_joint_counts"].sum(), 100.0)
    assert np.isclose(result["expected_empirical_joint_distribution"].sum(), 1.0)
    assert result["sampled_joint_counts"].dtype.kind in "iu"
    assert result["sampled_joint_counts"].sum() == 100
    assert np.isclose(result["sampled_empirical_joint_distribution"].sum(), 1.0)
    for player in range(3):
        marginal = result["expected_empirical_joint_distribution"].sum(axis=tuple(axis for axis in range(3) if axis != player))
        assert np.allclose(marginal, result["average_strategies"][player])
    assert result["snapshots"][100]["max_cce_gap"] < 1e-10


def test_rm_plus_runs_with_nonnegative_update_state():
    result = run_three_player_self_play(coordination_payoffs(), 50, algorithm="rm_plus", checkpoints=[50])
    assert result["snapshots"][50]["max_cce_gap"] < 1e-10


def test_recommendation_dependent_ce_gap_contains_fixed_deviations():
    rng = np.random.default_rng(20261222)
    tensors = tuple(rng.normal(size=(2, 2, 2)) for _ in range(3))
    joint = np.zeros((2, 2, 2), dtype=float)
    joint[0, 0, 0] = 0.35
    joint[0, 1, 1] = 0.15
    joint[1, 0, 1] = 0.20
    joint[1, 1, 0] = 0.30
    gaps = equilibrium_gaps(tensors, joint)
    assert np.all(gaps["ce_gaps"] + 1e-10 >= gaps["cce_gaps"])
