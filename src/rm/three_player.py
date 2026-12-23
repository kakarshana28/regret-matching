from __future__ import annotations

import numpy as np



def validate_three_player_payoffs(payoff_tensors):
    """Return three finite payoff tensors with one common 3-D action shape."""
    if len(payoff_tensors) != 3:
        raise ValueError("Exactly three player payoff tensors are required.")
    tensors = tuple(np.asarray(tensor, dtype=float) for tensor in payoff_tensors)
    shape = tensors[0].shape
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError("Each payoff tensor must have three action axes with at least two actions per player.")
    if any(tensor.shape != shape for tensor in tensors):
        raise ValueError("All three payoff tensors must have the same action shape.")
    if any(not np.isfinite(tensor).all() for tensor in tensors):
        raise ValueError("Payoff tensors must contain only finite values.")
    return tensors


def joint_product_distribution(strategies):
    """Return the per-round joint distribution implied by three mixed strategies."""
    if len(strategies) != 3:
        raise ValueError("Exactly three mixed strategies are required.")
    x, y, z = (np.asarray(strategy, dtype=float) for strategy in strategies)
    if any(vector.ndim != 1 or not np.isfinite(vector).all() for vector in (x, y, z)):
        raise ValueError("Each strategy must be a finite probability vector.")
    if any(np.any(vector < -1e-12) or not np.isclose(vector.sum(), 1.0, atol=1e-10) for vector in (x, y, z)):
        raise ValueError("Each strategy must contain non-negative probabilities summing to one.")
    return np.einsum("i,j,k->ijk", x, y, z)


def player_action_payoffs(payoff_tensor, strategies, player):
    """Evaluate every pure action against the other two players' current mixtures."""
    if player == 0:
        return np.einsum("ijk,j,k->i", payoff_tensor, strategies[1], strategies[2])
    if player == 1:
        return np.einsum("ijk,i,k->j", payoff_tensor, strategies[0], strategies[2])
    if player == 2:
        return np.einsum("ijk,i,j->k", payoff_tensor, strategies[0], strategies[1])
    raise ValueError("player must be 0, 1, or 2.")


def equilibrium_gaps(payoff_tensors, joint_distribution):
    """Return per-player CCE and CE deviation gains for an empirical joint distribution."""
    tensors = validate_three_player_payoffs(payoff_tensors)
    joint = np.asarray(joint_distribution, dtype=float)
    if joint.shape != tensors[0].shape or not np.isfinite(joint).all():
        raise ValueError("Joint distribution must be finite and match the payoff tensor shape.")
    if np.any(joint < -1e-12) or not np.isclose(joint.sum(), 1.0, atol=1e-9):
        raise ValueError("Joint distribution must be non-negative and sum to one.")

    cce_gaps = []
    ce_gaps = []
    for player, utility in enumerate(tensors):
        if player == 0:
            opponents = joint.sum(axis=0)
            deviation_payoffs = np.einsum("ijk,jk->i", utility, opponents)
            recommendation_slices = [joint[a, :, :] for a in range(joint.shape[0])]
            utility_slices = [utility[a, :, :] for a in range(utility.shape[0])]
        elif player == 1:
            opponents = joint.sum(axis=1)
            deviation_payoffs = np.einsum("ijk,ik->j", utility, opponents)
            recommendation_slices = [joint[:, a, :] for a in range(joint.shape[1])]
            utility_slices = [utility[:, a, :] for a in range(utility.shape[1])]
        else:
            opponents = joint.sum(axis=2)
            deviation_payoffs = np.einsum("ijk,ij->k", utility, opponents)
            recommendation_slices = [joint[:, :, a] for a in range(joint.shape[2])]
            utility_slices = [utility[:, :, a] for a in range(utility.shape[2])]

        actual_payoff = float(np.sum(joint * utility))
        cce_gaps.append(max(0.0, float(np.max(deviation_payoffs) - actual_payoff)))

        # CE lets the deviation depend on the player's privately observed recommendation.
        ce_gain = 0.0
        for mass_slice, payoff_slice in zip(recommendation_slices, utility_slices):
            best_conditional_gain = 0.0
            for target_action in range(utility.shape[player]):
                target_slice = np.take(utility, target_action, axis=player)
                gain = float(np.sum(mass_slice * (target_slice - payoff_slice)))
                best_conditional_gain = max(best_conditional_gain, gain)
            ce_gain += best_conditional_gain
        ce_gaps.append(max(0.0, ce_gain))

    return {"cce_gaps": np.asarray(cce_gaps), "ce_gaps": np.asarray(ce_gaps)}


def run_three_player_self_play(payoff_tensors, iterations, algorithm="rm", checkpoints=None, sample_seed=0):
    """Run simultaneous full-information regret matching in a finite three-player game."""
    tensors = validate_three_player_payoffs(payoff_tensors)
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if algorithm not in {"rm", "rm_plus"}:
        raise ValueError("algorithm must be 'rm' or 'rm_plus'.")
    if not isinstance(sample_seed, int) or sample_seed < 0:
        raise ValueError("sample_seed must be a non-negative integer.")

    sample_rng = np.random.default_rng(sample_seed)
    action_counts = tensors[0].shape
    states = [np.zeros(count, dtype=float) for count in action_counts]
    raw_regrets = [np.zeros(count, dtype=float) for count in action_counts]
    strategies = [np.full(count, 1.0 / count) for count in action_counts]
    strategy_sums = [np.zeros(count, dtype=float) for count in action_counts]
    joint_counts = np.zeros(action_counts, dtype=float)
    sampled_joint_counts = np.zeros(action_counts, dtype=np.int64)
    history = np.zeros((3, iterations), dtype=float)

    requested = set(checkpoints or [])
    if any(not isinstance(t, int) or t < 1 or t > iterations for t in requested):
        raise ValueError("Every checkpoint must be an integer between 1 and iterations.")
    snapshots = {}

    def strategy_from_state(state):
        positive = np.maximum(state, 0.0)
        total = float(positive.sum())
        return positive / total if total > 0.0 else np.full(state.size, 1.0 / state.size)

    for t in range(1, iterations + 1):
        x, y, z = strategies
        # The empirical joint table stores expected counts from each round's product distribution.
        joint_counts += np.einsum("i,j,k->ijk", x, y, z)
        # A separate seeded draw records realised profiles without changing full-information updates.
        draws = sample_rng.random(3)
        sampled_profile = tuple(
            min(int(np.searchsorted(np.cumsum(strategies[p]), draws[p], side="right")), action_counts[p] - 1)
            for p in range(3)
        )
        sampled_joint_counts[sampled_profile] += 1
        strategy_sums[0] += x
        strategy_sums[1] += y
        strategy_sums[2] += z

        regrets = (
            np.einsum("ijk,j,k->i", tensors[0], y, z),
            np.einsum("ijk,i,k->j", tensors[1], x, z),
            np.einsum("ijk,i,j->k", tensors[2], x, y),
        )
        instantaneous = []
        for player in range(3):
            regret = regrets[player] - float(strategies[player] @ regrets[player])
            instantaneous.append(regret)
            raw_regrets[player] += regret
            history[player, t - 1] = max(0.0, float(np.max(raw_regrets[player]))) / t

        # Every player updates after the same simultaneous round-t profile.
        if algorithm == "rm":
            states = [states[p] + instantaneous[p] for p in range(3)]
        else:
            states = [np.maximum(states[p] + instantaneous[p], 0.0) for p in range(3)]
        strategies = [strategy_from_state(state) for state in states]

        if t in requested:
            joint_distribution = joint_counts / t
            gaps = equilibrium_gaps(tensors, joint_distribution)
            sampled_joint_distribution = sampled_joint_counts / t
            sampled_gaps = equilibrium_gaps(tensors, sampled_joint_distribution)
            averages = [total / t for total in strategy_sums]
            marginal_distance = []
            for player in range(3):
                marginal = joint_distribution.sum(axis=tuple(axis for axis in range(3) if axis != player))
                marginal_distance.append(float(np.max(np.abs(marginal - averages[player]))))
            snapshots[t] = {
                "average_strategies": [value.copy() for value in averages],
                "joint_distribution": joint_distribution.copy(),
                "joint_counts": joint_counts.copy(),
                "sampled_joint_distribution": sampled_joint_distribution.copy(),
                "sampled_joint_counts": sampled_joint_counts.copy(),
                "sampled_cce_gaps": sampled_gaps["cce_gaps"].copy(),
                "sampled_ce_gaps": sampled_gaps["ce_gaps"].copy(),
                "cce_gaps": gaps["cce_gaps"].copy(),
                "ce_gaps": gaps["ce_gaps"].copy(),
                "average_external_regrets": history[:, t - 1].copy(),
                "max_cce_gap": float(np.max(gaps["cce_gaps"])),
                "joint_marginal_max_errors": marginal_distance,
            }

    averages = [total / iterations for total in strategy_sums]
    joint_distribution = joint_counts / iterations
    return {
        "algorithm": algorithm,
        "iterations": iterations,
        "average_strategies": averages,
        "expected_empirical_joint_distribution": joint_distribution,
        "expected_joint_counts": joint_counts,
        "sampled_empirical_joint_distribution": sampled_joint_counts / iterations,
        "sampled_joint_counts": sampled_joint_counts,
        "average_external_regret_history": history,
        "snapshots": snapshots,
    }
