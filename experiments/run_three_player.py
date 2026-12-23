from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from rm.three_player import equilibrium_gaps, run_three_player_self_play, validate_three_player_payoffs

N_ITERATIONS = 50_000
SEEDS = (20261222, 20261223, 20261224)
ALGORITHMS = ("rm", "rm_plus")
CHECKPOINTS = np.unique(np.geomspace(10, N_ITERATIONS, num=15).round().astype(int)).tolist()
CSV_DIR = PROJECT / "results" / "csv"
FIGURE_DIR = PROJECT / "results" / "figures"
CSV_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def coordination_game():
    """Three players receive one point only when all choose the same action."""
    utility = np.zeros((2, 2, 2), dtype=float)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                utility[a, b, c] = float(a == b == c)
    return (utility, utility.copy(), utility.copy())


def congestion_game():
    """Three players choose between a congestible resource and a fixed-cost resource."""
    tensors = [np.zeros((2, 2, 2), dtype=float) for _ in range(3)]
    for a in range(2):
        for b in range(2):
            for c in range(2):
                profile = (a, b, c)
                users_on_resource_zero = profile.count(0)
                for player, chosen_resource in enumerate(profile):
                    cost = float(users_on_resource_zero) if chosen_resource == 0 else 1.5
                    tensors[player][a, b, c] = -cost
    return tuple(tensors)


def random_game(seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.uniform(-1.0, 1.0, size=(2, 2, 2)) for _ in range(3))


games = [
    {"game_id": "three_player_coordination", "kind": "structured", "seed": "", "payoffs": coordination_game()},
    {"game_id": "three_player_congestion", "kind": "structured", "seed": "", "payoffs": congestion_game()},
]
for seed in SEEDS:
    games.append({
        "game_id": f"three_player_random_seed_{seed}",
        "kind": "random",
        "seed": seed,
        "payoffs": random_game(seed),
    })

records = []
joint_records = []
summary = []
payoff_archive = {}
all_results = {}
for game_index, game in enumerate(games, start=1):
    tensors = validate_three_player_payoffs(game["payoffs"])
    for player, tensor in enumerate(tensors, start=1):
        payoff_archive[f"{game['game_id']}_player_{player}"] = tensor
    spans = [float(np.max(tensor) - np.min(tensor)) for tensor in tensors]
    all_results[game["game_id"]] = {}
    for algorithm in ALGORITHMS:
        sample_seed = int(game["seed"]) + 100_000 if game["seed"] else 20_261_000 + game_index
        result = run_three_player_self_play(
            tensors,
            N_ITERATIONS,
            algorithm=algorithm,
            checkpoints=CHECKPOINTS,
            sample_seed=sample_seed,
        )
        all_results[game["game_id"]][algorithm] = result
        final = result["snapshots"][N_ITERATIONS]
        for iteration, snapshot in result["snapshots"].items():
            independent_joint = np.einsum("i,j,k->ijk", *snapshot["average_strategies"])
            for action_profile in np.ndindex(snapshot["joint_distribution"].shape):
                joint_records.append({
                    "game_id": game["game_id"], "algorithm": algorithm, "iteration": int(iteration),
                    "action_1": action_profile[0], "action_2": action_profile[1], "action_3": action_profile[2],
                    "expected_joint_count": float(snapshot["joint_counts"][action_profile]),
                    "expected_empirical_joint_probability": float(snapshot["joint_distribution"][action_profile]),
                    "sampled_joint_count": int(snapshot["sampled_joint_counts"][action_profile]),
                    "sampled_empirical_joint_probability": float(snapshot["sampled_joint_distribution"][action_profile]),
                })
            for player in range(3):
                cce_bound = spans[player] * np.sqrt(2.0 / iteration)
                cce_gap = float(snapshot["cce_gaps"][player])
                average_regret = float(snapshot["average_external_regrets"][player])
                if cce_gap > cce_bound + 1e-8:
                    raise AssertionError(
                        f"Player {player + 1} CCE bound failed in {game['game_id']} / {algorithm} / t={iteration}."
                    )
                if not np.isclose(cce_gap, average_regret, atol=2e-8):
                    raise AssertionError(
                        f"CCE gap and external regret disagree in {game['game_id']} / {algorithm} / player {player + 1}."
                    )
                records.append({
                    "game_id": game["game_id"], "kind": game["kind"], "seed": game["seed"],
                    "algorithm": algorithm, "iteration": int(iteration), "player": player + 1,
                    "payoff_span": spans[player],
                    "average_strategy_action_1_probability": float(snapshot["average_strategies"][player][1]),
                    "average_external_regret": average_regret,
                    "expected_distribution_cce_gap": cce_gap, "cce_regret_bound": cce_bound,
                    "expected_distribution_ce_gap_diagnostic": float(snapshot["ce_gaps"][player]),
                    "sampled_distribution_cce_gap": float(snapshot["sampled_cce_gaps"][player]),
                    "sampled_distribution_ce_gap_diagnostic": float(snapshot["sampled_ce_gaps"][player]),
                    "joint_marginal_max_error": float(snapshot["joint_marginal_max_errors"][player]),
                })
        expected_product = np.einsum("i,j,k->ijk", *final["average_strategies"])
        summary.append({
            "game_id": game["game_id"], "kind": game["kind"], "algorithm": algorithm,
            "final_max_expected_cce_gap": float(final["max_cce_gap"]),
            "final_max_sampled_cce_gap": float(np.max(final["sampled_cce_gaps"])),
            "final_max_expected_ce_gap_diagnostic": float(np.max(final["ce_gaps"])),
            "final_max_sampled_ce_gap_diagnostic": float(np.max(final["sampled_ce_gaps"])),
            "final_expected_joint_mass": float(final["joint_distribution"].sum()),
            "final_sampled_joint_mass": float(final["sampled_joint_distribution"].sum()),
            "final_expected_joint_counts_sum": float(final["joint_counts"].sum()),
            "final_sampled_joint_counts_sum": int(final["sampled_joint_counts"].sum()),
            "final_max_expected_marginal_error": float(max(final["joint_marginal_max_errors"])),
            "final_expected_joint_vs_product_l1": float(np.sum(np.abs(final["joint_distribution"] - expected_product))),
            "final_sampled_joint_vs_product_l1": float(np.sum(np.abs(final["sampled_joint_distribution"] - expected_product))),
        })
    print(f"Completed {game_index}/{len(games)}: {game['game_id']}")

csv_path = CSV_DIR / "three_player_experiments.csv"
with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader(); writer.writerows(records)

joint_csv_path = CSV_DIR / "three_player_joint_distributions.csv"
with joint_csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(joint_records[0]))
    writer.writeheader(); writer.writerows(joint_records)

payoff_archive_path = CSV_DIR / "three_player_payoff_tensors.npz"
np.savez_compressed(payoff_archive_path, **payoff_archive)

summary_path = CSV_DIR / "three_player_summary.csv"
with summary_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)

# Three figures retain player-level trajectories without producing repetitive per-game files.
plot_specs = (
    ("three_player_average_strategies.png", "Average probability of action 1", "Average strategy — player {player}", "strategy"),
    ("three_player_cce_gaps.png", "Expected-distribution CCE gap", "Expected CCE gap — player {player}", "cce"),
    ("three_player_sampled_cce_gaps.png", "Sampled-distribution CCE gap", "Sampled CCE gap — player {player}", "sampled_cce"),
)
for filename, ylabel, panel_title, metric in plot_specs:
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for player, ax in enumerate(axes):
        for game in games:
            game_id = game["game_id"]
            for algorithm in ALGORITHMS:
                result = all_results[game_id][algorithm]
                if metric == "strategy":
                    values = [result["snapshots"][t]["average_strategies"][player][1] for t in CHECKPOINTS]
                    ax.plot(CHECKPOINTS, values, marker=".", markersize=2, label=f"{game_id} — {algorithm.upper()}")
                elif metric == "cce":
                    values = [max(result["snapshots"][t]["cce_gaps"][player], 1e-12) for t in CHECKPOINTS]
                    ax.plot(CHECKPOINTS, values, marker=".", markersize=2, label=f"{game_id} — {algorithm.upper()}")
                else:
                    values = [max(result["snapshots"][t]["sampled_cce_gaps"][player], 1e-12) for t in CHECKPOINTS]
                    ax.plot(CHECKPOINTS, values, marker=".", markersize=2, label=f"{game_id} — {algorithm.upper()}")
        if metric != "strategy":
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title.format(player=player + 1))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=5, ncol=2)
    axes[-1].set_xscale("log")
    axes[-1].set_xlabel("Iterations")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / filename, dpi=130)
    plt.close(fig)

config = {
    "iterations": N_ITERATIONS,
    "algorithms": list(ALGORITHMS),
    "checkpoints": CHECKPOINTS,
    "random_seeds": list(SEEDS),
    "games": [{"game_id": game["game_id"], "kind": game["kind"], "seed": game["seed"], "shape": list(game["payoffs"][0].shape)} for game in games],
    "payoff_generation": "three independent uniform[-1,1] payoff tensors for each seeded random game",
    "expected_joint_distribution": "sum of per-round product distributions of played mixed strategies, divided by iterations",
    "sampled_joint_distribution": "one independent seeded action draw per player per round, accumulated as integer joint counts",
    "sampling_seed": "fixed per game and shared by RM and RM+ for reproducible finite-sample diagnostics",
}
config_path = CSV_DIR / "three_player_experiment_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

report_lines = [
    "# Phase 6 — Three-player external-regret experiment",
    "",
    f"The experiment runs RM and RM+ for {N_ITERATIONS:,} rounds on two structured games and {len(SEEDS)} seeded random games. Each game supplies one finite payoff tensor per player, and every player updates from the same round's full-information expected payoffs against the other two current mixed strategies.",
    "",
    "Two joint tables are retained. The expected table adds each round's product distribution of mixed strategies and has fractional expected counts; its marginals match the players' average strategies. A separate fixed-seed draw samples one action for each player in each round and records integer realised counts, providing the empirical distribution of sampled profiles.",
    "",
    "For each player, the expected-distribution CCE gap is the best gain from one fixed action against the expected joint table; it equals that player's average external regret and is checked against the finite-horizon payoff-span bound. The sampled-distribution CCE gap is reported separately because finite sampling adds variation that is not part of the deterministic full-information regret update.",
    "",
    "The CE gap is reported only as a diagnostic. It permits a deviation that depends on the player's own recommendation; ordinary external-regret matching does not guarantee that this stronger gap vanishes. A small CE diagnostic on one game does not change the target of the method.",
    "",
    "For logarithmic gap plots, exact zero values are placed at a plotting floor of 1e-12; the CSV files retain the unmodified zero values.",
    "",
    "In a general three-player game, the two-player zero-sum linear-programming construction does not compute a Nash equilibrium. General-sum Nash equilibria can require irrational probabilities, and computing one in general finite games is PPAD-complete; the empirical CCE gap is therefore the correct no-regret target measured here.",
    "",
    "## Final checkpoint",
]
for item in summary:
    report_lines.append(
        f"- {item['game_id']} / {item['algorithm']}: expected-distribution CCE gap = {item['final_max_expected_cce_gap']:.6g}; "
        f"sampled-distribution CCE gap = {item['final_max_sampled_cce_gap']:.6g}; "
        f"expected CE-gap diagnostic = {item['final_max_expected_ce_gap_diagnostic']:.6g}; "
        f"expected/sample table masses = {item['final_expected_joint_mass']:.12f}/{item['final_sampled_joint_mass']:.12f}; "
        f"sampled count total = {item['final_sampled_joint_counts_sum']}; "
        f"expected joint-vs-product L1 = {item['final_expected_joint_vs_product_l1']:.6g}."
    )
report = "\n".join(report_lines) + "\n"
report_path = CSV_DIR / "three_player_interpretation.md"
report_path.write_text(report, encoding="utf-8")

print("\nPHASE 6 EXPERIMENT: PASS")
print(f"Games: {len(games)} (2 structured, {len(SEEDS)} seeded random)")
print(f"Iterations per algorithm and game: {N_ITERATIONS:,}")
print(f"Saved per-player checkpoint records: {len(records)}")
print(f"Raw player results: {csv_path}")
print(f"Joint distributions: {joint_csv_path}")
print(f"Payoff tensors: {payoff_archive_path}")
print(f"Summary: {summary_path}")
print(f"Configuration: {config_path}")
print(f"Interpretation: {report_path}")
print(f"Figures: {FIGURE_DIR}")
