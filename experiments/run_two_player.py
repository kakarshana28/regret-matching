from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from rm.dynamics import run_self_play
from rm.games import (
    biased_matching_pennies,
    generate_random_zero_sum_game,
    standard_rps,
)
from rm.metrics import payoff_span
from rm.solvers import solve_zero_sum_lp


# One fixed configuration controls every run and is saved beside the results.
N_ITERATIONS = 10_000
SEEDS_PER_SIZE = 8
SIZES = (3, 5, 8)
BASE_SEED = 20261222
ALGORITHMS = ("rm", "rm_plus")
CHECKPOINTS = np.unique(
    np.geomspace(10, N_ITERATIONS, num=13).round().astype(int)
).tolist()

csv_dir = PROJECT / "results" / "csv"
figure_dir = PROJECT / "results" / "figures"
csv_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)

games = [
    {
        "game_id": "standard_rps",
        "kind": "sanity",
        "seed": "",
        "matrix": standard_rps(),
    },
    {
        "game_id": "biased_2x2",
        "kind": "biased",
        "seed": "",
        "matrix": biased_matching_pennies(),
    },
]

for size in SIZES:
    for offset in range(SEEDS_PER_SIZE):
        seed = BASE_SEED + size * 100 + offset
        games.append(
            {
                "game_id": f"random_{size}x{size}_seed_{seed}",
                "kind": "random",
                "seed": seed,
                "matrix": generate_random_zero_sum_game(size, size, seed=seed),
            }
        )

random_games = [game for game in games if game["kind"] == "random"]
if len(random_games) < 20:
    raise AssertionError("The experiment set must contain at least 20 seeded random games.")

all_records = []
selected_ids = {
    random_games[0]["game_id"],
    random_games[8]["game_id"],
    random_games[16]["game_id"],
}

for game_index, game in enumerate(games, start=1):
    matrix = game["matrix"]
    n_rows, n_cols = matrix.shape
    delta = payoff_span(matrix)

    # The LP solution supplies a reference point; it is not used to update either algorithm.
    equilibrium = solve_zero_sum_lp(matrix)
    if equilibrium["duality_gap"] > 1e-7:
        raise AssertionError(f"LP reference failed for {game['game_id']}.")
    if game["kind"] == "random":
        uniform_row = np.full(n_rows, 1.0 / n_rows)
        uniform_column = np.full(n_cols, 1.0 / n_cols)
        nonuniform = (
            not np.allclose(equilibrium["row_strategy"], uniform_row, atol=1e-5)
            or not np.allclose(equilibrium["column_strategy"], uniform_column, atol=1e-5)
        )
        if not nonuniform:
            raise AssertionError(f"Seeded random game {game['game_id']} has a uniform LP equilibrium.")

    for algorithm in ALGORITHMS:
        result = run_self_play(
            matrix,
            N_ITERATIONS,
            algorithm=algorithm,
            checkpoints=CHECKPOINTS,
        )

        for iteration, snapshot in result["snapshots"].items():
            all_records.append(
                {
                    "game_id": game["game_id"],
                    "kind": game["kind"],
                    "seed": game["seed"],
                    "n_rows": n_rows,
                    "n_cols": n_cols,
                    "payoff_span_delta": delta,
                    "algorithm": algorithm,
                    "iteration": iteration,
                    "exploitability": snapshot["exploitability"],
                    "row_average_external_regret": snapshot["row_average_external_regret"],
                    "column_average_external_regret": snapshot["column_average_external_regret"],
                    "lp_value": equilibrium["value"],
                    "lp_exploitability": equilibrium["duality_gap"],
                    "averaging_scheme": result["averaging_scheme"],
                }
            )

    print(f"Completed {game_index}/{len(games)}: {game['game_id']} ({n_rows}x{n_cols})")

# CSV stores each game, algorithm, and log-spaced checkpoint as a separate observation.
csv_path = csv_dir / "two_player_experiments.csv"
fieldnames = list(all_records[0].keys())
with csv_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_records)

config = {
    "iterations": N_ITERATIONS,
    "sizes": list(SIZES),
    "seeds_per_size": SEEDS_PER_SIZE,
    "base_seed": BASE_SEED,
    "random_game_count": len(random_games),
    "random_game_seeds": [
        {
            "game_id": game["game_id"],
            "seed": game["seed"],
            "shape": list(game["matrix"].shape),
        }
        for game in random_games
    ],
    "algorithms": list(ALGORITHMS),
    "checkpoints": CHECKPOINTS,
    "averaging_scheme": "uniform arithmetic average of strategies actually played for both RM and RM+",
    "random_matrix_distribution": "independent standard normal entries from numpy.default_rng(seed)",
}
config_path = csv_dir / "two_player_experiment_config.json"
config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

# Aggregate only across the 24 random games; RPS and the biased game remain separate sanity cases.
random_records = [row for row in all_records if row["kind"] == "random"]
summary = {}
for algorithm in ALGORITHMS:
    by_iteration = {}
    for checkpoint in CHECKPOINTS:
        values = [
            row["exploitability"]
            for row in random_records
            if row["algorithm"] == algorithm and row["iteration"] == checkpoint
        ]
        by_iteration[checkpoint] = {
            "median": float(np.median(values)),
            "q25": float(np.percentile(values, 25)),
            "q75": float(np.percentile(values, 75)),
        }
    summary[algorithm] = by_iteration

# Median with an interquartile spread band on logarithmic axes.
fig, ax = plt.subplots(figsize=(9, 6))
x_values = np.asarray(CHECKPOINTS, dtype=float)
for algorithm in ALGORITHMS:
    median = np.asarray([summary[algorithm][t]["median"] for t in CHECKPOINTS])
    q25 = np.asarray([summary[algorithm][t]["q25"] for t in CHECKPOINTS])
    q75 = np.asarray([summary[algorithm][t]["q75"] for t in CHECKPOINTS])
    ax.plot(x_values, np.maximum(median, 1e-12), marker="o", label=f"{algorithm.upper()} median")
    ax.fill_between(
        x_values,
        np.maximum(q25, 1e-12),
        np.maximum(q75, 1e-12),
        alpha=0.18,
    )

# This is a slope guide, anchored at the RM median endpoint, not a theoretical upper bound.
rm_endpoint = max(summary["rm"][CHECKPOINTS[-1]]["median"], 1e-12)
slope_guide = rm_endpoint * np.sqrt(CHECKPOINTS[-1] / x_values)
ax.plot(x_values, slope_guide, linestyle="--", label=r"$1/\sqrt{T}$ slope guide")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Iterations")
ax.set_ylabel("Exploitability of the average strategy pair")
ax.set_title("Two-player zero-sum games: median exploitability across 24 seeded games")
ax.grid(True, which="both", alpha=0.25)
ax.legend()
fig.tight_layout()
median_plot = figure_dir / "two_player_exploitability_median.png"
fig.savefig(median_plot, dpi=180)
plt.show()
plt.close(fig)

# Individual curves expose cases hidden by the aggregate median.
fig, ax = plt.subplots(figsize=(9, 6))
for game_id in sorted(selected_ids):
    for algorithm in ALGORITHMS:
        rows = [
            row for row in random_records
            if row["game_id"] == game_id and row["algorithm"] == algorithm
        ]
        rows.sort(key=lambda item: item["iteration"])
        ax.plot(
            [row["iteration"] for row in rows],
            [max(row["exploitability"], 1e-12) for row in rows],
            marker=".",
            label=f"{game_id} — {algorithm.upper()}",
        )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Iterations")
ax.set_ylabel("Exploitability of the average strategy pair")
ax.set_title("Individual seeded-game trajectories")
ax.grid(True, which="both", alpha=0.25)
ax.legend(fontsize=8)
fig.tight_layout()
individual_plot = figure_dir / "two_player_exploitability_individual.png"
fig.savefig(individual_plot, dpi=180)
plt.show()
plt.close(fig)

# Report descriptive counts only; the experiment does not establish a universal speed ranking.
final_rm = {
    row["game_id"]: row["exploitability"]
    for row in random_records
    if row["algorithm"] == "rm" and row["iteration"] == N_ITERATIONS
}
final_plus = {
    row["game_id"]: row["exploitability"]
    for row in random_records
    if row["algorithm"] == "rm_plus" and row["iteration"] == N_ITERATIONS
}
plus_lower = sum(final_plus[key] < final_rm[key] for key in final_rm)
ties = sum(np.isclose(final_plus[key], final_rm[key]) for key in final_rm)
rm_lower = len(final_rm) - plus_lower - ties

print("\nEXPERIMENT SUMMARY")
print(f"Seeded random games: {len(random_games)} across sizes {SIZES}")
print(f"Iterations per algorithm and game: {N_ITERATIONS}")
print(f"Log-spaced checkpoints: {CHECKPOINTS}")
print(f"RM+ has lower final exploitability: {plus_lower}/{len(final_rm)}")
print(f"RM has lower final exploitability: {rm_lower}/{len(final_rm)}")
print(f"Numerical ties at final checkpoint: {ties}/{len(final_rm)}")
print(
    "Median final exploitability — RM: "
    f"{np.median(list(final_rm.values())):.6g}; RM+: "
    f"{np.median(list(final_plus.values())):.6g}"
)
print("These counts are descriptive for this fixed seed set; they do not establish a universal ranking.")

comparison_path = PROJECT / "results" / "csv" / "two_player_comparison.md"
comparison_text = (
    "# Two-player experiment comparison\n\n"
    f"The experiment runs RM and RM+ for {N_ITERATIONS:,} iterations on {len(random_games)} "
    f"seeded random zero-sum games with sizes {SIZES}, using {SEEDS_PER_SIZE} seeds per size. "
    f"Both algorithms use the same uniform arithmetic average of the strategies actually played. "
    f"At the final checkpoint, RM+ has lower average-pair exploitability on {plus_lower} of "
    f"{len(final_rm)} games, RM is lower on {rm_lower}, and {ties} are numerical ties. "
    f"The median final exploitability is {np.median(list(final_rm.values())):.8g} for RM "
    f"and {np.median(list(final_plus.values())):.8g} for RM+.\n\n"
    "These results describe this fixed seed set and iteration budget; they do not establish a "
    "universal speed ranking. The log-log figure reports the median and interquartile spread "
    "across games, while the individual-game figure shows variation hidden by the median.\n\n"
    "RM+ clamps each action's cumulative update state at zero. An action with negative accumulated "
    "regret therefore loses its earlier negative balance; if later instantaneous regret becomes "
    "positive, that action can regain positive probability without first repaying the discarded "
    "negative balance. Plain RM retains the negative balance, so later gains must offset it before "
    "the action receives positive probability."
)
comparison_path.write_text(comparison_text, encoding="utf-8")
print(f"Written comparison: {comparison_path}")
print(f"Raw results: {csv_path}")
print(f"Configuration: {config_path}")
print(f"Median plot: {median_plot}")
print(f"Individual plot: {individual_plot}")
