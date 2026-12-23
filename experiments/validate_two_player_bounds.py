from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from rm.games import biased_matching_pennies, generate_random_zero_sum_game, standard_rps
from rm.metrics import payoff_span

N_ITERATIONS = 10_000
ALGORITHMS = ("rm", "rm_plus")
CHECKPOINTS = np.unique(np.geomspace(10, N_ITERATIONS, num=13).round().astype(int)).tolist()
CSV_DIR = PROJECT / "results" / "csv"
FIGURE_DIR = PROJECT / "results" / "figures"
CSV_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = CSV_DIR / "two_player_experiment_config.json"
if not CONFIG_PATH.is_file():
    raise FileNotFoundError(f"Run Step 28 first; missing {CONFIG_PATH}.")
config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
if config.get("iterations") != N_ITERATIONS or config.get("random_game_count") != 24:
    raise AssertionError("Phase 3 configuration does not match the fixed 24-game, 10,000-iteration design.")

games = [
    {"game_id": "standard_rps", "matrix": standard_rps()},
    {"game_id": "biased_2x2", "matrix": biased_matching_pennies()},
]
for item in config["random_game_seeds"]:
    rows, cols = item["shape"]
    games.append({"game_id": item["game_id"], "matrix": generate_random_zero_sum_game(rows, cols, seed=int(item["seed"]))})
if len(games) != 26:
    raise AssertionError(f"Expected 26 total games, found {len(games)}.")


def audit_run(matrix, algorithm, checkpoints):
    """Replay the same simultaneous RM/RM+ update while retaining every regret value."""
    n_rows, n_cols = matrix.shape
    x = np.full(n_rows, 1.0 / n_rows)
    y = np.full(n_cols, 1.0 / n_cols)
    row_state = np.zeros(n_rows)
    col_state = np.zeros(n_cols)
    raw_row = np.zeros(n_rows)
    raw_col = np.zeros(n_cols)
    row_history = np.zeros(N_ITERATIONS)
    col_history = np.zeros(N_ITERATIONS)
    row_sum = np.zeros(n_rows)
    col_sum = np.zeros(n_cols)
    snapshots = {}
    wanted = set(checkpoints)

    for t in range(1, N_ITERATIONS + 1):
        row_sum += x
        col_sum += y
        row_pure = matrix @ y
        col_pure = -(matrix.T @ x)
        value = float(x @ row_pure)
        row_regret = row_pure - value
        col_regret = col_pure + value
        raw_row += row_regret
        raw_col += col_regret
        row_history[t - 1] = max(0.0, float(np.max(raw_row)))
        col_history[t - 1] = max(0.0, float(np.max(raw_col)))

        if algorithm == "rm":
            row_state += row_regret
            col_state += col_regret
        else:
            row_state = np.maximum(row_state + row_regret, 0.0)
            col_state = np.maximum(col_state + col_regret, 0.0)

        row_positive = np.maximum(row_state, 0.0)
        col_positive = np.maximum(col_state, 0.0)
        row_total = float(row_positive.sum())
        col_total = float(col_positive.sum())
        x = row_positive / row_total if row_total > 0 else np.full(n_rows, 1.0 / n_rows)
        y = col_positive / col_total if col_total > 0 else np.full(n_cols, 1.0 / n_cols)

        if t in wanted:
            x_bar = row_sum / t
            y_bar = col_sum / t
            gap = float(np.max(matrix @ y_bar) - np.min(x_bar @ matrix))
            snapshots[t] = {
                "exploitability": max(0.0, gap),
                "row_average_external_regret": row_history[t - 1] / t,
                "column_average_external_regret": col_history[t - 1] / t,
            }
    return row_history, col_history, snapshots


# Verify the streamlined audit loop against the maintained library before using it at scale.
from rm.dynamics import run_self_play
for check_game in games[:3]:
    for check_algorithm in ALGORITHMS:
        fast = audit_run(check_game["matrix"], check_algorithm, [10, 100, 500])
        reference = run_self_play(check_game["matrix"], 500, algorithm=check_algorithm, checkpoints=[10, 100, 500])
        assert np.allclose(fast[0][:500], reference["row_regret_history"], atol=1e-10)
        assert np.allclose(fast[1][:500], reference["column_regret_history"], atol=1e-10)
        for t in [10, 100, 500]:
            assert np.isclose(fast[2][t]["exploitability"], reference["snapshots"][t]["exploitability"], atol=1e-10)

checkpoint_rows = []
regret_curves = []
bound_curves = []
exploitability_rows = []
checks = 0
for game_index, game in enumerate(games, start=1):
    matrix = game["matrix"]
    n_rows, n_cols = matrix.shape
    delta = payoff_span(matrix)
    rounds = np.arange(1, N_ITERATIONS + 1, dtype=float)
    row_bound = delta * np.sqrt(n_rows * rounds)
    col_bound = delta * np.sqrt(n_cols * rounds)
    for algorithm in ALGORITHMS:
        row_history, col_history, snapshots = audit_run(matrix, algorithm, CHECKPOINTS)
        tolerance_row = 1e-9 * np.maximum(1.0, row_bound)
        tolerance_col = 1e-9 * np.maximum(1.0, col_bound)
        row_bad = np.flatnonzero(row_history > row_bound + tolerance_row)
        col_bad = np.flatnonzero(col_history > col_bound + tolerance_col)
        checks += 2 * N_ITERATIONS
        if row_bad.size:
            raise AssertionError(f"Row bound failed for {game['game_id']} / {algorithm} at t={row_bad[0] + 1}.")
        if col_bad.size:
            raise AssertionError(f"Column bound failed for {game['game_id']} / {algorithm} at t={col_bad[0] + 1}.")
        regret_curves.extend([row_history, col_history])
        bound_curves.extend([row_bound, col_bound])
        for t, snapshot in snapshots.items():
            expl_bound = delta * (np.sqrt(n_rows) + np.sqrt(n_cols)) / np.sqrt(t)
            expl = snapshot["exploitability"]
            if expl > expl_bound + 1e-8 * max(1.0, expl_bound):
                raise AssertionError(f"Exploitability bound failed for {game['game_id']} / {algorithm} at t={t}.")
            if expl > snapshot["row_average_external_regret"] + snapshot["column_average_external_regret"] + 1e-8:
                raise AssertionError(f"Exploitability/regret inequality failed for {game['game_id']} / {algorithm} at t={t}.")
            checkpoint_rows.append({
                "game_id": game["game_id"], "algorithm": algorithm, "iteration": t,
                "n_rows": n_rows, "n_cols": n_cols, "payoff_span_delta": delta,
                "row_average_external_regret": snapshot["row_average_external_regret"],
                "row_proven_average_regret_bound": delta * np.sqrt(n_rows / t),
                "column_average_external_regret": snapshot["column_average_external_regret"],
                "column_proven_average_regret_bound": delta * np.sqrt(n_cols / t),
                "measured_exploitability": expl,
                "proven_exploitability_bound": expl_bound,
            })
            exploitability_rows.append((t, expl, expl_bound))
    print(f"Audited {game_index}/{len(games)}: {game['game_id']}")

checkpoint_csv = CSV_DIR / "phase5_bound_checkpoints.csv"
with checkpoint_csv.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(checkpoint_rows[0]))
    writer.writeheader(); writer.writerows(checkpoint_rows)

measured = np.asarray(regret_curves)
bounds = np.asarray(bound_curves)
median_regret = np.median(measured, axis=0)
q25_regret, q75_regret = np.percentile(measured, [25, 75], axis=0)
median_bound = np.median(bounds, axis=0)
fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(rounds, median_regret, label="Median measured max regret")
ax.fill_between(rounds, q25_regret, q75_regret, alpha=0.18, label="Interquartile spread")
ax.plot(rounds, median_bound, linestyle="--", label=r"Median proven bound $\Delta\sqrt{KT}$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Iterations"); ax.set_ylabel("Cumulative external regret")
ax.set_title("Measured external regret against the proven bound")
ax.grid(True, which="both", alpha=0.25); ax.legend(); fig.tight_layout()
regret_plot = FIGURE_DIR / "phase5_regret_vs_bound.png"
fig.savefig(regret_plot, dpi=180); plt.close(fig)

expl_values = np.asarray([[r[1] for r in exploitability_rows if r[0] == t] for t in CHECKPOINTS])
expl_bounds = np.asarray([[r[2] for r in exploitability_rows if r[0] == t] for t in CHECKPOINTS])
med_expl = np.median(expl_values, axis=1)
q25_expl, q75_expl = np.percentile(expl_values, [25, 75], axis=1)
med_expl_bound = np.median(expl_bounds, axis=1)
fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(CHECKPOINTS, med_expl, marker="o", label="Median measured exploitability")
ax.fill_between(CHECKPOINTS, q25_expl, q75_expl, alpha=0.18, label="Interquartile spread")
ax.plot(CHECKPOINTS, med_expl_bound, marker=".", linestyle="--", label=r"Median theorem bound $\Delta(\sqrt{n}+\sqrt{m})/\sqrt{T}$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Iterations"); ax.set_ylabel("Exploitability of the average strategy pair")
ax.set_title("Measured exploitability against the regret-based upper bound")
ax.grid(True, which="both", alpha=0.25); ax.legend(); fig.tight_layout()
exploitability_plot = FIGURE_DIR / "phase5_exploitability_vs_bound.png"
fig.savefig(exploitability_plot, dpi=180); plt.close(fig)

ratios = [bound[-1] / value[-1] for value, bound in zip(measured, bounds) if value[-1] > 0]
zeros = sum(value[-1] == 0.0 for value in measured)
report = (
    "# Phase 5 — Proof checks against experiments\n\n"
    f"The audit reruns the two reference games and the same {len(config['random_game_seeds'])} seeded games from Phase 3. "
    f"Both RM and RM+ are checked at every round for {N_ITERATIONS:,} iterations. "
    f"The row and column regret bounds pass {checks:,} player-round checks, and the exploitability bound passes "
    f"all {len(checkpoint_rows):,} saved algorithm-game-checkpoint checks.\n\n"
    "The regret figure compares median cumulative external regret with the median payoff-span bound; the shaded band gives the interquartile spread. The exploitability figure compares the measured average-pair gap with its game-specific theorem bound. The CSV retains each game's own payoff span and action counts, so the aggregate figures do not hide the actual per-run tests.\n\n"
    "The bound is loose because it uses the full payoff span for every action and round, sums a worst-case squared increment across all actions, and replaces the largest positive coordinate by the full Euclidean norm. These steps ignore payoff-specific structure and cancellation in the realised sequence. RM+ is checked using raw cumulative external regret, not its clipped update state.\n\n"
    f"At the final iteration, {zeros} of {len(measured)} player-run trajectories have zero measured positive external regret. "
    + (f"Among nonzero final observations, the median ratio of proven bound to measured regret is {float(np.median(ratios)):.3g}.\n" if ratios else "All final measured regrets are zero.\n")
)
report_path = CSV_DIR / "phase5_bound_interpretation.md"
report_path.write_text(report, encoding="utf-8")
print("\nPHASE 5 AUDIT: PASS")
print(f"Player-round regret-bound checks: {checks:,}")
print(f"Checkpoint exploitability checks: {len(checkpoint_rows):,}")
print(f"Regret figure: {regret_plot}")
print(f"Exploitability figure: {exploitability_plot}")
print(f"Checkpoint records: {checkpoint_csv}")
print(f"Interpretation: {report_path}")
