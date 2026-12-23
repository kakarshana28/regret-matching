# Phase 5 and Phase 6 executed artifacts

The outputs were generated from the supplied project's update rules and fixed seed conventions. The complete Colab notebook contains the same scripts as executable `%%writefile` cells.

## Phase 5 — Proof checks against two-player experiments
- Replayed the two reference games and the same 24 seeded games from Step 28.
- RM and RM+ each ran for 10,000 rounds.
- **1,040,000 player-round regret-bound checks passed.**
- **676 exploitability-bound checkpoint checks passed.**
- The streamlined audit was parity-checked against `run_self_play` for three games and both algorithms before the full replay.

Files:
- `results/csv/phase5_bound_checkpoints.csv`
- `results/csv/phase5_bound_interpretation.md`
- `results/figures/phase5_regret_vs_bound.png`
- `results/figures/phase5_exploitability_vs_bound.png`

## Phase 6 — Three-player extension
- Two structured games: coordination and congestion.
- Three seeded random games: 20261222, 20261223, and 20261224.
- RM and RM+ each ran for 50,000 rounds per game.
- **26 tests passed in the complete repository suite**, including seven focused three-player tests.
- **450 per-player checkpoint records** and **1,200 three-dimensional joint-profile records** were saved.

Two joint tables are retained. The expected table sums each round's product distribution from the three played mixed strategies; its fractional entries are expected counts and its marginals match the time-average strategies. A separate fixed-seed draw samples one action per player per round and records integer realised joint counts. The expected-distribution CCE gap is checked against external regret; the sampled-distribution CCE gap is reported separately as a finite-sampling diagnostic.

The optional CE gap is a diagnostic. Ordinary external-regret matching targets CCE and does not guarantee the stronger recommendation-dependent CE condition. Exact zero gaps are floored at `1e-12` only for logarithmic plots; the CSV files retain exact zero values.

Files:
- `src/rm/three_player.py`
- `tests/test_three_player.py`
- `experiments/run_three_player.py`
- `experiments/validate_two_player_bounds.py`
- `results/csv/phase5_bound_checkpoints.csv`
- `results/csv/phase5_bound_interpretation.md`
- `results/csv/three_player_experiments.csv`
- `results/csv/three_player_joint_distributions.csv`
- `results/csv/three_player_payoff_tensors.npz`
- `results/csv/three_player_summary.csv`
- `results/csv/three_player_experiment_config.json`
- `results/csv/three_player_interpretation.md`
- `results/figures/three_player_average_strategies.png`
- `results/figures/three_player_cce_gaps.png`
- `results/figures/three_player_sampled_cce_gaps.png`
