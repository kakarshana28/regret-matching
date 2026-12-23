# Regret Matching and Equilibrium Convergence

A computational study of two-player zero-sum games and three-player coarse correlated equilibrium using full-information **Regret Matching (RM)** and **Regret Matching+ (RM+)**.

## Project scope

The repository implements and tests the project through Phases 0–6:

1. **Two-player zero-sum matrix games:** RM and RM+ run on rock–paper–scissors, a biased 2×2 reference game, and 24 seeded random games (eight each at 3×3, 5×5, and 8×8), for 10,000 iterations per algorithm and game.
2. **Regret and exploitability bounds:** The payoff-span external-regret bound and its two-player zero-sum exploitability consequence are checked against full trajectories and saved checkpoints.
3. **Three-player general-sum games:** RM and RM+ run on two structured games (coordination and congestion) and three seeded random 2×2×2 games, for 50,000 iterations per algorithm and game. The evaluation measures the coarse correlated equilibrium (CCE) gap of the expected and sampled joint distributions separately.

The project does not implement counterfactual regret minimisation (CFR) for extensive-form games. That remains outside the completed scope of this repository snapshot.

## Repository layout

```text
regret-matching/
├── README.md
├── NOTES.md
├── environment.yml
├── .github/workflows/ci.yml
├── docs/.gitkeep
├── src/rm/
│   ├── games.py
│   ├── regret.py
│   ├── metrics.py
│   ├── solvers.py
│   ├── dynamics.py
│   └── three_player.py
├── experiments/
│   ├── run_two_player.py
│   ├── validate_two_player_bounds.py
│   └── run_three_player.py
├── tests/
├── proofs/
│   ├── regret_bound.tex
│   └── exploitability.tex
└── results/
    ├── csv/
    └── figures/
```

## Environment, tests, and reproducibility

`environment.yml` specifies Python 3.12 and the NumPy, SciPy, Matplotlib, and pytest dependencies. The reference Colab session used Python 3.13.18 and `BASE_SEED = 20261222`; the Python minor-version difference is recorded rather than hidden.

The package uses a `src/` layout. Set `PYTHONPATH=src` before running tests or scripts from the repository root:

```bash
conda env create -f environment.yml
conda activate regret-matching
export PYTHONPATH=src
python -m pytest -q
```

The GitHub Actions workflow at `.github/workflows/ci.yml` sets `PYTHONPATH: src` and runs `python -m pytest -q`, which collects the full test suite. The reconstructed project suite passed locally with **26 tests** on Python 3.13.18 using that import-path setting. The hosted workflow passed on commit `4dba20c` (31 seconds, `ubuntu-latest`, Python 3.12). The final documentation and release commit will require a new hosted workflow run.

The `docs/.gitkeep` file keeps the `docs/` directory in a fresh clone because `tests/test_setup.py` checks that directory's presence.

Run the experiments in this order. The Phase 5 audit reads the configuration written by the two-player experiment, so the first command must run before the second:

```bash
PYTHONPATH=src python experiments/run_two_player.py
PYTHONPATH=src python experiments/validate_two_player_bounds.py
PYTHONPATH=src python experiments/run_three_player.py
```

Each script writes its numerical records under `results/csv/` and figures under `results/figures/`. The fixed seed sets and iteration counts are stored in the corresponding JSON configuration files.

## Mathematical conventions

- Each two-player payoff matrix `M` stores the row player's payoff; the column player's payoff is `-M.T`.
- Every round uses full-information expected payoffs for all pure actions against the opponents' current mixed strategies. All players calculate their regret vectors before any player advances to the next strategy.
- Plain RM forms its next strategy from the positive part of raw cumulative external regret. RM+ clamps its cumulative update state at zero after each round.
- Both algorithms use the same uniform arithmetic average of the strategies actually played. Exploitability is evaluated on this average pair, not on the last current strategies.
- Raw external regret is computed from the unclamped instantaneous regret sequence, including for RM+; the clamped RM+ update state is not substituted for external regret.
- In the three-player runs, the expected joint distribution is the time-average of each round's product mixed-strategy distribution. The sampled joint distribution separately counts seeded realised action profiles. Sampled actions do not enter the full-information regret update.

For payoff span `Delta = U - L` and a player with `K` actions, the checked external-regret bound is `Regret_T <= Delta * sqrt(K*T)`. For an `n x m` two-player zero-sum game, the average-pair exploitability bound is `Delta * (sqrt(n) + sqrt(m)) / sqrt(T)`.

## Reported results

### Two-player zero-sum experiments (`T = 10,000`)

The two reference games are rock–paper–scissors and the biased 2×2 game. The comparison pool contains 24 seeded random zero-sum games: eight each at 3×3, 5×5, and 8×8.

- At the final checkpoint, RM+ has lower average-pair exploitability in **20 of 24** random games, RM in **0**, and **4** are numerical ties under the configured floating-point tolerance.
- Median final exploitability is **0.0091379485** for RM and **0.0029025557** for RM+.
- The Phase 5 audit checks **1,040,000** player-round regret inequalities and **676** exploitability-bound checkpoints, with **zero violations**.
- Four of the 104 player-algorithm-game trajectories have zero measured positive external regret at the final iteration. Among nonzero final observations, the median ratio of the proven bound to measured regret is **34.9**.

These results describe the fixed 24-game seed set and the 10,000-iteration budget; they do not establish a universal ranking of RM and RM+.

### Three-player extension (`T = 50,000`)

The three-player set contains two structured games (coordination and congestion) and three seeded random games. Each of the five games has one 2×2×2 payoff tensor per player; both algorithms run on every game, giving ten runs.

- The expected-distribution CCE gap is the best fixed-action deviation gain against the expected joint distribution. Its largest final value across the ten runs is **1.74514 × 10⁻⁵**.
- The sampled-distribution CCE gap is calculated from seeded realised action counts and has a largest final value of **0.0036**.
- The expected and sampled tables are kept separate because finite action sampling introduces variation that does not enter the deterministic full-information regret updates.
- The CE gap is diagnostic only. External regret controls fixed deviations and targets CCE; it does not guarantee the recommendation-dependent CE condition or Nash equilibrium in general-sum games.

## Output files

Key numerical results include:

- `results/csv/two_player_experiments.csv`
- `results/csv/two_player_experiment_config.json`
- `results/csv/two_player_comparison.md`
- `results/csv/phase5_bound_checkpoints.csv`
- `results/csv/phase5_bound_interpretation.md`
- `results/csv/three_player_experiments.csv`
- `results/csv/three_player_joint_distributions.csv`
- `results/csv/three_player_summary.csv`
- `results/csv/three_player_payoff_tensors.npz`
- `results/csv/three_player_interpretation.md`

Key figures include the two-player median exploitability curve, the Phase 5 regret and exploitability bound comparisons, and the three-player expected and sampled CCE-gap curves in `results/figures/`.

## Limitations

The two-player empirical comparison uses 24 seeded random games and a fixed 10,000-round budget. The three-player extension uses five games and a fixed 50,000-round budget. Those results apply to the selected payoff instances, seeds, update conventions, and stopping times.

The expected three-player joint table is a mixture of product mixed-strategy distributions; it is not obtained by multiplying the players' time-averaged marginal strategies. The sampled joint table records realised actions and can differ from the expected table at finite sample sizes. A plotting floor of `1e-12` is applied only to exact zero values on logarithmic figures; raw CSV values remain unchanged.

The project studies simultaneous full-information play in finite games. It does not claim convergence of the last-iterate strategy and does not include CFR or a Kuhn-poker implementation.
