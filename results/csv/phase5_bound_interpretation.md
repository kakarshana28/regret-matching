# Phase 5 — Proof checks against experiments

The audit reruns the two reference games and the same 24 seeded games from Phase 3. Both RM and RM+ are checked at every round for 10,000 iterations. The row and column regret bounds pass 1,040,000 player-round checks, and the exploitability bound passes all 676 saved algorithm-game-checkpoint checks.

The regret figure compares median cumulative external regret with the median payoff-span bound; the shaded band gives the interquartile spread. The exploitability figure compares the measured average-pair gap with its game-specific theorem bound. The CSV retains each game's own payoff span and action counts, so the aggregate figures do not hide the actual per-run tests.

The bound is loose because it uses the full payoff span for every action and round, sums a worst-case squared increment across all actions, and replaces the largest positive coordinate by the full Euclidean norm. These steps ignore payoff-specific structure and cancellation in the realised sequence. RM+ is checked using raw cumulative external regret, not its clipped update state.

At the final iteration, 4 of 104 player-run trajectories have zero measured positive external regret. Among nonzero final observations, the median ratio of proven bound to measured regret is 34.9.
