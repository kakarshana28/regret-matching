# Regret Matching and Equilibrium Convergence

*A computational study of two-player zero-sum games and three-player coarse correlated equilibrium*

## Abstract

I implement full-information Regret Matching (RM) and Regret Matching+ (RM+) and compare their average-strategy behaviour in finite games. For two-player zero-sum matrix games, I state a payoff-span regret bound and derive the corresponding exploitability bound, then check both inequalities against complete seeded trajectories. I extend the update rule to three-player games and measure the coarse correlated equilibrium (CCE) gap of the expected and sampled joint distributions separately. The experiments support the stated finite-horizon bounds on the tested games; the RM/RM+ comparison remains descriptive for the selected seeds and budgets.

## 1. Introduction

Regret minimisation updates a player's strategy using the payoff difference between each pure action and the mixed strategy actually played. A small average external regret limits the gain from replacing the sequence of decisions with one fixed action chosen in hindsight (Cesa-Bianchi & Lugosi, 2006).

This project studies two connected questions. First, how do RM and RM+ compare when both players repeatedly play finite zero-sum matrix games? Second, what equilibrium condition can external-regret minimisation support when the game has three players and is not zero-sum?

I keep the comparison tied to explicit conventions: full-information expected payoffs, simultaneous updates, a uniform arithmetic average of strategies actually played, fixed random seeds, and finite iteration budgets. These choices prevent changes in averaging or payoff signs from being mistaken for algorithmic effects.

## 2. Game model and definitions

For a two-player zero-sum game, the matrix $M \in \mathbb{R}^{n \times m}$ stores the row player's payoff. The column player's payoff is $-M^\top$. At round $t$, the row and column players choose mixed strategies $x_t$ and $y_t$, and the expected payoff to the row player is $g_t = x_t^\top M y_t$.

External regret measures, in payoff units over $T$ rounds, the gain from replacing the played sequence with the single best fixed pure action in hindsight. For a player with $K$ actions and instantaneous regret $r_t(a)$,

$$\mathrm{Regret}_T = \max_a \sum_{t=1}^{T} r_t(a).$$

The payoff span $\Delta = U-L$ bounds each instantaneous regret in absolute value when every pure-action expected payoff lies in $[L,U]$.

Exploitability evaluates the average strategy pair rather than the last current strategies. For average strategies $\bar{x}$ and $\bar{y}$,

$$\mathrm{Expl}(\bar{x},\bar{y}) = \max_i (M\bar{y})_i - \min_j (\bar{x}^\top M)_j.$$

In a zero-sum game, this gap equals the sum of the two players' average external regrets. For three players, each payoff tensor stores one payoff for every joint action profile. The expected joint distribution is the time-average of the product mixed-strategy distributions played at each round; the sampled joint table instead counts realised action profiles. A CCE gap measures the best gain from one fixed action against the joint distribution. A CE deviation may depend on the player's recommendation, so CE imposes a stronger condition. Hart and Mas-Colell (2000) study a regret-matching procedure using recommendation-dependent regret; the present three-player experiment measures the fixed-deviation CCE condition, not that stronger CE procedure.

## 3. Algorithms and implementation conventions

At each round, every player computes the expected payoff of each pure action against the other players' current mixed strategies. Instantaneous regret subtracts the payoff of the mixed strategy actually played. All players calculate their regret vectors before any player advances to the next strategy, so the update is simultaneous.

Plain RM forms its next strategy from the positive part of raw cumulative external regret. RM+ clamps its cumulative update state at zero after every round (Tammelin, 2014). Both algorithms use the same uniform arithmetic average of strategies actually played; this keeps the comparison from changing two conventions at once.

The implementation validates matrix and tensor dimensions, finite payoff entries, probability normalisation, and joint-distribution mass. The expected three-player joint table sums the product distribution of the three current mixed strategies at each round. A separate fixed-seed draw records realised action profiles, but sampled actions do not enter the full-information regret update.

The reference Colab runs use Python 3.13.18 and `BASE_SEED = 20261222`; the repository environment specification targets Python 3.12. The difference is recorded rather than hidden.

## 4. Regret bound and exploitability consequence

Let $K$ be the number of actions and suppose every pure-action expected payoff lies in $[L,U]$. With $\Delta=U-L$, every instantaneous regret satisfies $|r_t(a)|\leq\Delta$. Let $s_t$ denote the positive-regret potential vector. For RM+, $s_t$ is the zero-clamped update state; for plain RM, $s_t$ is the positive part of raw cumulative regret. When $\|s_{t-1}\|_1>0$, regret matching chooses $x_t=s_{t-1}/\|s_{t-1}\|_1$. Since the played-strategy-weighted instantaneous regret is zero, $s_{t-1}^\top r_t=0$. When $s_{t-1}=0$, the cross term is zero directly.

Clipping a coordinate at zero cannot increase its square. Expanding the squared Euclidean norm therefore gives

$$\begin{aligned}
\|s_t\|_2^2
&\leq \|s_{t-1}+r_t\|_2^2\\
&=\|s_{t-1}\|_2^2+2s_{t-1}^\top r_t+\|r_t\|_2^2\\
&=\|s_{t-1}\|_2^2+\|r_t\|_2^2.
\end{aligned}$$

Since each of the $K$ coordinates satisfies $|r_t(a)|\leq\Delta$, $\|r_t\|_2^2\leq K\Delta^2$. Summing from $s_0=0$ yields

$$\|s_T\|_2\leq\Delta\sqrt{KT}.$$

The final step connects this positive-regret potential to the raw external regret. Write $R_T(a)=\sum_{t=1}^{T}r_t(a)$. For plain RM, $s_T(a)=[R_T(a)]_+$. For RM+, the clamped state satisfies $s_T(a)\geq[R_T(a)]_+$ by induction: if $s_{t-1}(a)\geq[R_{t-1}(a)]_+$, then monotonicity of the positive-part map gives $[s_{t-1}(a)+r_t(a)]_+\geq[R_t(a)]_+$. Hence

$$\boxed{\mathrm{Regret}_T=\max_a R_T(a)\leq\max_a[R_T(a)]_+\leq\max_a s_T(a)\leq\|s_T\|_2\leq\Delta\sqrt{KT}.}$$

This establishes the stated payoff-span regret bound for both update rules under the full-information convention (Cesa-Bianchi & Lugosi, 2006).

In a two-player zero-sum game, the row player's average regret is $\epsilon_{\mathrm{row}}=\max_i e_i^\top M\bar{y}-\bar{g}$, while the column player's average regret is $\epsilon_{\mathrm{col}}=\bar{g}-\min_j\bar{x}^\top M e_j$. Adding them cancels $\bar{g}$ and gives $\mathrm{Expl}(\bar{x},\bar{y})=\epsilon_{\mathrm{row}}+\epsilon_{\mathrm{col}}$. Applying the per-player bounds gives

$$\mathrm{Expl}(\bar{x},\bar{y})\leq\Delta\frac{\sqrt{n}+\sqrt{m}}{\sqrt{T}},$$

or $2\Delta\sqrt{K/T}$ when both players have $K$ actions.

## 5. Two-player experiments

The experiment contains standard rock–paper–scissors, a biased $2\times2$ reference game, and 24 seeded random zero-sum games: eight each at $3\times3$, $5\times5$, and $8\times8$. RM and RM+ run for 10,000 iterations on every game with the same initialisation and averaging convention. The random game seeds and dimensions are stored in the experiment configuration JSON.

At the final checkpoint, RM+ has lower average-pair exploitability in 20 of the 24 seeded games, RM is lower in none, and four are numerical ties under the configured floating-point tolerance. Median final exploitability is `0.0091379485` for RM and `0.0029025557` for RM+. These results describe the fixed seed set and iteration budget; they do not establish a universal ranking.

![Figure 1. Median average-pair exploitability across the 24 seeded random games; the shaded regions show the interquartile spread. The dashed curve is a slope guide, not the theorem bound.](figures/figure1_two_player_median_exploitability.png)

A separate Phase 5 audit replays both reference games and all 24 seeded games and checks each player's raw cumulative external regret at every round. It reports `1,040,000` player-round regret-bound checks and `676` exploitability-bound checkpoint checks without violations.

![Figure 2. Median measured cumulative external regret and median payoff-span bound across the 104 player-algorithm-game trajectories; the shaded region shows the interquartile spread.](figures/figure2_phase5_regret_vs_bound.png)

![Figure 3. Median measured average-pair exploitability and median game-specific theorem bound across the 676 saved game-algorithm-checkpoint observations; the shaded region shows the interquartile spread.](figures/figure3_phase5_exploitability_vs_bound.png)

The bounds are loose because the proof applies the full payoff span at every action and round, sums worst-case squared increments, and bounds the largest positive coordinate by the full Euclidean norm. These steps ignore payoff-specific structure and cancellation in the realised updates. At the final iteration, four of 104 player-run trajectories have zero measured positive external regret; among nonzero final observations, the median ratio of proven bound to measured regret is `34.9`.

| Game group | Count | Iterations ($T$) | Median final Expl (RM) | Median final Expl (RM+) | Outcome (RM+ / RM / tie) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference games (RPS, biased $2\times2$) | 2 | 10,000 | — | — | Included in audit |
| Seeded random ($3\times3$, $5\times5$, $8\times8$) | 24 | 10,000 | `0.0091379485` | `0.0029025557` | `20 / 0 / 4` |

*Table 1. Summary of two-player zero-sum experiments at $T=10,000$.*

## 6. Three-player extension

The three-player experiment uses two structured games—a coordination game and a congestion game—and three seeded random games. Each payoff tensor has shape $2\times2\times2$. RM and RM+ each run for 50,000 rounds, with 15 logarithmically spaced checkpoints and the same full-information simultaneous-update convention.

The expected joint distribution adds the product distribution of the three played mixed strategies at every round. Its marginals match the players' average strategies. The sampled joint distribution instead records one fixed-seed action draw per player per round, so its entries are integer counts and its CCE gap includes finite-sampling variation.

The expected-distribution CCE gap equals each player's average external-regret measure. Across the ten game-algorithm runs, the largest final expected-distribution CCE gap is `1.75896e-5`. The largest sampled-distribution CCE gap is `0.0036`. The sampled gap is reported separately because finite sampling adds variation that is not part of the deterministic full-information regret update.

![Figure 4. Expected-distribution CCE-gap trajectories for each player across the five three-player games and both algorithms. The logarithmic plotting floor affects display only; CSV files retain exact zero values.](figures/figure4_three_player_expected_cce_gaps.png)

The CE gap is included only as a diagnostic. Ordinary external regret controls fixed deviations and targets CCE; it does not guarantee the stronger recommendation-dependent CE condition (Hart & Mas-Colell, 2000). The experiment does not claim that the three-player procedure computes a Nash equilibrium.

| Metric | Games | Runs (RM & RM+) | Iterations ($T$) | Largest final gap |
| --- | ---: | ---: | ---: | ---: |
| Expected-distribution CCE gap | 5 (2 structured, 3 random) | 10 | 50,000 | `1.75896e-5` |
| Sampled-distribution CCE gap | 5 (2 structured, 3 random) | 10 | 50,000 | `0.0036` |

*Table 2. Summary of three-player $2\times2\times2$ CCE gap diagnostics at $T=50,000$.*

## 7. Limitations

The two-player comparison uses 24 random games and a fixed 10,000-round budget. The three-player comparison uses five games and a 50,000-round budget. Both are finite computational studies, so their empirical rankings and gap values apply to the selected games, seeds, and stopping times.

The expected three-player joint distribution is constructed from the product mixed strategy at each round. The sampled table captures realised independent draws and can differ from the expected table at finite $T$. A logarithmic plotting floor of `1e-12` is applied only when displaying exact zero gaps; the CSV files preserve unmodified values.

The project focuses on full-information regret matching in simultaneous finite games. It does not implement counterfactual regret minimisation for extensive-form games and does not claim convergence of the last-iterate strategy.

## 8. Conclusion

The experiments check the stated regret and exploitability bounds against complete two-player trajectories and extend the same external-regret logic to three-player CCE measurements. RM+ has lower final exploitability on most games in the selected two-player seed set, while both algorithms satisfy the tested theoretical bounds.

In the three-player runs, expected-distribution CCE gaps remain below `1.76e-5` at 50,000 rounds. Separating expected and sampled joint distributions keeps the full-information regret result distinct from finite-sampling variation. The results support CCE as the measured no-regret target for these general-sum games, without treating it as Nash or CE.

## References

Cesa-Bianchi, N., & Lugosi, G. (2006). *Prediction, Learning, and Games*. Cambridge University Press.

Hart, S., & Mas-Colell, A. (2000). A simple adaptive procedure leading to correlated equilibrium. *Econometrica, 68*(5), 1127–1150. https://doi.org/10.1111/1468-0262.00153

Tammelin, O. (2014). *Solving Large Imperfect Information Games Using CFR+*. arXiv:1407.5042. https://arxiv.org/abs/1407.5042
