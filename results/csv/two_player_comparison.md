# Two-player experiment comparison

The experiment runs RM and RM+ for 10,000 iterations on 24 seeded random zero-sum games with sizes (3, 5, 8), using 8 seeds per size. Both algorithms use the same uniform arithmetic average of the strategies actually played. At the final checkpoint, RM+ has lower average-pair exploitability on 20 of 24 games, RM is lower on 0, and 4 are numerical ties. The median final exploitability is 0.0094763944 for RM and 0.0029025557 for RM+.

These results describe this fixed seed set and iteration budget; they do not establish a universal speed ranking. The log-log figure reports the median and interquartile spread across games, while the individual-game figure shows variation hidden by the median.

RM+ clamps each action's cumulative update state at zero. An action with negative accumulated regret therefore loses its earlier negative balance; if later instantaneous regret becomes positive, that action can regain positive probability without first repaying the discarded negative balance. Plain RM retains the negative balance, so later gains must offset it before the action receives positive probability.