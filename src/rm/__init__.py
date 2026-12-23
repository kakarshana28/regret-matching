"""Full-information regret matching for finite zero-sum matrix games."""

from .dynamics import run_self_play
from .games import biased_matching_pennies, generate_random_zero_sum_game, standard_rps
from .metrics import exploitability
from .regret import strategy_from_regret
from .solvers import solve_zero_sum_lp

__all__ = [
    "run_self_play",
    "biased_matching_pennies",
    "generate_random_zero_sum_game",
    "standard_rps",
    "exploitability",
    "strategy_from_regret",
    "solve_zero_sum_lp",
]
