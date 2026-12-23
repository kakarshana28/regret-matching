# Phase 6 — Three-player external-regret experiment

The experiment runs RM and RM+ for 50,000 rounds on two structured games and 3 seeded random games. Each game supplies one finite payoff tensor per player, and every player updates from the same round's full-information expected payoffs against the other two current mixed strategies.

Two joint tables are retained. The expected table adds each round's product distribution of mixed strategies and has fractional expected counts; its marginals match the players' average strategies. A separate fixed-seed draw samples one action for each player in each round and records integer realised counts, providing the empirical distribution of sampled profiles.

For each player, the expected-distribution CCE gap is the best gain from one fixed action against the expected joint table; it equals that player's average external regret and is checked against the finite-horizon payoff-span bound. The sampled-distribution CCE gap is reported separately because finite sampling adds variation that is not part of the deterministic full-information regret update.

The CE gap is reported only as a diagnostic. It permits a deviation that depends on the player's own recommendation; ordinary external-regret matching does not guarantee that this stronger gap vanishes. A small CE diagnostic on one game does not change the target of the method.

For logarithmic gap plots, exact zero values are placed at a plotting floor of 1e-12; the CSV files retain the unmodified zero values.

In a general three-player game, the two-player zero-sum linear-programming construction does not compute a Nash equilibrium. General-sum Nash equilibria can require irrational probabilities, and computing one in general finite games is PPAD-complete; the empirical CCE gap is therefore the correct no-regret target measured here.

## Final checkpoint
- three_player_coordination / rm: expected-distribution CCE gap = 0; sampled-distribution CCE gap = 0.00232; expected CE-gap diagnostic = 0; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 0.
- three_player_coordination / rm_plus: expected-distribution CCE gap = 0; sampled-distribution CCE gap = 0.00232; expected CE-gap diagnostic = 0; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 0.
- three_player_congestion / rm: expected-distribution CCE gap = 1.5e-05; sampled-distribution CCE gap = 0.0036; expected CE-gap diagnostic = 2e-05; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49998e-05.
- three_player_congestion / rm_plus: expected-distribution CCE gap = 1.75896e-05; sampled-distribution CCE gap = 2e-05; expected CE-gap diagnostic = 1.75896e-05; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 0.00227721.
- three_player_random_seed_20261222 / rm: expected-distribution CCE gap = 2.55019e-06; sampled-distribution CCE gap = 2.12839e-05; expected CE-gap diagnostic = 2.55019e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
- three_player_random_seed_20261222 / rm_plus: expected-distribution CCE gap = 2.55019e-06; sampled-distribution CCE gap = 2.12839e-05; expected CE-gap diagnostic = 2.55019e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
- three_player_random_seed_20261223 / rm: expected-distribution CCE gap = 5.89585e-06; sampled-distribution CCE gap = 2.25013e-05; expected CE-gap diagnostic = 5.89585e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
- three_player_random_seed_20261223 / rm_plus: expected-distribution CCE gap = 5.89585e-06; sampled-distribution CCE gap = 2.25013e-05; expected CE-gap diagnostic = 5.89585e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
- three_player_random_seed_20261224 / rm: expected-distribution CCE gap = 4.53832e-06; sampled-distribution CCE gap = 9.44791e-06; expected CE-gap diagnostic = 4.53832e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
- three_player_random_seed_20261224 / rm_plus: expected-distribution CCE gap = 4.53832e-06; sampled-distribution CCE gap = 9.44791e-06; expected CE-gap diagnostic = 4.53832e-06; expected/sample table masses = 1.000000000000/1.000000000000; sampled count total = 50000; expected joint-vs-product L1 = 4.49988e-05.
