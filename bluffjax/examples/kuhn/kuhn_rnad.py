"""
R-NaD in self-play for Kuhn Poker; the algorithm, the rollouts, what is logged
and the run directory are described in bluffjax/examples/rnad_common.py.

One network plays both seats (the observation, KuhnPoker.obs_from_state, 9
floats, encodes the position; the env draws the first player at random).
Exact evaluation every eval_interval learner steps: the exploitability of the
output policy (softmax of params_target) and of params, and of the output
policy its value against uniformly random play (value_vs_random, averaged
over both seats) and the Kuhn policy metrics (game/<name>,
bluffjax.metrics.kuhn_poker), all from the policy at the 12 infosets
(kuhn_exploitability.policy_array_from_network). Units: chips per hand.
"""

import hydra

from bluffjax.examples.rnad_common import GameSpec, run
from bluffjax.metrics import prefixed
from bluffjax.metrics.kuhn_poker import policy_metrics
from bluffjax.utils.game_utils.kuhn_exploitability import (
    exploitability_from_policy_array,
    policy_array_from_network,
    value_vs_random_from_policy_array,
)
from bluffjax.utils.paths import register_resolvers

KUHN = GameSpec(
    env_id="kuhn_poker",
    max_episode_length=3,  # pass, bet, call / fold
    policy_table=policy_array_from_network,
    exploitability=exploitability_from_policy_array,
    exact_metrics=lambda table: {
        "value_vs_random": value_vs_random_from_policy_array(table),
        **prefixed("game", policy_metrics(table)),
    },
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(config, KUHN)


if __name__ == "__main__":
    register_resolvers()
    main()
