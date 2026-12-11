"""
R-NaD in self-play for Leduc Hold'em; the algorithm, the rollouts, what is
logged and the run directory are described in
bluffjax/examples/rnad_common.py.

One network plays both seats (the observation, LeducHoldem.obs_from_state, 24
floats, is the acting player's perfect-recall information state with its
position; the env draws the first player at random). Exact evaluation every
eval_interval learner steps: the exploitability of the output policy (softmax
of params_target) and of params, and of the output policy its value against
uniformly random legal play (value_vs_random, averaged over both seats) and
the behaviour metrics of bluffjax.metrics.leduc_holdem (game/<name>), all
from the policy at every infoset (leduc_exploitability.
policy_array_from_network). Units: chips per hand.
"""

import hydra

from bluffjax.environments.leduc_holdem.leduc_holdem import MAX_ACTIONS_PER_ROUND
from bluffjax.examples.rnad_common import GameSpec, run
from bluffjax.metrics.leduc_holdem import log_metrics
from bluffjax.utils.game_utils.leduc_exploitability import (
    _INFOSET_LIST,
    _KEY_TO_IDX,
    exploitability_from_policy_array,
    policy_array_from_network,
    value_vs_random_from_policy_array,
)
from bluffjax.utils.paths import register_resolvers

LEDUC = GameSpec(
    env_id="leduc_holdem",
    max_episode_length=2 * MAX_ACTIONS_PER_ROUND,  # two betting rounds
    policy_table=lambda apply_fn, params: policy_array_from_network(
        apply_fn, params, _INFOSET_LIST
    ),
    exploitability=lambda table: exploitability_from_policy_array(table, _KEY_TO_IDX),
    exact_metrics=lambda table: {
        "value_vs_random": value_vs_random_from_policy_array(table, _KEY_TO_IDX),
        **log_metrics("game", table),
    },
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(config, LEDUC)


if __name__ == "__main__":
    register_resolvers()
    main()
