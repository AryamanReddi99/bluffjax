"""
R-NaD in self-play for Heads-up No-Limit Texas Hold'em: rnad_common on
selfplay_common.hunl_game (bluffjax/examples/rnad_common.py describes the
algorithm, the rollouts, the evaluation, what is logged and the run
directory). Hyperparameters in config_rnad.yaml.

The learner in one seat against random (selfplay_common.one_seat_vs_random)
and the bluffjax/metrics/texas_nolimit_holdem.py metrics of every rollout.
Units: chips per hand (blinds 1/2, stacks init_chips).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.environments.texas_nolimit_holdem.texas_nolimit_holdem import (
    NUM_BETTING_ROUNDS,
)
from bluffjax.examples.rnad_common import (
    RNaDGame,
    betting_steps_bound,
    no_limit_raises_bound,
    run,
)
from bluffjax.examples.selfplay_common import hunl_game
from bluffjax.utils.paths import register_resolvers

# Four betting rounds with no cap on the raises but the stacks.
HUNL = RNaDGame(
    hunl_game,
    max_episode_length=lambda env: betting_steps_bound(
        env.num_agents,
        NUM_BETTING_ROUNDS,
        no_limit_raises_bound(env.num_agents, env.init_chips),
    ),
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), HUNL)


if __name__ == "__main__":
    register_resolvers()
    main()
