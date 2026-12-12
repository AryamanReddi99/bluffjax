"""
R-NaD in self-play for Heads-up Limit Texas Hold'em: rnad_common on
selfplay_common.hul_game (bluffjax/examples/rnad_common.py describes the
algorithm, the rollouts, the evaluation, what is logged and the run
directory). Hyperparameters in config_rnad.yaml.

The learner in one seat against random (selfplay_common.one_seat_vs_random)
and the bluffjax/metrics/texas_limit_holdem.py metrics of every rollout.
Units: chips per hand (blinds 1/2).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, betting_steps_bound, run
from bluffjax.examples.selfplay_common import hul_game
from bluffjax.utils.paths import register_resolvers

# Four betting rounds of at most allowed_raise_num raises each.
HUL = RNaDGame(
    hul_game,
    max_episode_length=lambda env: betting_steps_bound(
        env.num_agents, 4, 4 * env.allowed_raise_num
    ),
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), HUL)


if __name__ == "__main__":
    register_resolvers()
    main()
