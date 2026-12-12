"""
R-NaD in self-play for 5-Card Draw: rnad_common on selfplay_common.five_card_draw_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

The learner in one seat against random in every other
(selfplay_common.one_seat_vs_random) and the bluffjax/metrics/five_card_draw.py
metrics of every rollout. Units: chips per hand (blinds 1/2, stacks
init_chips).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.environments.five_card_draw.five_card_draw import NUM_BETTING_ROUNDS
from bluffjax.examples.rnad_common import (
    RNaDGame,
    betting_steps_bound,
    no_limit_raises_bound,
    run,
)
from bluffjax.examples.selfplay_common import five_card_draw_game
from bluffjax.utils.paths import register_resolvers

# Two no-limit betting rounds and one draw decision per player.
FIVE_CARD_DRAW = RNaDGame(
    five_card_draw_game,
    max_episode_length=lambda env: betting_steps_bound(
        env.num_agents,
        NUM_BETTING_ROUNDS,
        no_limit_raises_bound(env.num_agents, env.init_chips),
    )
    + env.num_agents,
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), FIVE_CARD_DRAW)


if __name__ == "__main__":
    register_resolvers()
    main()
