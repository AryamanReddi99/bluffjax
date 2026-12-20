"""
R-NaD in self-play for Bluff: rnad_common on selfplay_common.bluff_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

Every player plays for itself (num_agents players, a team each in R-NaD's
reward transformation). A game ends when a player empties its hand; a game
still going at the step limit (the horizon) is truncated there and pays
nothing.
The learner in one seat against random in every other
(selfplay_common.one_seat_vs_random) and the bluffjax/metrics/bluff.py metrics
of every rollout. Units: 1 - num_agents x the player's share of the cards
left in the hands when a player goes out, +1 for that player.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, run
from bluffjax.examples.selfplay_common import bluff_game
from bluffjax.utils.paths import register_resolvers

# Games run until a player empties its hand or are cut off at the horizon.
BLUFF = RNaDGame(bluff_game, max_episode_length=lambda env: env.horizon)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), BLUFF)


if __name__ == "__main__":
    register_resolvers()
    main()
