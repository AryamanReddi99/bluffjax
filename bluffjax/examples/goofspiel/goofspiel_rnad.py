"""
R-NaD in self-play for Goofspiel: rnad_common on selfplay_common.goofspiel_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

Simultaneous moves: every player bids at every step; the learner sees each
step as the players' turns one after the other (rnad_common.interleave).
With two players and at most 6 cards, the exact evaluation every
exact_eval_interval learner steps (exploitability, NashConv / 2, of the
output policy and of params, and the output policy's exact value against
random); the bid metrics of every rollout. Units: points of the point
difference.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, run
from bluffjax.examples.selfplay_common import goofspiel_game
from bluffjax.utils.paths import register_resolvers

# A game is one bid per card.
GOOFSPIEL = RNaDGame(goofspiel_game, max_episode_length=lambda env: env.deck_size)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), GOOFSPIEL)


if __name__ == "__main__":
    register_resolvers()
    main()
