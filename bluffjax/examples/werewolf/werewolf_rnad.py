"""
R-NaD in self-play for Werewolf: rnad_common on selfplay_common.werewolf_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

Two teams, the werewolves and the village (villagers, doctor and seer), dealt
at random every game and paid alike by the env (Teams in R-NaD's reward
transformation). The learner plays every player of one team against random
in the other, the team alternating over the games
(selfplay_common.werewolf_vs_random), and the bluffjax/metrics/werewolf.py
metrics of every rollout. Units: +10 / -10 per game.
"""

import jax.numpy as jnp
import hydra
from omegaconf import OmegaConf

from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples.rnad_common import RNaDGame, Teams, run
from bluffjax.examples.selfplay_common import werewolf_game
from bluffjax.utils.paths import register_resolvers

# The env horizon is the longest possible game.
WEREWOLF_GAME = RNaDGame(
    werewolf_game,
    max_episode_length=lambda env: env.horizon,
    # The werewolves (team 1) and the village (team 0), dealt every game.
    teams=lambda env: Teams(
        2, lambda state: (state.roles == WEREWOLF).astype(jnp.int32)
    ),
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), WEREWOLF_GAME)


if __name__ == "__main__":
    register_resolvers()
    main()
