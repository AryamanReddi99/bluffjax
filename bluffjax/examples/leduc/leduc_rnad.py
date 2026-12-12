"""
R-NaD in self-play for Leduc Hold'em: rnad_common on selfplay_common.leduc_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

One network plays both seats (the observation, LeducHoldem.obs_from_state, 24
floats, is the acting player's perfect-recall information state with its
position; the env draws the first player at random). Exact evaluation every
exact_eval_interval learner steps: the exploitability of the output policy
(softmax of params_target) and of params, and of the output policy its value
against uniformly random legal play (value_vs_random, averaged over both
seats) and the behaviour metrics of bluffjax.metrics.leduc_holdem
(game/<name>), all from the policy at every infoset. Units: chips per hand.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.environments.leduc_holdem.leduc_holdem import MAX_ACTIONS_PER_ROUND
from bluffjax.examples.rnad_common import RNaDGame, run
from bluffjax.examples.selfplay_common import leduc_game
from bluffjax.utils.paths import register_resolvers

# Two betting rounds of at most MAX_ACTIONS_PER_ROUND actions each.
LEDUC = RNaDGame(leduc_game, max_episode_length=lambda env: 2 * MAX_ACTIONS_PER_ROUND)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), LEDUC)


if __name__ == "__main__":
    register_resolvers()
    main()
