"""
R-NaD in self-play for Kuhn Poker: rnad_common on selfplay_common.kuhn_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

One network plays both seats (the observation, KuhnPoker.obs_from_state, 9
floats, encodes the position; the env draws the first player at random).
Exact evaluation every exact_eval_interval learner steps: the exploitability
of the output policy (softmax of params_target) and of params, and of the
output policy its value against uniformly random play (value_vs_random,
averaged over both seats) and the Kuhn policy metrics (game/<name>,
bluffjax.metrics.kuhn_poker), all from the policy at the 12 infosets. Units:
chips per hand.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, run
from bluffjax.examples.selfplay_common import kuhn_game
from bluffjax.utils.paths import register_resolvers

# A hand is at most pass, bet, call / fold.
KUHN = RNaDGame(kuhn_game, max_episode_length=lambda env: 3)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), KUHN)


if __name__ == "__main__":
    register_resolvers()
    main()
