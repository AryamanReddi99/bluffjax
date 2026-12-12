"""
R-NaD in self-play for 7-Card Stud: rnad_common on selfplay_common.seven_card_stud_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

The learner in one seat against random in every other
(selfplay_common.one_seat_vs_random) and the bluffjax/metrics/seven_card_stud.py
metrics of every rollout. Units: chips per hand (ante and bring-in 0.5, bets
1/2).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, betting_steps_bound, run
from bluffjax.examples.selfplay_common import seven_card_stud_game
from bluffjax.utils.paths import register_resolvers

# One betting round per street, at most allowed_raise_num raises each (the
# bring-in's post counts as no raise, which the bound allows for).
SEVEN_CARD_STUD = RNaDGame(
    seven_card_stud_game,
    max_episode_length=lambda env: betting_steps_bound(
        env.num_agents,
        env.num_betting_rounds,
        env.num_betting_rounds * env.allowed_raise_num,
    ),
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), SEVEN_CARD_STUD)


if __name__ == "__main__":
    register_resolvers()
    main()
