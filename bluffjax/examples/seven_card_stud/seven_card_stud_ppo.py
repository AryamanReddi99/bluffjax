"""
Self-play PPO for 7-Card Stud: ppo_common.PPO on selfplay_common.seven_card_stud_game
(bluffjax/examples/ppo_common.py and selfplay_common.py describe the algorithm,
the evaluation, the run directory and the checkpoints). Hyperparameters in
config_ppo.yaml.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.selfplay_common import seven_card_stud_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_ppo")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), seven_card_stud_game, PPO)


if __name__ == "__main__":
    register_resolvers()
    main()
