"""
Self-play PPO for 5-Card Draw: ppo_common.PPO on selfplay_common.five_card_draw_game
(bluffjax/examples/ppo_common.py and selfplay_common.py describe the algorithm,
the evaluation, the run directory and the checkpoints). Hyperparameters in
config_ppo.yaml.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.selfplay_common import five_card_draw_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_ppo")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), five_card_draw_game, PPO)


if __name__ == "__main__":
    register_resolvers()
    main()
