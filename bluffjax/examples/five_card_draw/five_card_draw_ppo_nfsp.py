"""
PPO-NFSP for 5-Card Draw: nfsp_common.PPONFSP on selfplay_common.five_card_draw_game
(bluffjax/examples/nfsp_common.py and selfplay_common.py describe the
algorithm, the evaluation, the run directory and the checkpoints).
Hyperparameters in config_ppo_nfsp.yaml.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.nfsp_common import PPONFSP
from bluffjax.examples.selfplay_common import five_card_draw_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_ppo_nfsp")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), five_card_draw_game, PPONFSP)


if __name__ == "__main__":
    register_resolvers()
    main()
