"""
Self-play PQN for 5-Card Draw: pqn_common.PQN on selfplay_common.five_card_draw_game
(bluffjax/examples/pqn_common.py and selfplay_common.py describe the algorithm,
the evaluation, the run directory and the checkpoints). Hyperparameters in
config_pqn.yaml.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.selfplay_common import five_card_draw_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_pqn")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), five_card_draw_game, PQN)


if __name__ == "__main__":
    register_resolvers()
    main()
