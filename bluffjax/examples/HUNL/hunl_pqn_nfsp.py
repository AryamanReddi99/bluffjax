"""
PQN-NFSP for Heads-up No-Limit Texas Hold'em: nfsp_common.PQNNFSP on selfplay_common.hunl_game
(bluffjax/examples/nfsp_common.py and selfplay_common.py describe the
algorithm, the evaluation, the run directory and the checkpoints).
Hyperparameters in config_pqn_nfsp.yaml.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.nfsp_common import PQNNFSP
from bluffjax.examples.selfplay_common import hunl_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_pqn_nfsp")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), hunl_game, PQNNFSP)


if __name__ == "__main__":
    register_resolvers()
    main()
