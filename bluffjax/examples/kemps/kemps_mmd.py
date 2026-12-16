"""
Self-play magnetic mirror descent (MMD) for Kemps: mmd_common.MMD on
selfplay_common.kemps_game (bluffjax/examples/mmd_common.py and
selfplay_common.py describe the algorithm, the evaluation, the run directory
and the checkpoints). Hyperparameters in config_mmd.yaml; its env_kwargs
choose the rung of the curriculum (the full game by default).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.mmd_common import MMD
from bluffjax.examples.selfplay_common import kemps_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_mmd")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), kemps_game, MMD)


if __name__ == "__main__":
    register_resolvers()
    main()
