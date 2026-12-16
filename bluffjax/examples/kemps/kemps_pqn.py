"""
Self-play PQN for Kemps: pqn_common.PQN on
selfplay_common.kemps_game (bluffjax/examples/pqn_common.py and
selfplay_common.py describe the algorithm, the evaluation, the run directory
and the checkpoints). Hyperparameters in config_pqn.yaml; its env_kwargs
choose the rung of the curriculum (the full game by default).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.selfplay_common import kemps_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_pqn")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), kemps_game, PQN)


if __name__ == "__main__":
    register_resolvers()
    main()
