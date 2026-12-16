"""
Self-play PPO for Kemps: ppo_common.PPO on
selfplay_common.kemps_game (bluffjax/examples/ppo_common.py and
selfplay_common.py describe the algorithm, the evaluation, the run directory
and the checkpoints). Hyperparameters in config_ppo.yaml; its env_kwargs
choose the rung of the curriculum (the full game by default).
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.selfplay_common import kemps_game, run
from bluffjax.utils.paths import register_resolvers


@hydra.main(version_base=None, config_path="./", config_name="config_ppo")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), kemps_game, PPO)


if __name__ == "__main__":
    register_resolvers()
    main()
