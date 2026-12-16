"""
Self-play PPO for the Kemps curriculum: ppo_common.PPO on
selfplay_common.kemps_game (bluffjax/examples/ppo_common.py and
selfplay_common.py describe the algorithm, the run directory and the
checkpoints). Every seat is the same network. Hyperparameters in
config_curriculum.yaml; env_kwargs choose the rung:
    solo:  env_kwargs.num_teams=1 env_kwargs.call_about=self
    pair:  env_kwargs.num_teams=1 env_kwargs.call_about=partner
    full:  env_kwargs.num_teams=2 env_kwargs.call_about=partner

With init_from set to a checkpoint (a run's full/policy_{i}.msgpack) every
instance starts from its network instead of a fresh one, to go on from one
rung to the next. The observation and action sizes are the same at every
rung.
"""

from typing import Any

import hydra
import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from bluffjax.environments.kemps import Kemps
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.run_utils import load_params
from bluffjax.examples.selfplay_common import kemps_game, run
from bluffjax.utils.paths import register_resolvers
from bluffjax.utils.typing import FloatArray, PRNGKeyArray


class FromCheckpoint:
    """`network` with init() replaced by the parameters of a checkpoint."""

    def __init__(self, network: Any, path: str, env: Kemps) -> None:
        obs = jnp.zeros((1, env.num_agents, env.obs_dim))
        self.params = load_params(path, network.init(jax.random.PRNGKey(0), obs))
        self.apply = network.apply

    def init(self, rng: PRNGKeyArray, obs: FloatArray) -> Any:
        return self.params


class CurriculumPPO(PPO):
    def __init__(self, config: dict, env: Kemps) -> None:
        super().__init__(config, env)
        if config["init_from"] is not None:
            self.network = FromCheckpoint(self.network, config["init_from"], env)


@hydra.main(version_base=None, config_path="./", config_name="config_curriculum")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), kemps_game, CurriculumPPO)


if __name__ == "__main__":
    register_resolvers()
    main()
