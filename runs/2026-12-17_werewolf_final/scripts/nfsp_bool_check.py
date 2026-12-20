"""How much the average policies of the NFSP runs depend on the one feature
their reservoirs stored wrongly.

    PYTHONPATH=<bluffjax checkout> python nfsp_bool_check.py <run_dir> <method> [num_games]

The runs of 17 Dec 2026 stored the reservoir's observations as bool, so the
kill names of a werewolf's observation (counts 0, 1, 2) reached the average
policy's training as 0 or 1. Here every seed's average policy plays itself
twice on the same keys: once as it was evaluated (the werewolves see the
counts), once with the werewolves' observations cut at 1, the values the
policy was trained on. Prints the werewolves' win rate of both.
"""

import sys
from typing import Any, Callable

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples import exploiter_common as EC
from bluffjax.examples.selfplay_common import play_seat_games
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray


def main(run_dir: str, method: str, num_games: int) -> None:
    config = OmegaConf.load(f"{run_dir}/config.yaml")
    env = make("werewolf", **config["env_kwargs"])

    def werewolf_seat(rng: PRNGKeyArray, states: Any) -> BoolArray:
        return states.roles == WEREWOLF

    for i in range(config["num_seeds"]):
        frozen = EC.load_frozen(
            {"method": method, "run_dir": run_dir, "stage": "full", "seed_index": i}, env, "werewolf"
        )

        def cut(params: Any, obs: FloatArray, mask: BoolArray, rng: PRNGKeyArray) -> IntArray:
            return frozen.act(params, jnp.minimum(obs, 1.0), mask, rng)

        def win_rate(werewolf_act: Callable) -> Callable:
            @jax.jit
            def rate(params: Any, rng: PRNGKeyArray) -> FloatArray:
                games = play_seat_games(
                    env, werewolf_act, params, frozen.act, params, werewolf_seat, num_games, rng
                )
                return games.result().win.mean()

            return rate

        key = jax.random.PRNGKey(1)
        seen = float(win_rate(frozen.act)(frozen.params, key))
        trained = float(win_rate(cut)(frozen.params, key))
        print(f"{method} seed {i}: werewolves win {seen:.4f} with the counts, "
              f"{trained:.4f} with them cut at 1; difference {seen - trained:+.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200000)
