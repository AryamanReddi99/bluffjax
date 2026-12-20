"""exploiter_sides.py for the exploiters of the two fixed policies: uniformly
random play and the scripted bots.

    PYTHONPATH=code_heur python bot_sides.py <exploiter_run_dir> [num_games]

The frozen policy ({method: uniform} or {method: heuristic}) is read from the
exploiter run's config. Prints the werewolf's win rate when the frozen policy
plays both sides, when each exploiter seed plays the werewolves against the
frozen village, and when it plays the village against the frozen werewolves.
"""

import sys
from typing import Any, Callable

import jax
from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples import exploiter_common as EC
from bluffjax.examples.run_utils import checkpoint_path, load_params
from bluffjax.examples.selfplay_common import play_seat_games
from bluffjax.utils.typing import BoolArray, FloatArray, PRNGKeyArray

from crossplay import acting


def main(exploiter_run: str, num_games: int) -> None:
    config = OmegaConf.load(f"{exploiter_run}/config.yaml")
    env = make("werewolf", **config["env_kwargs"])
    method = config["frozen"]["method"]
    frozen = EC.load_frozen({"method": method}, env, "werewolf")
    network, exploiter_probs = EC.frozen_network("actor_critic", env, int(config["fc_dim_size"]))
    template = network.init(jax.random.PRNGKey(0), EC.one_observation(env))
    exploiters = [
        load_params(checkpoint_path(exploiter_run, "full", "exploiter", i), template)
        for i in range(config["num_seeds"])
    ]

    def werewolf_seat(rng: PRNGKeyArray, states: Any) -> BoolArray:
        return states.roles == WEREWOLF

    def win_rate(werewolf_act: Callable, village_act: Callable) -> Callable:
        @jax.jit
        def rate(werewolf_params: Any, village_params: Any, rng: PRNGKeyArray) -> FloatArray:
            games = play_seat_games(
                env, werewolf_act, werewolf_params, village_act, village_params,
                werewolf_seat, num_games, rng,
            )
            return games.result().win.mean()

        return rate

    key = jax.random.PRNGKey(1)
    exploiter_act = acting(exploiter_probs)
    own = float(win_rate(frozen.act, frozen.act)(frozen.params, frozen.params, key))
    as_werewolf = win_rate(exploiter_act, frozen.act)
    as_village = win_rate(frozen.act, exploiter_act)
    print(f"== {method}: {exploiter_run}; {num_games} games per number")
    print(f"werewolf win rate, frozen policy on both sides: {own:.3f}")
    for i, params in enumerate(exploiters):
        w = float(as_werewolf(params, frozen.params, jax.random.fold_in(key, 2 * i + 1)))
        v = float(as_village(frozen.params, params, jax.random.fold_in(key, 2 * i + 2)))
        print(f"exploiter seed {i}: as the werewolf it wins {w:.3f} (frozen werewolf {own:.3f}); "
              f"as the village it wins {1 - v:.3f} (frozen village {1 - own:.3f})")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100000)
