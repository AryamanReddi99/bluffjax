"""The Werewolf metrics under uniformly random legal play, as the chance
levels to read the trained values against.

    python uniform_rates.py [out.json]

With out.json: the rates of every configuration, keyed by "n,werewolves,
visible,reveal".
"""

import json
import sys

import jax
import jax.numpy as jnp

from bluffjax import make
from bluffjax.metrics.werewolf import Metrics

CONFIGS = [(6, 1, False, False), (8, 2, False, False), (8, 2, True, False), (8, 2, True, True)]


def rates(config: tuple[int, int, bool, bool], num_envs: int, num_steps: int) -> dict[str, float]:
    n, werewolves, visible, reveal = config
    env = make("werewolf", num_agents=n, num_werewolves=werewolves, visible_votes=visible,
               reveal_roles=reveal)
    gm = Metrics(env)

    @jax.jit
    def run(key: jax.Array) -> dict:
        k_reset, k_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def one(carry: tuple, key_t: jax.Array) -> tuple:
            s, totals = carry
            k_a, k_s = jax.random.split(key_t)
            mask = jax.vmap(env.get_avail_actions)(s)
            a = jax.random.categorical(k_a, jnp.where(mask, 0.0, -jnp.inf), axis=-1)
            ns, _, r, _, done, info = jax.vmap(env.step)(jax.random.split(k_s, num_envs), s, a)
            _, c = jax.vmap(gm.step)((), s, a, ns, r, done, info)
            totals = {k: totals[k] + c[k].sum() for k in totals}
            return (ns, totals), None

        _, c0 = jax.vmap(gm.step)(
            (), state, jnp.zeros(num_envs, jnp.int32), state,
            jnp.zeros((num_envs, n)), jnp.zeros(num_envs, bool),
            {"game_winner": jnp.zeros((num_envs, n))},
        )
        zeros = {k: jnp.zeros(()) for k in c0}
        (_, totals), _ = jax.lax.scan(one, (state, zeros), jax.random.split(k_play, num_steps))
        return gm.summarize(totals)

    return {k: float(v) for k, v in run(jax.random.PRNGKey(0)).items()}


if __name__ == "__main__":
    table = {c: rates(c, 4096, 600) for c in CONFIGS}
    print(f"{'metric':36s}" + "".join(f"{str(c):>26s}" for c in CONFIGS))
    for name in Metrics.rate_names:
        print(f"{name:36s}" + "".join(f"{table[c][name]:26.3f}" for c in CONFIGS))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump({",".join(str(x) for x in c): table[c] for c in CONFIGS}, f, indent=1)
