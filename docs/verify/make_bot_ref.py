#!/usr/bin/env python3
"""Record what the JAX heuristic decides in a rollout, for check_bots.html to compare the page's bot
with. The heuristic is the head-to-head evaluation's (participants.heuristic_agent), on the env that
export_games.py builds.

Every player follows the heuristic, but for a share of the moves, which are uniformly random legal
actions, so that the rollout also visits states the heuristic would not reach by itself. The share goes
round EXPLORE over the episodes. Every decision is recorded with the state, the seat, its legal-action
mask and the heuristic's action frequencies over SAMPLES keys (one action where it is deterministic).

Usage: python verify/make_bot_ref.py bluff 2000      # game, env steps
"""
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", False)
from bluffjax import make  # noqa: E402
from bluffjax.environments.env import ParallelEnv  # noqa: E402
from bluffjax.examples.head_to_head.participants import heuristic_agent  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from export_games import ENV_KWARGS  # noqa: E402

SAMPLES = 512
EXPLORE = (0.0, 0.1, 0.5, 1.0)


def main() -> None:
    name, steps = sys.argv[1], int(sys.argv[2])
    env = make(name, **ENV_KWARGS[name]) if name in ENV_KWARGS else make(name)
    parallel = isinstance(env, ParallelEnv)
    policy = heuristic_agent(name, env)
    leaf_names = [leaf["name"] for leaf in json.loads((HERE.parent / "games/index.json").read_text())[name]["leaves"]]
    reset = jax.jit(lambda key: env.reset(key)[0])
    step = jax.jit(env.step_env)

    @jax.jit
    def decide(key: jax.Array, state: object) -> tuple[jax.Array, jax.Array]:
        """(players to act, SAMPLES) actions of the heuristic and the players' legal-action masks."""
        obs, avail = env.obs_from_state(state), env.get_avail_actions(state)
        if not parallel:
            obs, avail = obs[None], avail[None]
        keys = jax.random.split(key, SAMPLES)
        sample = lambda o, a: jax.vmap(lambda k: policy(k, o, a))(keys)  # noqa: E731
        return jax.vmap(sample)(obs, avail), avail

    rng = np.random.default_rng(0)
    key = jax.random.PRNGKey(0)
    episodes = 0
    state = reset(jax.random.fold_in(key, episodes))
    records = []
    for i in range(steps):
        samples, avail = (np.asarray(x) for x in decide(jax.random.fold_in(key, 1_000_000 + i), state))
        leaves = {n: np.asarray(leaf).ravel().tolist() for n, leaf in zip(leaf_names, jax.tree_util.tree_leaves(state))}
        seats = range(env.num_agents) if parallel else [int(state.current_player_idx)]
        actions = []
        for seat, acts, legal in zip(seats, samples, avail):
            ids, counts = np.unique(acts, return_counts=True)
            records.append(
                {
                    "S": leaves,
                    "seat": seat,
                    "av": legal.astype(int).tolist(),
                    "probs": {str(a): c / SAMPLES for a, c in zip(ids.tolist(), counts.tolist())},
                }
            )
            explore = rng.random() < EXPLORE[episodes % len(EXPLORE)]
            actions.append(int(rng.choice(np.flatnonzero(legal))) if explore else int(acts[0]))
        action = jnp.asarray(actions if parallel else actions[0], jnp.int32)
        state, _, _, _, done, _ = step(jax.random.fold_in(key, 2_000_000 + i), state, action)
        if bool(done):
            episodes += 1
            state = reset(jax.random.fold_in(key, episodes))
    out = HERE / "refs"
    out.mkdir(exist_ok=True)
    (out / f"{name}_bot.json").write_text(json.dumps({"records": records}))
    several = sum(len(r["probs"]) > 1 for r in records)
    print(f"{name}: {len(records)} decisions ({several} with several actions), {steps} steps, {episodes} episodes")


if __name__ == "__main__":
    main()
