"""Differential test: the JAX Kemps env against an independent plain-Python
reference (references/kemps_reference.py), written only from rules.md by an
author who was not shown the JAX source.

Both play the same deal and the same random legal joint actions. The step's
random player order is the permutation the JAX env draws from the step key,
passed to the reference through its chooser. At every step the legal actions,
observations, rewards and done / absorbing flags must agree exactly; after a
hand has ended only the empty legal-action masks are compared (nothing reads
the observation of a finished hand).
"""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.kemps_reference import KempsReference

CONFIGS = [
    dict(),
    dict(num_agents=6),
    dict(num_ranks=5, max_game_steps=12),
    dict(num_agents=4, num_ranks=6, num_pregame_steps=1, pregame_vocab=3, comm_dim=3, signal_history=2),
    dict(num_agents=8, num_ranks=13, max_game_steps=30),
]


def play(config, num_hands, seed, p_declare):
    env = make("kemps", **config)
    ref = KempsReference(**config)
    assert (env.obs_dim, env.num_actions, env.horizon) == (ref.obs_dim, ref.num_actions, ref.horizon)
    n = env.num_agents
    reset = jax.jit(env.reset)
    step = jax.jit(env.step_env)
    avail = jax.jit(env.get_avail_actions)
    order_of = jax.jit(lambda k: jax.random.permutation(k, n))
    rng = np.random.default_rng(seed)
    steps = 0
    endings = {"absorbing": 0, "truncated": 0}
    for h in range(num_hands):
        state, obs = reset(jax.random.PRNGKey(seed * 100_000 + h))
        ref.reset_from_deal(
            {
                "hands": np.asarray(state.agent_hands).tolist(),
                "centre": np.asarray(state.center_cards).tolist(),
                "stock": np.asarray(state.deck)[int(state.deck_idx):].tolist(),
            }
        )
        while True:
            mask = np.asarray(avail(state))
            np.testing.assert_array_equal(mask, ref.legal_actions())
            if ref.done:
                break
            np.testing.assert_array_equal(np.asarray(obs), ref.observation())
            actions = []
            for p in range(n):
                legal = np.flatnonzero(mask[p])
                declare = legal[legal >= env.action_kemps]
                declare = declare[declare < env.num_game_actions]
                if declare.size and rng.random() < p_declare:
                    actions.append(int(rng.choice(declare)))
                else:
                    actions.append(int(rng.choice(np.setdiff1d(legal, declare))))
            key = jax.random.PRNGKey(seed * 1_000_003 + steps)
            order = np.asarray(order_of(key)).tolist()
            state, obs, reward, absorbing, done, _ = step(key, state, np.asarray(actions))

            def chooser(kind, options):
                assert kind == "player_order" and sorted(options) == list(range(n))
                return order

            ref_reward = ref.step(actions, chooser)
            np.testing.assert_allclose(np.asarray(reward), ref_reward, rtol=0, atol=1e-6)
            assert bool(done) == ref.done
            np.testing.assert_array_equal(np.asarray(absorbing), np.full(n, ref.absorbing))
            steps += 1
        endings["absorbing" if ref.absorbing else "truncated"] += 1
    return steps, endings


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: "-".join(f"{k}{v}" for k, v in c.items()) or "default")
def test_matches_reference(config):
    steps, endings = play(config, num_hands=12, seed=len(config) + 1, p_declare=0.03)
    assert steps > 100


def test_long_hands_without_declarations():
    """Nobody declares, so hands run to the horizon through many swaps and
    signal steps and end in a truncation."""
    steps, endings = play(dict(max_game_steps=60), num_hands=6, seed=5, p_declare=0.0)
    assert endings == {"absorbing": 0, "truncated": 6} and steps == 6 * 122
