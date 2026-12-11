"""Differential test: the JAX Bluff env against an independent plain-Python
reference (references/bluff_reference.py), written only from rules.md and the
module docstring by an author who was not shown the JAX source.

Both play the same deals and the same random legal actions; at every step the
player to act, legal actions, observation, rewards and done / absorbing /
truncated flags must agree exactly. The one exception is the observation and
player to act after a game has ended with a winner: nothing reads them (the
state is absorbing and no action is legal), and the two implementations
leave them differently (the JAX env has already moved on to the next claim's
bookkeeping, the reference stops), so only the empty legal-action mask is
compared there.
"""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.bluff_reference import BluffReference

CONFIGS = [
    dict(num_agents=2, num_decks=1, num_ranks=13, num_suits=4, horizon=300),
    dict(num_agents=3, num_decks=1, num_ranks=13, num_suits=4, horizon=500),
    dict(num_agents=3, num_decks=1, num_ranks=13, num_suits=4, horizon=40),
    dict(num_agents=4, num_decks=1, num_ranks=6, num_suits=4, horizon=400),
    dict(num_agents=5, num_decks=2, num_ranks=5, num_suits=4, horizon=400),
]


def play(config, num_games, seed, challenge_prob):
    env = make("bluff", **config)
    ref = BluffReference(**config)
    assert (env.obs_dim, env.action_dim) == (ref.obs_dim, ref.action_dim)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step_env)
    avail = jax.jit(env.get_avail_actions)
    rng = np.random.default_rng(seed)
    steps = endings = 0
    for g in range(num_games):
        state, obs = reset(jax.random.PRNGKey(seed * 100_000 + g))
        ref.reset_from_deal(
            np.asarray(state.agent_hands).astype(int),
            np.asarray(state.pile_hand).astype(int),
            int(state.start_player_idx),
        )
        while True:
            if not ref.absorbing:
                np.testing.assert_array_equal(np.asarray(obs), ref.observation())
                assert int(state.current_player_idx) == ref.current_player()
            mask = np.asarray(avail(state))
            np.testing.assert_array_equal(mask, ref.legal_actions())
            if ref.done:
                break
            legal = np.flatnonzero(mask)
            if int(state.phase) == 2:  # challenge (0) or pass (1)
                action = 0 if rng.random() < challenge_prob else 1
            else:
                action = int(rng.choice(legal))
            state, obs, reward, absorbing, done, info = step(
                jax.random.PRNGKey(0), state, action
            )
            ref_reward = ref.step(action)
            np.testing.assert_allclose(np.asarray(reward), ref_reward, rtol=0, atol=1e-6)
            assert bool(done) == ref.done
            np.testing.assert_array_equal(np.asarray(absorbing), np.full(env.num_agents, ref.absorbing))
            assert bool(info["truncated"]) == ref.truncated
            steps += 1
        endings += ref.absorbing
    return steps, endings


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: f"n{c['num_agents']}_r{c['num_ranks']}_h{c['horizon']}")
def test_matches_reference(config):
    steps, endings = play(config, num_games=12, seed=config["num_agents"], challenge_prob=0.2)
    assert steps > 400
    if config["horizon"] >= 300:
        assert endings > 0  # games that end with a winner are covered
