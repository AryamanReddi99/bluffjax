"""Differential test: the JAX Bluff env against an independent plain-Python
reference (references/bluff_reference.py), written only from rules.md and the
module docstring by an author who was not shown the JAX source.

Both play the same deals and the same random legal actions; at every step the
player to act, legal actions, observation, rewards and done / absorbing /
step-limit flags must agree exactly, and so must what the two keep of the
game that the observation only shows to the player to act: every player's
own cards in the pile, the cards it has seen enter each other hand and the
cards put down since. The one exception is the observation and player to
act after a game has ended: nothing reads them (the state is absorbing and
no action is legal), so only the empty legal-action mask is compared there.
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
    dict(num_agents=3, num_decks=1, num_ranks=13, num_suits=4, horizon=500, repeat_rank=True),
    dict(num_agents=2, num_decks=1, num_ranks=5, num_suits=4, horizon=400, repeat_rank=True),
    dict(num_agents=4, num_decks=1, num_ranks=6, num_suits=4, horizon=40, repeat_rank=True),
]


def config_id(config):
    rule = "_repeat" if "repeat_rank" in config else ""
    return f"n{config['num_agents']}_r{config['num_ranks']}_h{config['horizon']}{rule}"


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
            if int(state.phase) == 2:  # challenge or pass
                challenges = rng.random() < challenge_prob
                action = env.challenge_action if challenges else env.pass_action
            else:
                action = int(rng.choice(legal))
            state, obs, reward, absorbing, done, info = step(
                jax.random.PRNGKey(0), state, action
            )
            ref_reward = ref.step(action)
            np.testing.assert_allclose(np.asarray(reward), ref_reward, rtol=0, atol=1e-6)
            assert bool(done) == ref.done
            np.testing.assert_array_equal(np.asarray(absorbing), np.full(env.num_agents, ref.absorbing))
            assert bool(info["step_limit"]) == ref.step_limit
            for name, value in (
                ("agent_hands", ref.hands),
                ("pile_hand", ref.pile),
                ("pile_own", ref.pile_own),
                ("pile_claims", ref.pile_claims),
                ("known_cards", ref.known_cards),
            ):
                np.testing.assert_array_equal(np.asarray(getattr(state, name)), value, err_msg=name)
            if not ref.done:
                # the env counts the cards put down since without a cap
                np.testing.assert_array_equal(
                    np.asarray(state.played_since), ref.played_since
                )
            steps += 1
        endings += ref.winner is not None
    return steps, endings


@pytest.mark.parametrize("config", CONFIGS, ids=config_id)
def test_matches_reference(config):
    steps, endings = play(config, num_games=12, seed=config["num_agents"], challenge_prob=0.2)
    assert steps > 400
    if config["horizon"] >= 300:
        assert endings > 0  # games that end with a player going out are covered
