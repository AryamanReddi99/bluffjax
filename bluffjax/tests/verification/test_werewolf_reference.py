"""Differential test: the JAX Werewolf env against an independent plain-Python
reference (references/werewolf_reference.py), written only from rules.md by an
author who was not shown the JAX source.

Both play the same deal (roles, first speaker, werewolves' night order) and
the same random legal actions. The reference takes its random tie-breaks
(werewolf attack, vote) from a chooser; the harness answers with the JAX
env's outcome: the player who died, or, when the doctor saved the attacked
player, the protected one. At every step the player to act, legal actions,
observation, rewards and done / absorbing flags must agree exactly; after a
game has ended only the empty legal-action mask is compared (nothing reads
the observation of an absorbing state).
"""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.werewolf_reference import WerewolfReference

CONFIGS = [(8, 2), (6, 2), (5, 1), (9, 3), (12, 1)]


def play(num_agents, num_werewolves, num_games, seed):
    env = make("werewolf", num_agents=num_agents, num_werewolves=num_werewolves)
    ref = WerewolfReference(num_agents=num_agents, num_werewolves=num_werewolves)
    assert (env.obs_dim, env.num_actions, env.horizon) == (ref.obs_dim, ref.action_dim, ref.horizon)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step_env)
    avail = jax.jit(env.get_avail_actions)
    rng = np.random.default_rng(seed)
    steps = 0
    winners = []
    for g in range(num_games):
        state, obs = reset(jax.random.PRNGKey(seed * 100_000 + g))
        night_order = np.asarray(state.night_order)
        ref.reset_from_deal(
            np.asarray(state.roles).tolist(),
            {
                "first_speaker": int(state.start_player_idx),
                "werewolf_order": night_order[2:].tolist(),
            },
        )
        while True:
            mask = np.asarray(avail(state))
            np.testing.assert_array_equal(mask, ref.legal_actions())
            if ref.done:
                break
            np.testing.assert_array_equal(np.asarray(obs), ref.observation())
            assert int(state.current_player_idx) == ref.current_player()
            action = int(rng.choice(np.flatnonzero(mask)))
            alive_before = np.asarray(state.alive)
            protected = int(state.doctor_target)
            state, obs, reward, absorbing, done, _ = step(
                jax.random.PRNGKey(seed * 100_000 + g + 7 * steps), state, action
            )
            died = set(np.flatnonzero(alive_before & ~np.asarray(state.alive)).tolist())

            def chooser(kind, options):
                hit = died & set(options)
                if hit:
                    (choice,) = hit
                    return choice
                assert kind == "attack_tiebreak" and protected in options, (kind, options)
                return protected

            ref_reward = ref.step(action, chooser=chooser)
            np.testing.assert_allclose(np.asarray(reward), ref_reward, rtol=0, atol=1e-6)
            assert bool(done) == ref.done
            np.testing.assert_array_equal(np.asarray(absorbing), np.full(num_agents, ref.absorbing))
            steps += 1
        winners.append(ref.winner_team)
    return steps, winners


@pytest.mark.parametrize("num_agents,num_werewolves", CONFIGS)
def test_matches_reference(num_agents, num_werewolves):
    steps, winners = play(num_agents, num_werewolves, num_games=10, seed=num_agents)
    assert steps > 200 and None not in winners
