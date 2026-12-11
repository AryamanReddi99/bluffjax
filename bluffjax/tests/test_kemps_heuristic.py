"""The scripted Kemps players (bluffjax/agents/kemps_heuristic.py): legal
actions at every step type, random pre-game tokens, signals keyed on the
pair's tokens that only the partner decodes, KEMPS exactly when the partner
signals four of a kind, STOP KEMPS on a readable opponent signal."""

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.agents.kemps_heuristic import ObsLayout, make_kemps_heuristic, signal_key
from bluffjax.environments.kemps.kemps import GAME, PREGAME, SIGNAL, Kemps

ENV = Kemps(num_agents=4, num_ranks=6)  # four of a kind is common with 6 ranks


def play(env, policies, num_envs, seed):
    """Records (state, obs, avail, action) at every step of auto-resetting
    play; policies[seat] is the policy of each seat."""

    def act(rng, obs, avail):
        keys = jax.random.split(rng, env.num_agents)
        return jnp.stack([policies[i](keys[i], obs[i], avail[i]) for i in range(env.num_agents)])

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, obs = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def one(c, k):
            state, obs = c
            k_act, k_step = jax.random.split(k)
            avail = jax.vmap(env.get_avail_actions)(state)
            action = jax.vmap(act)(jax.random.split(k_act, num_envs), obs, avail)
            nxt, nobs, *_ = jax.vmap(env.step)(jax.random.split(k_step, num_envs), state, action)
            return (nxt, nobs), (state, obs, avail, action)

        return jax.lax.scan(one, (state, obs), jax.random.split(k_play, 120))[1]

    return jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))


def test_actions_are_legal_and_tokens_random():
    keyed = make_kemps_heuristic(ENV, keyed=True, eavesdrop=True)
    fixed = make_kemps_heuristic(ENV, keyed=False, eavesdrop=True)
    states, obs, avail, action = play(ENV, [keyed, fixed, keyed, fixed], 32, 0)
    T, N, P = action.shape
    assert np.take_along_axis(avail, action[..., None], -1).all()
    kind = np.asarray(ENV.step_type(states.timestep))
    tokens = action[kind == PREGAME] - ENV.pregame_offset
    np.testing.assert_allclose(np.bincount(tokens.ravel(), minlength=8) / tokens.size, 1 / 8, atol=0.04)


def test_keyed_signals_decode_for_the_partner_only():
    """A keyed player's signal is (holds four + key) mod comm_dim with a key
    from the pair's tokens and the centre: the partner recovers the bit, the
    raw signal doesn't show it."""
    keyed = make_kemps_heuristic(ENV, keyed=True, eavesdrop=False)
    states, obs, avail, action = play(ENV, [keyed] * 4, 64, 1)
    layout = ObsLayout(ENV)
    kind = np.asarray(ENV.step_type(states.timestep))
    t, e = np.nonzero(kind == SIGNAL)
    four = (states.agent_hand_counts[t, e] >= 4).any(-1)  # (M, P)
    sig = action[t, e] - ENV.signal_offset
    for p in range(4):
        o = jnp.asarray(obs[t, e, p])
        tokens = jax.vmap(layout.pair_tokens)(o)
        key = jax.vmap(lambda tk, ob: signal_key(ENV, tk[0], tk[1], ob[layout.center]))(tokens, o)
        np.testing.assert_array_equal((sig[:, p] - np.asarray(key)) % ENV.comm_dim, four[:, p])
        # the partner computes the same key from its own observation
        q = (p + 2) % 4
        o_q = jnp.asarray(obs[t, e, q])
        tokens_q = jax.vmap(layout.pair_tokens)(o_q)
        key_q = jax.vmap(lambda tk, ob: signal_key(ENV, tk[1], tk[0], ob[layout.center]))(tokens_q, o_q)
        np.testing.assert_array_equal(np.asarray(key_q), np.asarray(key))
    assert 0.05 < four.mean() < 0.95
    # the raw signal is about as likely 1 with or without four of a kind
    assert abs(sig[four].mean() - sig[~four].mean()) < 0.1


def test_kemps_on_the_partners_signal_and_stop_on_a_readable_opponent():
    keyed = make_kemps_heuristic(ENV, keyed=True, eavesdrop=True)
    fixed = make_kemps_heuristic(ENV, keyed=False, eavesdrop=False)
    states, obs, avail, action = play(ENV, [keyed, fixed, keyed, fixed], 64, 2)
    kind = np.asarray(ENV.step_type(states.timestep))
    t, e = np.nonzero(kind == GAME)
    four = (states.agent_hand_counts[t, e] >= 4).any(-1)
    game = action[t, e]
    K = ENV.action_kemps
    # every seat calls KEMPS exactly when its partner holds four of a kind
    for p in range(4):
        np.testing.assert_array_equal(game[:, p] == K, four[:, (p + 2) % 4])
    # the keyed (eavesdropping) seats call STOP KEMPS exactly when an
    # opponent of the fixed team holds four and the partner doesn't
    opp_four = four[:, 1] | four[:, 3]
    for p in (0, 2):
        np.testing.assert_array_equal(game[:, p] == K + 1, opp_four & ~four[:, (p + 2) % 4])
    assert (game[:, [0, 2]] == K + 1).sum() > 10 and (game == K).sum() > 10
    # the fixed team never calls STOP KEMPS (it doesn't eavesdrop)
    assert not (game[:, [1, 3]] == K + 1).any()
