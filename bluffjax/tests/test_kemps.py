"""Kemps: the three step types (pre-game, signal, game) and their action
ranges and masks, partner-only pre-game messages, the public signal history,
truncation at the horizon, seat-neutral observation, teams of two,
seat-neutral declarations, card conservation and zero-sum team rewards."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.environments.kemps.kemps import GAME, PREGAME, SIGNAL, Kemps

R = 13  # ranks
S = 4  # suits
D = R * S
KEY = jax.random.PRNGKey(0)
NOOP = R * R
KEMPS = R * R + 1


def STOP(d):
    """STOP KEMPS against the team of the player d seats after the caller."""
    return R * R + 1 + d


def act(game_actions):
    return jnp.array(game_actions, dtype=jnp.int32)


def first_game_step(env):
    return env.num_pregame_steps + 1


def deal(env, fours=None):
    """Hands with no two cards of a rank, except that each seat in `fours`
    ({seat: rank}) holds four of a kind. Returns hands, centre, stock."""
    fours = fours or {}
    pool = [r * S + s for s in range(S) for r in range(R) if r not in fours.values()]
    hands = []
    for seat in range(env.num_agents):
        if seat in fours:
            hands.append([fours[seat] * S + s for s in range(S)])
        else:
            hands.append(pool[:4])
            pool = pool[4:]
    return hands, pool[:4], pool[4:]


def make_state(env, hands, center, stock, deck_idx=0, timestep=None):
    """A state with the given cards, at the first game step by default."""
    state, _ = env.reset(jax.random.PRNGKey(0))
    hands = jnp.array(hands, dtype=jnp.int32)
    center = jnp.array(center, dtype=jnp.int32)
    count = lambda cards: jnp.bincount(cards // S, length=R)
    return state.replace(
        agent_hands=hands,
        agent_hand_counts=jax.vmap(count)(hands),
        center_cards=center,
        center_counts=count(center),
        deck=jnp.array(stock, dtype=jnp.int32),
        deck_idx=jnp.int32(deck_idx),
        timestep=first_game_step(env) if timestep is None else timestep,
    )


def obs_parts(env, obs):
    """Split observations (..., obs_dim) into their blocks."""
    n, P, V, L, C = (env.num_agents, env.num_pregame_steps, env.pregame_vocab,
                     env.signal_history, env.comm_dim)
    i = 0
    out = {}
    for name, size, shape in [
        ("hand", D, (D,)), ("center", D, (D,)), ("step_type", 3, (3,)),
        ("pregame", 2 * P * V, (2, P, V)), ("signals", n * L * C, (n, L, C)),
    ]:
        out[name] = np.asarray(obs[..., i:i + size]).reshape(obs.shape[:-1] + shape)
        i += size
    assert i == env.obs_dim
    return out


def rotate(state, k):
    """Move every player k seats on."""
    roll = lambda x: jnp.roll(x, k, axis=0)
    return state.replace(
        agent_hands=roll(state.agent_hands),
        agent_hand_counts=roll(state.agent_hand_counts),
        pregame_tokens=roll(state.pregame_tokens),
        signals=roll(state.signals),
        absorbing=roll(state.absorbing),
    )


def sample_actions(env, key, state, p_declare, p_noop):
    """Pre-game and signal steps: a uniform token. Game steps: each player
    declares with p_declare (uniform over KEMPS and the STOPs), else plays
    NOOP with p_noop, else a uniform legal swap."""
    n = env.num_agents
    k_swap, k_decl, k_u, k_tok = jax.random.split(key, 4)
    avail = env.get_avail_actions(state)
    swap = jax.random.categorical(k_swap, jnp.where(avail[:, :NOOP], 0.0, -jnp.inf))
    declare = KEMPS + jax.random.randint(k_decl, (n,), 0, n // 2)
    u = jax.random.uniform(k_u, (n,))
    game = jnp.where(u < p_declare, declare, jnp.where(u < p_declare + p_noop, NOOP, swap))
    token = jax.random.categorical(
        k_tok, jnp.where(avail[:, env.signal_offset:], 0.0, -jnp.inf)
    ) + env.signal_offset
    return jnp.where(env.step_type(state.timestep) == GAME, game, token)


def rollout(env, seed, num_envs, num_steps, p_declare, p_noop):
    """Auto-resetting rollouts; returns the states before each step, actions and outputs."""
    keys = jax.random.split(jax.random.PRNGKey(seed), num_envs)
    state, _ = jax.vmap(env.reset)(keys)

    def one(state, key):
        k_act, k_step = jax.random.split(key)
        action = jax.vmap(lambda k, s: sample_actions(env, k, s, p_declare, p_noop))(
            jax.random.split(k_act, num_envs), state
        )
        out = jax.vmap(env.step)(jax.random.split(k_step, num_envs), state, action)
        return out[0], (state, action, out[2], out[3], out[4])

    _, (states, actions, rewards, absorbing, dones) = jax.jit(
        lambda s: jax.lax.scan(one, s, jax.random.split(jax.random.PRNGKey(seed + 1), num_steps))
    )(state)
    return states, actions, rewards, absorbing, dones


# =============================================================================
# Sizes, step types, masks
# =============================================================================


@pytest.mark.parametrize("n", [4, 6, 8])
def test_sizes_and_action_ranges(n):
    env = Kemps(num_agents=n)
    k = n // 2
    assert env.num_game_actions == R * R + 1 + k
    assert env.signal_offset == env.num_game_actions
    assert env.pregame_offset == env.signal_offset + 2
    assert env.num_actions == env.pregame_offset + 8
    assert env.obs_dim == 2 * D + 3 + 2 * 2 * 8 + n * 4 * 2
    assert env.horizon == 2 + 2 * 200
    state, obs = env.reset(jax.random.PRNGKey(0))
    assert obs.shape == (n, env.obs_dim)
    assert env.get_avail_actions(state).shape == (n, env.num_actions)
    env = Kemps(num_agents=n, num_pregame_steps=3, pregame_vocab=5, comm_dim=3,
                signal_history=2, max_game_steps=7)
    assert env.num_actions == R * R + 1 + k + 3 + 5
    assert env.obs_dim == 2 * D + 3 + 2 * 3 * 5 + n * 2 * 3
    assert env.horizon == 3 + 14


@pytest.mark.parametrize("P", [0, 1, 2, 3])
def test_step_types_and_masks(P):
    """P pre-game steps, then signal and game steps alternate; each step's mask
    is exactly its own range, and the observation says the step type."""
    env = Kemps(num_agents=4, num_pregame_steps=P, max_game_steps=5)
    state, obs = env.reset(jax.random.PRNGKey(1))
    step = jax.jit(env.step_env)
    want = [PREGAME] * P + [SIGNAL, GAME] * 5
    ranges = {
        PREGAME: (env.pregame_offset, env.num_actions),
        SIGNAL: (env.signal_offset, env.pregame_offset),
        GAME: (0, env.num_game_actions),
    }
    for t, kind in enumerate(want):
        assert int(env.step_type(state.timestep)) == kind
        np.testing.assert_array_equal(obs_parts(env, obs)["step_type"], np.eye(3)[[kind] * 4])
        avail = np.asarray(env.get_avail_actions(state))
        lo, hi = ranges[kind]
        assert not avail[:, :lo].any() and not avail[:, hi:].any()
        if kind == GAME:
            assert avail[:, NOOP:hi].all()  # NOOP and every declaration
            assert avail[:, :NOOP].any(axis=1).all()
        else:
            assert avail[:, lo:hi].all()
        action = act([lo] * 4) if kind != GAME else act([NOOP] * 4)
        state, obs, rew, absorbing, done, _ = step(jax.random.PRNGKey(t), state, action)
        np.testing.assert_array_equal(rew, 0.0)
        assert bool(done) == (t == len(want) - 1)
    assert int(state.timestep) == env.horizon


def test_swap_mask():
    """A swap (lose, gain) is legal iff the hand has the lose rank and the
    centre the gain rank."""
    env = Kemps(num_agents=4)
    state = make_state(env, *deal(env))
    avail = np.asarray(env.get_avail_actions(state))[:, :NOOP].reshape(4, R, R)
    hand = np.asarray(state.agent_hand_counts) > 0
    center = np.asarray(state.center_counts) > 0
    np.testing.assert_array_equal(avail, hand[:, :, None] & center[None, None, :])


# =============================================================================
# Pre-game messages
# =============================================================================


def play_pregame(env, tokens, key=0):
    """Reset and play the pre-game steps with tokens[t][seat]."""
    state, obs = env.reset(jax.random.PRNGKey(key))
    for t in range(env.num_pregame_steps):
        assert not obs_parts(env, obs)["hand"].any() and not obs_parts(env, obs)["center"].any()
        action = act(tokens[t]) + env.pregame_offset
        state, obs, rew, _, done, _ = env.step_env(jax.random.PRNGKey(t), state, action)
        np.testing.assert_array_equal(rew, 0.0)
        assert not bool(done)
    return state, obs


@pytest.mark.parametrize("n", [4, 6])
def test_pregame_messages_only_reach_the_partner(n):
    """The deal is hidden during the pre-game; afterwards row 0 of the
    pre-game block is the observer's own tokens and row 1 its partner's, and
    an opponent's tokens never change the observer's observation."""
    env = Kemps(num_agents=n)
    k = n // 2
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 8, (2, n))
    state, obs = play_pregame(env, tokens)
    np.testing.assert_array_equal(np.asarray(state.pregame_tokens), tokens.T)
    parts = obs_parts(env, obs)
    assert parts["hand"].any(axis=1).all() and parts["center"].any(axis=1).all()
    for seat in range(n):
        partner = (seat + k) % n
        np.testing.assert_array_equal(parts["pregame"][seat, 0], np.eye(8)[tokens[:, seat]])
        np.testing.assert_array_equal(parts["pregame"][seat, 1], np.eye(8)[tokens[:, partner]])
    for changed in range(n):
        other = tokens.copy()
        other[:, changed] = (other[:, changed] + 1) % 8
        _, obs2 = play_pregame(env, other)
        differs = np.abs(np.asarray(obs2) - np.asarray(obs)).sum(axis=1) > 0
        team = changed % k
        np.testing.assert_array_equal(differs, np.arange(n) % k == team)


def test_pregame_tokens_are_kept_for_the_whole_hand_and_partial_before():
    env = Kemps(num_agents=4, num_pregame_steps=3, max_game_steps=6)
    state, obs = env.reset(jax.random.PRNGKey(2))
    np.testing.assert_array_equal(obs_parts(env, obs)["pregame"], 0.0)
    state, obs, *_ = env.step_env(KEY, state, act([3, 1, 4, 1]) + env.pregame_offset)
    pre = obs_parts(env, obs)["pregame"]
    np.testing.assert_array_equal(pre[:, 0, 0], np.eye(8)[[3, 1, 4, 1]])
    np.testing.assert_array_equal(pre[:, 1, 0], np.eye(8)[[4, 1, 3, 1]])
    np.testing.assert_array_equal(pre[:, :, 1:], 0.0)  # steps not taken yet
    state, obs, *_ = env.step_env(KEY, state, act([5, 0, 2, 6]) + env.pregame_offset)
    state, obs, *_ = env.step_env(KEY, state, act([7, 7, 7, 7]) + env.pregame_offset)
    want = obs_parts(env, obs)["pregame"]
    for t in range(2 * 6):
        kind = int(env.step_type(state.timestep))
        action = act([NOOP] * 4) if kind == GAME else act([env.signal_offset] * 4)
        state, obs, _, _, done, _ = env.step_env(jax.random.PRNGKey(t), state, action)
        np.testing.assert_array_equal(obs_parts(env, obs)["pregame"], want)
        np.testing.assert_array_equal(np.asarray(state.pregame_tokens), [[3, 5, 7], [1, 0, 7], [4, 2, 7], [1, 6, 7]])
    assert bool(done)


def test_pregame_step_changes_no_cards_and_ignores_other_actions():
    """A pre-game step changes nothing but the tokens; an action outside the
    token range (masked) is recorded as no token, never as a game action."""
    env = Kemps(num_agents=4)
    state, _ = env.reset(jax.random.PRNGKey(3))
    action = act([KEMPS, NOOP, env.signal_offset, env.pregame_offset + 7])
    nxt, _, rew, absorbing, done, _ = env.step_env(KEY, state, action)
    np.testing.assert_array_equal(np.asarray(nxt.pregame_tokens[:, 0]), [-1, -1, -1, 7])
    np.testing.assert_array_equal(np.asarray(nxt.signals), -1)
    np.testing.assert_array_equal(nxt.agent_hands, state.agent_hands)
    np.testing.assert_array_equal(nxt.center_cards, state.center_cards)
    assert not bool(done) and not bool(absorbing.any())
    np.testing.assert_array_equal(rew, 0.0)


# =============================================================================
# Signals
# =============================================================================


@pytest.mark.parametrize("n", [4, 6])
def test_signal_history_is_public_and_relative(n):
    """Every player sees every player's last signal_history signals, row j the
    player j seats on, column 0 the latest; game steps don't move it."""
    env = Kemps(num_agents=n, comm_dim=3, signal_history=2)
    state = make_state(env, *deal(env), timestep=env.num_pregame_steps)
    rng = np.random.default_rng(1)
    sent = []
    for g in range(3):
        sig = rng.integers(0, 3, n)
        sent.append(sig)
        before = state
        state, obs, rew, _, _, _ = env.step_env(KEY, state, act(sig) + env.signal_offset)
        np.testing.assert_array_equal(state.agent_hands, before.agent_hands)
        np.testing.assert_array_equal(state.center_cards, before.center_cards)
        np.testing.assert_array_equal(rew, 0.0)
        sig_obs = obs_parts(env, obs)["signals"]
        for viewer in range(n):
            for j in range(n):
                seat = (viewer + j) % n
                for lag in range(2):
                    want = np.eye(3)[sent[-1 - lag][seat]] if lag < len(sent) else np.zeros(3)
                    np.testing.assert_array_equal(sig_obs[viewer, j, lag], want)
        state, obs2, *_ = env.step_env(KEY, state, act([NOOP] * n))
        np.testing.assert_array_equal(obs_parts(env, obs2)["signals"], sig_obs)


def test_out_of_range_signal_is_no_signal():
    env = Kemps(num_agents=4)
    state = make_state(env, *deal(env), timestep=env.num_pregame_steps)
    action = act([KEMPS, env.signal_offset + 1, env.pregame_offset, STOP(1)])
    nxt, obs, rew, absorbing, done, _ = env.step_env(KEY, state, action)
    np.testing.assert_array_equal(np.asarray(nxt.signals[:, 0]), [-1, 1, -1, -1])
    assert not bool(done) and not bool(absorbing.any())
    np.testing.assert_array_equal(rew, 0.0)
    np.testing.assert_array_equal(obs_parts(env, obs)["signals"][0, :, 0], [[0, 0], [0, 1], [0, 0], [0, 0]])


def test_out_of_range_game_action_is_noop():
    """At a game step a token is NOOP: with everybody else on NOOP it sweeps."""
    env = Kemps(num_agents=4)
    state = make_state(env, *deal(env))
    action = act([env.signal_offset, env.pregame_offset + 3, NOOP, NOOP])
    nxt, _, rew, _, done, _ = env.step_env(KEY, state, action)
    assert not bool(done)
    np.testing.assert_array_equal(nxt.center_cards, state.deck[:4])
    np.testing.assert_array_equal(nxt.signals, state.signals)


# =============================================================================
# Truncation and the horizon
# =============================================================================


@pytest.mark.parametrize("P, G", [(2, 3), (0, 1), (1, 4)])
def test_truncation_is_done_but_not_absorbing(P, G):
    """A hand that reaches max_game_steps game steps is done with zero reward
    and not absorbing; env.step then starts a new hand."""
    env = Kemps(num_agents=4, num_pregame_steps=P, max_game_steps=G)
    state, _ = env.reset(jax.random.PRNGKey(4))
    game_steps = 0
    for t in range(env.horizon):
        kind = int(env.step_type(state.timestep))
        game_steps += kind == GAME
        offset = {PREGAME: env.pregame_offset, SIGNAL: env.signal_offset, GAME: NOOP}[kind]
        action = act([offset] * 4)
        nxt, _, rew, absorbing, done, _ = env.step_env(jax.random.PRNGKey(t), state, action)
        np.testing.assert_array_equal(rew, 0.0)
        assert not bool(absorbing.any())
        assert bool(done) == (t == env.horizon - 1)
        if t == env.horizon - 1:
            assert kind == GAME and game_steps == G
            new, obs, _, absorbing2, done2, _ = env.step(jax.random.PRNGKey(t), state, action)
            assert bool(done2) and not bool(absorbing2.any())
            assert int(new.timestep) == 0 and not bool(new.done)
            np.testing.assert_array_equal(np.asarray(new.pregame_tokens), -1)
        state = nxt


def test_declaration_and_real_deal_at_the_horizon_are_absorbing():
    env = Kemps(num_agents=4, max_game_steps=1)
    last = env.horizon - 1
    state = make_state(env, *deal(env, {2: 0}), timestep=last)
    _, _, rew, absorbing, done, _ = env.step_env(KEY, state, act([KEMPS, NOOP, NOOP, NOOP]))
    assert bool(done) and bool(absorbing.all())
    np.testing.assert_array_equal(rew, [1, -1, 1, -1])
    hands, center, stock = deal(env)
    state = make_state(env, hands, center, stock, deck_idx=len(stock) - 3, timestep=last)
    _, _, rew, absorbing, done, _ = env.step_env(KEY, state, act([NOOP] * 4))
    assert bool(done) and bool(absorbing.all())
    np.testing.assert_array_equal(rew, 0.0)


def test_game_steps_per_hand_unchanged():
    """With the defaults the horizon allows exactly 200 game steps."""
    env = Kemps()
    t = jnp.arange(env.horizon)
    assert int((env.step_type(t) == GAME).sum()) == 200
    assert int(env.step_type(t[-1])) == GAME
    np.testing.assert_array_equal(
        env.game_step_index(t[env.step_type(t) == GAME]), np.arange(200)
    )


# =============================================================================
# Game steps
# =============================================================================


@pytest.mark.parametrize("n", [4, 6])
def test_observation_is_relative_to_the_observer(n):
    """Moving every player k seats on moves the observations with them, and the
    own-hand block holds the observer's own hand whatever its seat."""
    env = Kemps(num_agents=n)
    states, _, _, _, _ = rollout(env, seed=n, num_envs=16, num_steps=12, p_declare=0.0, p_noop=0.3)
    states = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), states)
    obs = jax.vmap(env.obs_from_state)(states)
    in_play = np.asarray(env.step_type(states.timestep) != PREGAME)
    own = jax.vmap(jax.vmap(lambda h: jnp.zeros(D).at[h].set(1.0)))(states.agent_hands)
    np.testing.assert_array_equal(obs[:, :, :D], own * in_play[:, None, None])
    assert in_play.any() and (~in_play).any()
    for k in range(1, n):
        obs_rot = jax.vmap(env.obs_from_state)(jax.vmap(lambda s: rotate(s, k))(states))
        np.testing.assert_array_equal(obs_rot, jnp.roll(obs, k, axis=1))


@pytest.mark.parametrize("n", [4, 6, 8])
def test_teams_are_opposite_pairs(n):
    """Seat i's KEMPS is right exactly when seat i + n/2 holds four of a kind;
    partners always get the same reward and rewards sum to zero."""
    env = Kemps(num_agents=n)
    k = n // 2
    for caller in range(n):
        for holder in range(n):
            state = make_state(env, *deal(env, {holder: 0}))
            game = [NOOP] * n
            game[caller] = KEMPS
            _, _, rew, absorbing, done, _ = env.step_env(KEY, state, act(game))
            rew = np.asarray(rew)
            assert bool(done) and bool(absorbing.all())
            assert (rew[caller] > 0) == (holder == (caller + k) % n)
            np.testing.assert_allclose(rew[:k], rew[k:])
            assert abs(rew.sum()) < 1e-6


@pytest.mark.parametrize("n", [4, 6, 8])
def test_stop_kemps_accuses_the_team_d_seats_on(n):
    env = Kemps(num_agents=n)
    k = n // 2
    for caller in range(n):
        for d in range(1, k):
            for holder in range(n):
                state = make_state(env, *deal(env, {holder: 0}))
                game = [NOOP] * n
                game[caller] = STOP(d)
                _, _, rew, _, _, _ = env.step_env(KEY, state, act(game))
                accused = {(caller + d) % n, (caller + d + k) % n}
                assert (rew[caller] > 0) == (holder in accused)


def test_declarations_only_at_game_steps():
    """KEMPS and STOP KEMPS are masked at pre-game and signal steps, and a
    declaration sent there anyway is not one."""
    env = Kemps(num_agents=4)
    for t in range(first_game_step(env)):
        state = make_state(env, *deal(env, {2: 0}), timestep=t)
        assert not np.asarray(env.get_avail_actions(state))[:, KEMPS:env.num_game_actions].any()
        _, _, rew, absorbing, done, _ = env.step_env(KEY, state, act([KEMPS, STOP(1), KEMPS, NOOP]))
        assert not bool(done) and not bool(absorbing.any())
        np.testing.assert_array_equal(rew, 0.0)


def test_reward_values():
    # Two teams: +1 / -1.
    env = Kemps(num_agents=4)
    state = make_state(env, *deal(env, {2: 0}))
    _, _, rew, _, _, _ = env.step_env(KEY, state, act([KEMPS, NOOP, NOOP, NOOP]))
    np.testing.assert_allclose(rew, [1, -1, 1, -1])
    _, _, rew, _, _, _ = env.step_env(KEY, state, act([NOOP, KEMPS, NOOP, NOOP]))
    np.testing.assert_allclose(rew, [1, -1, 1, -1])  # seat 1's partner (3) has no four
    _, _, rew, _, _, _ = env.step_env(KEY, state, act([NOOP, STOP(1), NOOP, NOOP]))
    np.testing.assert_allclose(rew, [-1, 1, -1, 1])
    # Three teams {0,3}, {1,4}, {2,5}.
    env = Kemps(num_agents=6)
    state = make_state(env, *deal(env, {3: 0}))
    cases = [
        ([KEMPS, NOOP, NOOP, NOOP, NOOP, NOOP], [1, -0.5, -0.5, 1, -0.5, -0.5]),  # right KEMPS
        ([NOOP, KEMPS, NOOP, NOOP, NOOP, NOOP], [0.5, -1, 0.5, 0.5, -1, 0.5]),  # wrong KEMPS
        ([NOOP, NOOP, STOP(1), NOOP, NOOP, NOOP], [-1, 0.5, 0.5, -1, 0.5, 0.5]),  # right STOP
        ([NOOP, NOOP, STOP(2), NOOP, NOOP, NOOP], [0.5, 0.5, -1, 0.5, 0.5, -1]),  # wrong STOP
    ]
    for game, expected in cases:
        _, _, rew, _, _, _ = env.step_env(KEY, state, act(game))
        np.testing.assert_allclose(rew, expected, atol=1e-6)


def _scenarios():
    """Two or three right declarations in one step, seen from seat 0's team."""
    return [
        # Seat 0 calls KEMPS on partner 2's four; seat 1 calls STOP on team {0, 2}.
        (4, {2: 0}, {0: KEMPS, 1: STOP(1)}, 0.0),
        # Seats 0 and 1 both call KEMPS, both partners hold four.
        (4, {2: 0, 3: 1}, {0: KEMPS, 1: KEMPS}, 0.0),
        # Seat 0 holds four; seat 0 (wrong) and its partner 2 (right) call KEMPS.
        (4, {0: 0}, {0: KEMPS, 2: KEMPS}, 0.0),
        # Seat 0 calls KEMPS on partner 3's four, seat 1 calls STOP on team {0, 3}
        # (right), seat 2 calls STOP on team {1, 4} (wrong): (1 - 1 + 0.5) / 3.
        (6, {3: 0}, {0: KEMPS, 1: STOP(2), 2: STOP(2)}, 1 / 6),
    ]


def _rotated_case(env, fours, calls, p):
    n = env.num_agents
    state = make_state(env, *deal(env, {(s + p) % n: r for s, r in fours.items()}))
    game = [NOOP] * n
    for seat, call in calls.items():
        game[(seat + p) % n] = call
    return state, act(game)


@pytest.mark.parametrize("n, fours, calls, expected", _scenarios())
def test_simultaneous_declarations_exact(n, fours, calls, expected):
    """Over every player order, the crafted case moved p seats on gives the
    rewards moved p seats on, so seat 0's team expects the same at every p."""
    env = Kemps(num_agents=n)
    orders = jnp.array(list(itertools.permutations(range(n))), dtype=jnp.int32)
    step = jax.jit(jax.vmap(env._step_in_order, in_axes=(None, None, 0)))
    state, action = _rotated_case(env, fours, calls, 0)
    base = np.asarray(step(state, action, orders)[2])
    np.testing.assert_allclose(base[:, 0].mean(), expected, atol=1e-6)
    for p in range(1, n):
        state, action = _rotated_case(env, fours, calls, p)
        rew = np.asarray(step(state, action, (orders + p) % n)[2])
        np.testing.assert_allclose(rew, np.roll(base, p, axis=1), atol=1e-6)


@pytest.mark.parametrize("n, fours, calls, expected", _scenarios())
def test_simultaneous_declarations_seat_neutral(n, fours, calls, expected):
    """Through step_env's random player order (there is no start player),
    seat p's team gets the same expected reward when the case is moved p
    seats on."""
    env = Kemps(num_agents=n)
    keys = jax.random.split(jax.random.PRNGKey(3), 4000)
    step = jax.jit(jax.vmap(env.step_env, in_axes=(0, None, None)))
    for p in range(n):
        state, action = _rotated_case(env, fours, calls, p)
        rew = np.asarray(step(keys, state, action)[2])[:, p]
        assert abs(rew.mean() - expected) < 0.08, (p, rew.mean())  # about 5 standard errors


def test_step_order_is_uniform_at_every_step_type():
    """The order (who acts first) is a uniform permutation, drawn at every step."""
    env = Kemps(num_agents=4)
    keys = jax.random.split(jax.random.PRNGKey(5), 8000)
    first = np.asarray(jax.vmap(lambda k: jax.random.permutation(k, 4)[0])(keys))
    np.testing.assert_allclose(np.bincount(first, minlength=4) / 8000, 0.25, atol=0.02)
    # the order seen by a swap conflict comes from step_env's key
    hands = [[0, 4, 8, 12], [16, 20, 24, 28], [32, 36, 40, 44], [1, 5, 9, 13]]
    center = [48, 17, 21, 25]
    used = {c for h in hands for c in h} | set(center)
    state = make_state(env, hands, center, [c for c in range(52) if c not in used])
    action = act([0 * R + 12, 4 * R + 12, NOOP, NOOP])
    nxt = jax.vmap(env.step_env, in_axes=(0, None, None))(keys[:2000], state, action)[0]
    seat0_won = np.asarray((nxt.agent_hands[:, 0] == 48).any(axis=1))
    assert abs(seat0_won.mean() - 0.5) < 0.05


def test_declaration_is_judged_before_this_steps_swaps():
    """Partner 2 completes four of a kind by a swap in the same step as seat 0's
    KEMPS: the call is wrong and the swap doesn't happen."""
    env = Kemps(num_agents=4)
    hands = [[0, 4, 8, 12], [16, 20, 24, 28], [36, 37, 38, 49], [1, 5, 9, 13]]
    center = [39, 44, 45, 46]
    used = {c for h in hands for c in h} | set(center)
    stock = [c for c in range(52) if c not in used]
    state = make_state(env, hands, center, stock)
    swap_49_for_9 = 12 * R + 9
    nxt, _, rew, _, done, _ = env.step_env(KEY, state, act([KEMPS, NOOP, swap_49_for_9, NOOP]))
    assert bool(done)
    np.testing.assert_allclose(rew, [-1, 1, -1, 1])
    np.testing.assert_array_equal(nxt.agent_hands, state.agent_hands)


def test_swap_conflict_goes_to_the_first_in_order():
    env = Kemps(num_agents=4)
    hands = [[0, 4, 8, 12], [16, 20, 24, 28], [32, 36, 40, 44], [1, 5, 9, 13]]
    center = [48, 17, 21, 25]  # one king (rank 12)
    used = {c for h in hands for c in h} | set(center)
    stock = [c for c in range(52) if c not in used]
    state = make_state(env, hands, center, stock)
    action = act([0 * R + 12, 4 * R + 12, NOOP, NOOP])  # seats 0 and 1 want the king
    for first, second in [(0, 1), (1, 0)]:
        order = jnp.array([first, second, 2, 3])
        nxt = env._step_in_order(state, action, order)[0]
        assert 48 in np.asarray(nxt.agent_hands[first])
        np.testing.assert_array_equal(nxt.agent_hands[second], state.agent_hands[second])
        assert int(nxt.agent_hand_counts[first, 12]) == 1
        assert int(nxt.center_counts[12]) == 0


def test_sweep_and_real_deal():
    env = Kemps(num_agents=4)
    state = make_state(env, *deal(env))
    stock_len = state.deck.shape[0]
    all_noop = act([NOOP] * 4)
    # The centre is swept and refilled from the stock.
    state = state.replace(deck_idx=jnp.int32(stock_len - 4))
    nxt, _, rew, _, done, _ = env.step_env(KEY, state, all_noop)
    assert not bool(done)
    np.testing.assert_array_equal(nxt.center_cards, state.deck[-4:])
    assert int(nxt.deck_idx) == stock_len
    # A signal step changes nothing; at the next game step the stock is
    # empty: the hand ends with no score, absorbing.
    nxt, *_ = env.step_env(KEY, nxt, act([env.signal_offset] * 4))
    nxt, _, rew, absorbing, done, _ = env.step_env(KEY, nxt, all_noop)
    assert bool(done) and bool(absorbing.all())
    np.testing.assert_array_equal(rew, 0.0)


# =============================================================================
# Rollouts
# =============================================================================


@pytest.mark.parametrize("n", [4, 6])
def test_step_rotation_equivariance(n):
    """Moving every player k seats on (state, actions and player order) moves
    the next state, observations and rewards k seats on, at every step type."""
    env = Kemps(num_agents=n)
    states, _, _, _, _ = rollout(env, seed=n, num_envs=64, num_steps=32, p_declare=0.02, p_noop=0.5)
    states = jax.tree_util.tree_map(lambda x: x.reshape((-1,) + x.shape[2:]), states)
    num = states.timestep.shape[0]
    keys = jax.random.split(jax.random.PRNGKey(7), num)
    actions = jax.vmap(lambda k, s: sample_actions(env, k, s, 0.3, 0.2))(keys, states)
    orders = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(keys[0], num))
    step = jax.jit(jax.vmap(env._step_in_order))
    nxt, obs, rew, _, done, _ = step(states, actions, orders)
    kinds = np.asarray(env.step_type(states.timestep))
    assert {PREGAME, SIGNAL, GAME} <= set(kinds.tolist())
    declarers = ((actions >= KEMPS) & (actions < env.num_game_actions)).sum(axis=1)
    assert ((declarers >= 2) & (kinds == GAME)).mean() > 0.05  # the tie-break is exercised
    for k in range(1, n):
        nxt_r, obs_r, rew_r, _, done_r, _ = step(
            jax.vmap(lambda s: rotate(s, k))(states), jnp.roll(actions, k, axis=1), (orders + k) % n
        )
        np.testing.assert_allclose(rew_r, jnp.roll(rew, k, axis=1), atol=1e-6)
        np.testing.assert_array_equal(obs_r, jnp.roll(obs, k, axis=1))
        np.testing.assert_array_equal(done_r, done)
        np.testing.assert_array_equal(nxt_r.agent_hands, jnp.roll(nxt.agent_hands, k, axis=1))
        np.testing.assert_array_equal(nxt_r.pregame_tokens, jnp.roll(nxt.pregame_tokens, k, axis=1))
        np.testing.assert_array_equal(nxt_r.signals, jnp.roll(nxt.signals, k, axis=1))
        np.testing.assert_array_equal(nxt_r.center_cards, nxt.center_cards)
        np.testing.assert_array_equal(nxt_r.deck_idx, nxt.deck_idx)


@pytest.mark.parametrize("n", [4, 6, 8])
def test_card_conservation(n):
    """Hands, centre and stock never share a card, the rank counts match the
    cards, and sweeps, Real Deals and truncations all happen."""
    env = Kemps(num_agents=n, max_game_steps=20)
    # Everyone plays NOOP in a quarter of the game steps, so the centre is swept often.
    states, actions, rewards, absorbing, dones = rollout(
        env, seed=10 + n, num_envs=32, num_steps=300, p_declare=0.0, p_noop=0.25 ** (1 / n)
    )
    stock_len = states.deck.shape[-1]

    def check(s):
        stock_live = jnp.arange(stock_len) >= s.deck_idx
        seen = (
            jnp.zeros(52).at[s.agent_hands.ravel()].add(1.0).at[s.center_cards].add(1.0)
            .at[s.deck].add(stock_live.astype(jnp.float32))
        )
        counts_ok = (s.agent_hand_counts == jax.vmap(lambda h: jnp.bincount(h // S, length=R))(s.agent_hands)).all()
        counts_ok &= (s.center_counts == jnp.bincount(s.center_cards // S, length=R)).all()
        total_ok = seen.sum() == 4 * n + 4 + stock_live.sum()
        return (seen.max() <= 1) & counts_ok & total_ok

    ok = jax.vmap(jax.vmap(check))(states)
    assert bool(ok.all())
    absorbing = np.asarray(absorbing).all(axis=-1)
    dones = np.asarray(dones)
    truncated = dones & ~absorbing
    real_deal = dones & absorbing
    assert int(real_deal.sum()) > 0 and int(truncated.sum()) > 0
    np.testing.assert_array_equal(np.asarray(states.timestep)[truncated], env.horizon - 1)
    assert (np.asarray(states.timestep)[real_deal] < env.horizon).all()
    assert not (absorbing & ~dones).any()
    np.testing.assert_array_equal(rewards, 0.0)  # nobody declared
    assert int(states.deck_idx.max()) == stock_len


@pytest.mark.parametrize("n", [4, 6, 8])
def test_zero_sum_team_rewards(n):
    env = Kemps(num_agents=n)
    k = n // 2
    states, _, rewards, _, dones = rollout(env, seed=20 + n, num_envs=64, num_steps=64, p_declare=0.1, p_noop=0.3)
    kinds = np.asarray(env.step_type(states.timestep)).reshape(-1)
    rewards = np.asarray(rewards).reshape(-1, n)
    dones = np.asarray(dones).reshape(-1)
    np.testing.assert_allclose(rewards.sum(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(rewards[:, :k], rewards[:, k:])
    assert not np.abs(rewards[~dones]).any()
    assert not dones[kinds != GAME].any()  # hands only end at game steps
    decided = rewards[np.abs(rewards).sum(axis=1) > 0]
    assert len(decided) > 100 and dones.sum() >= len(decided)
    allowed = {1.0, -1.0, 1 / (k - 1), -1 / (k - 1)}
    assert all(any(abs(v - a) < 1e-5 for a in allowed) for v in decided.ravel())
    assert np.all(np.isclose(np.abs(decided).max(axis=1), 1.0))
