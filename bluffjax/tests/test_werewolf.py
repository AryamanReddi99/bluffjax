"""Tests of the Werewolf environment, the per-player training targets
(selfplay_common) on Werewolf rollouts and the evaluation against random
(selfplay_common.werewolf_game).

Most checks run on random legal play: every reachable state of a few hundred
games is checked against the rules (legal actions, effects of the step, who
acts next, and the observation against a numpy reference), so they cover all
roles at all indices, for one and several werewolves, with hidden and with
visible votes. Games played by hand check each phase's masks and effects on
known players.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import (
    NO_REPORT,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    REPORT_HUMAN,
    REPORT_WEREWOLF,
    SEER,
    VILLAGER,
    WEREWOLF,
    max_game_length,
    num_days,
    num_nights,
)

# (num_agents, num_werewolves, visible_votes[, reveal_roles])
CONFIGS = [
    (4, 1, False),
    (5, 1, False),
    (6, 1, False),
    (7, 1, False),
    (8, 1, False),
    (6, 1, True),
    (7, 1, True),
    (6, 2, False),
    (7, 2, True),
    (8, 2, False),
    (8, 2, True),
    (9, 3, True),
    (6, 1, False, True),
    (7, 2, False, True),
    (8, 2, True, True),
]
ONE_WEREWOLF = [4, 5, 6, 7, 8]
NUM_GAMES = 400
configs = pytest.mark.parametrize("config", CONFIGS, ids=str)


def _env(n=6, werewolves=1, visible=False, reveal=False):
    return make(
        "werewolf",
        num_agents=n,
        num_werewolves=werewolves,
        visible_votes=visible,
        reveal_roles=reveal,
    )


def _np(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


@functools.lru_cache(maxsize=None)
def random_games(config, num_games=NUM_GAMES, seed=0):
    """Random legal play of num_games games with step_env (frozen once over),
    for env.horizon steps.

    Returns numpy records (T, B, ...): the state before each step, its legal
    actions, the action, rewards, done, info, the state after the step, its
    observation, and whether the step belongs to the game (live).
    """
    env = _env(*config)
    B = num_games
    state, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(carry, key):
        s, over = carry
        avail = jax.vmap(env.get_avail_actions)(s)
        k_act, k_step = jax.random.split(key)
        logits = jnp.where(avail, 0.0, -jnp.inf)
        action = jax.random.categorical(k_act, logits, axis=-1)
        ns, obs, reward, absorbing, done, info = jax.vmap(env.step_env)(
            jax.random.split(k_step, B), s, action
        )
        keep = lambda new, old: jnp.where(
            over.reshape((B,) + (1,) * (new.ndim - 1)), old, new
        )
        ns = jax.tree_util.tree_map(keep, ns, s)
        rec = dict(
            state=s,
            avail=avail,
            action=action,
            reward=reward,
            absorbing=absorbing,
            done=done,
            info=info,
            next=ns,
            obs=obs,
            live=~over,
        )
        return (ns, over | done), rec

    keys = jax.random.split(jax.random.PRNGKey(seed + 1), env.horizon)
    (_, over), rec = jax.jit(
        lambda s: jax.lax.scan(one, (s, jnp.zeros(B, bool)), keys)
    )(state)
    assert np.asarray(over).all(), "some games did not finish within the horizon"
    return _np(rec)


def _at(tree, t, b):
    return jax.tree_util.tree_map(lambda x: x[t, b], tree)


def live_steps(config):
    """(state, legal, action, next state, obs, reward, done) of every step of
    the random games."""
    rec = random_games(config)
    T, B = rec["live"].shape
    for t in range(T):
        for b in range(B):
            if rec["live"][t, b]:
                yield (
                    _at(rec["state"], t, b),
                    rec["avail"][t, b],
                    int(rec["action"][t, b]),
                    _at(rec["next"], t, b),
                    rec["obs"][t, b],
                    rec["reward"][t, b],
                    bool(rec["done"][t, b]),
                )


def seat_order(first, alive):
    n = len(alive)
    return [p % n for p in range(first, first + n) if alive[p % n]]


def named_player(cp, action, n):
    """The absolute player an action of player cp names (None: silent)."""
    m = n - 1
    return None if action == 3 * m else (cp + 1 + action % m) % n


def offset(cp, player, n):
    """The action offset with which player cp names `player`."""
    return (player - cp - 1) % n


def crafted(env, roles, **fields):
    """A reset state with the given roles (the seer to act) and fields."""
    state, _ = env.reset(jax.random.PRNGKey(0))
    roles = np.asarray(roles)
    fields = {"roles": roles, "current_player_idx": np.argmax(roles == SEER), **fields}
    return state.replace(
        **{k: jnp.asarray(v, dtype=getattr(state, k).dtype) for k, v in fields.items()}
    )


def _act(env, state, actor, action, key=0):
    assert int(state.current_player_idx) == actor
    assert bool(env.get_avail_actions(state)[action]), (actor, action)
    return env.step_env(jax.random.PRNGKey(key), state, jnp.int32(action))


def longest_game(werewolves, humans):
    """(days, nights, steps) of the longest games from the start of a night,
    by trying both outcomes of every vote (rules.md, Episode length)."""
    steps = 1 + werewolves
    humans -= 1
    if werewolves >= humans:
        return 0, 1, steps
    steps += 1 + werewolves + werewolves + humans
    rest = [(0, 0, 0)]
    if werewolves > 1:
        rest.append(longest_game(werewolves - 1, humans))
    if werewolves < humans - 1:
        rest.append(longest_game(werewolves, humans - 1))
    return (
        1 + max(r[0] for r in rest),
        1 + max(r[1] for r in rest),
        steps + max(r[2] for r in rest),
    )


def village_win_probability(werewolves, humans):
    """Chance that the humans win from the start of a night if every vote
    eliminates a uniformly random living player."""
    humans -= 1
    if werewolves >= humans:
        return 0.0
    alive = werewolves + humans
    hit = 1.0 if werewolves == 1 else village_win_probability(werewolves - 1, humans)
    miss = (
        0.0
        if werewolves >= humans - 1
        else village_win_probability(werewolves, humans - 1)
    )
    return werewolves / alive * hit + humans / alive * miss


# ------------------------------------------------------------------ references


def reference_obs(s, env):
    """The observation of rules.md from a (numpy) state, written with loops."""
    n, D, N = env.num_agents, env.num_days, env.num_nights
    cp = int(s.current_player_idx)
    role = int(s.roles[cp])

    def rel(p):
        return (int(p) - cp) % n

    role_oh = np.zeros(3)
    role_oh[role] = 1
    phase_oh = np.zeros(3)
    phase_oh[int(s.phase)] = 1
    day_oh = np.zeros(N)
    day_oh[int(s.day)] = 1
    deaths = np.zeros((n, D + N - 1))
    revealed = np.zeros((n, 3) if env.reveal_roles else (0, 3))
    seer = np.zeros((n, 2))
    for p in range(n):
        if 0 <= s.killed_day[p] < D:
            deaths[rel(p), s.killed_day[p]] = 1
        if 0 <= s.voted_out_day[p] < N - 1:
            deaths[rel(p), D + s.voted_out_day[p]] = 1
            if env.reveal_roles:
                revealed[rel(p), s.roles[p]] = 1
        if role == SEER and s.seer_results[p] == REPORT_HUMAN:
            seer[rel(p), 0] = 1
        if role == SEER and s.seer_results[p] == REPORT_WEREWOLF:
            seer[rel(p), 1] = 1
    pack = np.zeros((2, n) if env.num_werewolves > 1 else (0, n))
    if env.num_werewolves > 1 and role == WEREWOLF:
        for p in range(n):
            if p != cp and s.roles[p] == WEREWOLF:
                pack[0, rel(p)] = 1
            if s.kill_votes[p] >= 0:
                pack[1, rel(s.kill_votes[p])] += 1
    claims = np.zeros((D, n, 2 * n))
    first = np.zeros((D, n))
    for d in range(D):
        if s.first_speakers[d] >= 0:
            first[d, rel(s.first_speakers[d])] = 1
        for p in range(n):
            if s.claim_kind[d, p] == REPORT_WEREWOLF:
                claims[d, rel(p), rel(s.claim_target[d, p])] = 1
            if s.claim_kind[d, p] == REPORT_HUMAN:
                claims[d, rel(p), n + rel(s.claim_target[d, p])] = 1
    ballot_days = D if env.visible_votes else N - 1
    ballots = np.zeros((ballot_days, n, n))
    for d in range(ballot_days):
        for p in range(n):
            if (env.visible_votes or d < s.day) and s.ballots[d, p] >= 0:
                ballots[d, rel(p), rel(s.ballots[d, p])] = 1
    fields = (
        role_oh, phase_oh, day_oh, deaths, revealed, seer, pack, claims, first, ballots
    )
    return np.concatenate([x.reshape(-1) for x in fields]).astype(np.float32)


def reference_legal(s, env):
    """The legal actions of rules.md from a (numpy) state."""
    n = env.num_agents
    m = n - 1
    cp = int(s.current_player_idx)
    role = s.roles[cp]
    mask = np.zeros(3 * m + 1, bool)
    for j in range(m):
        p = (cp + 1 + j) % n
        if s.phase == PHASE_NIGHT and role == SEER:
            mask[j] = s.alive[p] and s.seer_results[p] == NO_REPORT
        elif s.phase == PHASE_NIGHT:
            mask[j] = s.alive[p] and s.roles[p] != WEREWOLF
        elif s.phase == PHASE_VOTE:
            mask[j] = s.alive[p]
        elif role == SEER:
            mask[m + j] = s.seer_results[p] == REPORT_WEREWOLF
            mask[2 * m + j] = s.seer_results[p] == REPORT_HUMAN
        else:
            mask[m + j] = mask[2 * m + j] = True
    mask[3 * m] = s.phase == PHASE_CLAIM
    return mask


# ------------------------------------------------------------------------ sizes


@configs
def test_sizes(config):
    n, w, visible = config[:3]
    env = _env(*config)
    D, N, horizon = longest_game(w, n - w)
    assert (env.num_days, env.num_nights) == (D, N) == (num_days(n, w), num_nights(n, w))
    assert N in (D, D + 1)
    assert env.num_actions == 3 * (n - 1) + 1 == env.action_space().n
    assert env.obs_dim == env.observation_space().n == (
        6 + N + n * (D + N - 1) + (3 * n if env.reveal_roles else 0)
        + 2 * n + (2 * n if w > 1 else 0)
        + 2 * n * n * D + n * D + n * n * (D if visible else N - 1)
    )
    assert env.horizon == max_game_length(n, w) == horizon
    _, obs = env.reset(jax.random.PRNGKey(0))
    assert obs.shape == (env.obs_dim,) and obs.dtype == jnp.float32


@pytest.mark.parametrize("n", ONE_WEREWOLF + [9, 10])
def test_sizes_with_one_werewolf(n):
    D, N = (n - 2) // 2, (n - 1) // 2
    assert (num_days(n), num_nights(n)) == (D, N)
    assert max_game_length(n) == 2 * N + sum(n - 2 * d + 1 for d in range(D))


def test_sizes_of_the_rules():
    """The examples of rules.md."""
    lengths = {
        (6, 1): (2, 2, 16), (7, 1): (2, 3, 20), (6, 2): (2, 2, 18),
        (7, 2): (2, 3, 22), (8, 2): (3, 3, 31), (10, 3): (4, 4, 50),
    }
    for (n, w), expected in lengths.items():
        assert (num_days(n, w), num_nights(n, w), max_game_length(n, w)) == expected
    obs_dims = {
        (6, 1, False): 230, (6, 1, True): 266, (8, 2, False): 617, (8, 2, True): 681,
        (8, 2, True, True): 705,
    }
    for config, expected in obs_dims.items():
        assert _env(*config).obs_dim == expected


def test_default_is_six_players_one_werewolf_hidden_votes():
    env = make("werewolf")
    assert (env.num_agents, env.obs_dim, env.num_actions, env.horizon) == (6, 230, 16, 16)
    assert (env.num_days, env.num_nights) == (2, 2)
    assert env.num_werewolves == 1 and not env.visible_votes and not env.reveal_roles


@pytest.mark.parametrize(
    "n, w", [(0, 1), (1, 1), (2, 1), (3, 1), (4, 2), (5, 2), (7, 3), (6, 0)]
)
def test_too_few_players_raise(n, w):
    with pytest.raises(ValueError):
        make("werewolf", num_agents=n, num_werewolves=w)


@configs
def test_deal_and_first_seat_are_uniform(config):
    """The werewolves, one seer, the seer to act first; every seat is a
    werewolf, the seer and the first seat equally often, and with one
    werewolf every (werewolf, seer) seating."""
    n, w = config[:2]
    env = _env(*config)
    B = 6000
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(3), B))
    s = _np(states)
    assert ((s.roles == WEREWOLF).sum(-1) == w).all()
    assert ((s.roles == SEER).sum(-1) == 1).all()
    assert ((s.roles == VILLAGER).sum(-1) == n - w - 1).all()
    seer = (s.roles == SEER).argmax(-1)
    np.testing.assert_array_equal(s.current_player_idx, seer)
    assert (s.phase == PHASE_NIGHT).all() and (s.day == 0).all() and s.alive.all()
    assert (s.kill_votes == -1).all()

    def uniform(counts, p):
        assert np.abs(counts / B - p).max() < 5 * np.sqrt(p * (1 - p) / B)

    uniform((s.roles == WEREWOLF).sum(0), w / n)
    uniform(np.bincount(seer, minlength=n), 1 / n)
    uniform(np.bincount(s.start_player_idx, minlength=n), 1 / n)
    if w == 1:
        werewolf = (s.roles == WEREWOLF).argmax(-1)
        pairs = np.bincount(werewolf * n + seer, minlength=n * n).reshape(n, n)
        assert (np.diag(pairs) == 0).all()
        uniform(pairs[~np.eye(n, dtype=bool)], 1 / (n * (n - 1)))


# ------------------------------------------------------------------ random play


@configs
def test_observation_and_legal_actions_match_the_rules(config):
    env = _env(*config)
    count = 0
    for s, legal, _, ns, obs, _, done in live_steps(config):
        np.testing.assert_array_equal(legal, reference_legal(s, env))
        assert legal.any()
        cp = s.current_player_idx
        assert s.alive[cp]
        if s.phase != PHASE_VOTE:
            assert s.roles[cp] != VILLAGER
        if not done:
            np.testing.assert_array_equal(obs, reference_obs(ns, env))
        count += 1
    assert count > 5 * NUM_GAMES
    state, obs = env.reset(jax.random.PRNGKey(5))
    np.testing.assert_array_equal(np.asarray(obs), reference_obs(_np(state), env))


@configs
def test_no_legal_action_once_the_game_is_over(config):
    env = _env(*config)
    rec = random_games(config)
    final = jax.tree_util.tree_map(lambda x: jnp.asarray(x[-1]), rec["next"])
    assert np.asarray(final.done).all()
    assert not np.asarray(jax.vmap(env.get_avail_actions)(final)).any()


@configs
def test_effects_of_a_step(config):
    """What a step changes, and nothing else."""
    n = config[0]
    for s, _, action, ns, _, _, done in live_steps(config):
        cp = int(s.current_player_idx)
        target = named_player(cp, action, n)
        d = int(s.day)
        werewolf = s.roles == WEREWOLF
        exp = {
            k: getattr(s, k).copy()
            for k in (
                "roles", "alive", "seer_results", "killed_day", "voted_out_day",
                "claim_kind", "claim_target", "ballots", "kill_votes",
            )
        }
        if s.phase == PHASE_NIGHT and s.roles[cp] == SEER:
            exp["seer_results"][target] = (
                REPORT_WEREWOLF if werewolf[target] else REPORT_HUMAN
            )
        elif s.phase == PHASE_NIGHT:
            assert werewolf[cp] and not werewolf[target] and s.kill_votes[cp] == -1
            exp["kill_votes"][cp] = target
            if s.phase_progress + 1 == (s.alive & werewolf).sum():
                counts = np.bincount(exp["kill_votes"][s.alive & werewolf], minlength=n)
                (victim,) = np.flatnonzero(s.alive & ~ns.alive)
                assert counts[victim] == counts.max()
                exp["alive"][victim] = False
                exp["killed_day"][victim] = d
        elif s.phase == PHASE_CLAIM and target is not None:
            m = n - 1
            exp["claim_kind"][d, cp] = REPORT_WEREWOLF if action < 2 * m else REPORT_HUMAN
            exp["claim_target"][d, cp] = target
        elif s.phase == PHASE_VOTE:
            exp["ballots"][d, cp] = target
            if s.phase_progress + 1 == s.alive.sum():
                counts = np.bincount(exp["ballots"][d][s.alive], minlength=n)
                (out,) = np.flatnonzero(s.alive & ~ns.alive)
                assert counts[out] == counts.max()
                exp["alive"][out] = False
                exp["voted_out_day"][out] = d
                if not done:  # the next night
                    exp["kill_votes"][:] = -1
        for k, v in exp.items():
            np.testing.assert_array_equal(getattr(ns, k), v, err_msg=k)
        assert ns.timestep == s.timestep + 1
        assert bool(ns.done) == done


@configs
def test_turn_order(config):
    """Who acts after each step (rules.md, Phases and Turn order)."""
    n = config[0]
    for s, _, _, ns, _, _, done in live_steps(config):
        if done:
            continue
        cp = int(s.current_player_idx)
        werewolf = s.roles == WEREWOLF
        seer = int(np.argmax(s.roles == SEER))
        d = int(s.day)
        claimer = werewolf.copy()
        claimer[seer] = True
        if s.phase == PHASE_NIGHT:
            # the werewolves, in seat order from the night's reference seat
            pack = [p for p in seat_order(int(s.start_player_idx), s.alive) if werewolf[p]]
            if cp == seer:
                assert s.phase_progress == 0
                expected = (PHASE_NIGHT, d, pack[0])
            else:
                turn = pack.index(cp)
                assert turn == s.phase_progress
                if turn + 1 < len(pack):
                    expected = (PHASE_NIGHT, d, pack[turn + 1])
                else:
                    first = seat_order(int(s.start_player_idx), ns.alive)[0]
                    assert ns.first_speakers[d] == first == ns.start_player_idx
                    claimers = [p for p in seat_order(first, ns.alive) if claimer[p]]
                    expected = (PHASE_CLAIM, d, claimers[0])
        elif s.phase == PHASE_CLAIM:
            first = int(s.first_speakers[d])
            claimers = [p for p in seat_order(first, s.alive) if claimer[p]]
            turn = claimers.index(cp)
            assert turn == s.phase_progress
            if turn + 1 < len(claimers):
                expected = (PHASE_CLAIM, d, claimers[turn + 1])
            else:
                expected = (PHASE_VOTE, d, first)
        else:
            first = int(s.first_speakers[d])
            voters = seat_order(first, s.alive)
            turn = voters.index(cp)
            assert turn == s.phase_progress
            if turn + 1 < len(voters):
                expected = (PHASE_VOTE, d, voters[turn + 1])
            else:
                unchecked = [
                    p
                    for p in range(n)
                    if ns.alive[p] and p != seer and ns.seer_results[p] == NO_REPORT
                ]
                reference = (first + 1) % n
                pack = [p for p in seat_order(reference, ns.alive) if werewolf[p]]
                actor = seer if ns.alive[seer] and unchecked else pack[0]
                expected = (PHASE_NIGHT, d + 1, actor)
                assert ns.start_player_idx == reference
        assert (int(ns.phase), int(ns.day), int(ns.current_player_idx)) == expected


@configs
def test_games_end_as_soon_as_a_team_has_won(config):
    """A game is over exactly when no werewolf is alive (the humans win) or
    the living werewolves are at least as many as the living humans (the
    werewolves win); the winners get +10 and the losers -10 on that step, 0
    on every other; lengths are within the horizon and reach it, and so do
    the days and nights."""
    env = _env(*config)
    rec = random_games(config, num_games=4000, seed=11)
    lengths = rec["live"].sum(0)
    assert lengths.max() == env.horizon and lengths.min() >= 3
    days = rec["state"].day[rec["live"]]
    in_day = rec["state"].phase[rec["live"]] != PHASE_NIGHT
    assert days.max() == env.num_nights - 1
    assert days[in_day].max() == env.num_days - 1
    for s, _, _, ns, _, reward, done in live_steps(config):
        werewolf = s.roles == WEREWOLF
        werewolves = (ns.alive & werewolf).sum()
        humans = (ns.alive & ~werewolf).sum()
        assert not s.done
        assert done == (werewolves == 0 or werewolves >= humans)
        if done:
            assert ns.game_winner == (1 if werewolves > 0 else 0)
            np.testing.assert_array_equal(
                reward, np.where(werewolf == (werewolves > 0), 10.0, -10.0)
            )
            assert ns.absorbing.all()
        else:
            assert ns.game_winner == -1 and not reward.any() and not ns.absorbing.any()


@configs
def test_random_play_village_win_rate(config):
    """Uniformly random votes eliminate a uniformly random living player; with
    one werewolf the village then wins with
    1 - prod_d (1 - 1 / players alive on day d)."""
    n, w = config[:2]
    expected = village_win_probability(w, n - w)
    if w == 1:
        np.testing.assert_allclose(
            expected, 1 - np.prod([1 - 1 / (n - 2 * d - 1) for d in range(num_days(n))])
        )
    roles, total = random_outcomes(config, num_games=20000, seed=7)
    village = (total > 0)[roles == SEER]
    assert abs(village.mean() - expected) < 5 * np.sqrt(expected * (1 - expected) / 20000)
    if config == (6, 1, False):
        np.testing.assert_allclose(expected, 7 / 15)
    if config == (8, 2, False):
        np.testing.assert_allclose(expected, 24 / 105)


@functools.lru_cache(maxsize=None)
def random_outcomes(config, num_games, seed):
    """Roles and total rewards of num_games random games."""
    env = _env(*config)
    n = config[0]
    B = num_games
    state, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(carry, key):
        s, over, total = carry
        avail = jax.vmap(env.get_avail_actions)(s)
        k_act, k_step = jax.random.split(key)
        action = jax.random.categorical(k_act, jnp.where(avail, 0.0, -jnp.inf), axis=-1)
        ns, _, reward, _, done, _ = jax.vmap(env.step_env)(
            jax.random.split(k_step, B), s, action
        )
        ns = jax.tree_util.tree_map(
            lambda new, old: jnp.where(
                over.reshape((B,) + (1,) * (new.ndim - 1)), old, new
            ),
            ns,
            s,
        )
        total = total + jnp.where(over[:, None], 0.0, reward)
        return (ns, over | done, total), None

    keys = jax.random.split(jax.random.PRNGKey(seed + 1), env.horizon)
    init = (state, jnp.zeros(B, bool), jnp.zeros((B, n)))
    (_, over, total), _ = jax.jit(lambda c: jax.lax.scan(one, c, keys))(init)
    assert np.asarray(over).all()
    return np.asarray(state.roles), np.asarray(total)


# ---------------------------------------------------------------- seat symmetry


def rotate(s, k, n):
    """The same game with every player moved k seats on."""

    def player(x):
        return jnp.where(x >= 0, (x + k) % n, x)

    return s.replace(
        roles=jnp.roll(s.roles, k),
        alive=jnp.roll(s.alive, k),
        seer_results=jnp.roll(s.seer_results, k),
        killed_day=jnp.roll(s.killed_day, k),
        voted_out_day=jnp.roll(s.voted_out_day, k),
        current_player_idx=player(s.current_player_idx),
        start_player_idx=player(s.start_player_idx),
        first_speakers=player(s.first_speakers),
        claim_kind=jnp.roll(s.claim_kind, k, axis=1),
        claim_target=jnp.roll(player(s.claim_target), k, axis=1),
        ballots=jnp.roll(player(s.ballots), k, axis=1),
        kill_votes=jnp.roll(player(s.kill_votes), k),
    )


@configs
def test_seat_rotation_equivariance(config):
    """Observations and legal actions name players relative to the player to
    act, so moving everybody k seats on changes neither."""
    n = config[0]
    env = _env(*config)
    rec = random_games(config)
    T, B = rec["live"].shape
    flat = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x.reshape((T * B,) + x.shape[2:])), rec["state"]
    )
    obs = jax.vmap(env.obs_from_state)(flat)
    avail = jax.vmap(env.get_avail_actions)(flat)
    for k in range(1, n):
        moved = jax.vmap(lambda s: rotate(s, k, n))(flat)
        np.testing.assert_array_equal(jax.vmap(env.obs_from_state)(moved), obs)
        np.testing.assert_array_equal(jax.vmap(env.get_avail_actions)(moved), avail)


# ------------------------------------------------------------- games by hand


ROLES = [VILLAGER, WEREWOLF, SEER, VILLAGER, VILLAGER, VILLAGER]


def _first_day(env):
    """Seats: 1 the werewolf, 2 the seer. Night 0: the seer checks the
    werewolf, the werewolf kills seat 4. Day 0 (first seat drawn: 4, dead, so
    seat 5 speaks first): the werewolf reports the dead seat 4 a werewolf, the
    seer reports the werewolf. Returns the state at the first vote."""
    n, m = 6, 5
    s = crafted(env, ROLES, start_player_idx=4)
    legal = np.asarray(env.get_avail_actions(s))
    np.testing.assert_array_equal(legal, [True] * m + [False] * (2 * m + 1))
    s, *_ = _act(env, s, 2, offset(2, 1, n))
    assert int(s.seer_results[1]) == REPORT_WEREWOLF and int(s.phase) == PHASE_NIGHT
    # the werewolf may kill any other player
    np.testing.assert_array_equal(
        np.asarray(env.get_avail_actions(s)), [True] * m + [False] * (2 * m + 1)
    )
    s, *_ = _act(env, s, 1, offset(1, 4, n))
    assert not bool(s.alive[4]) and int(s.killed_day[4]) == 0
    assert int(s.phase) == PHASE_CLAIM and int(s.first_speakers[0]) == 5
    # seat order from seat 5: the werewolf (1) claims before the seer (2);
    # it may make any report, also about the dead seat 4
    np.testing.assert_array_equal(
        np.asarray(env.get_avail_actions(s)), [False] * m + [True] * (2 * m + 1)
    )
    s, *_ = _act(env, s, 1, m + offset(1, 4, n))
    assert int(s.claim_kind[0, 1]) == REPORT_WEREWOLF and int(s.claim_target[0, 1]) == 4
    # the seer has one result: its only report is "seat 1 is a werewolf"
    legal = np.zeros(3 * m + 1, bool)
    legal[[m + offset(2, 1, n), 3 * m]] = True
    np.testing.assert_array_equal(np.asarray(env.get_avail_actions(s)), legal)
    s, obs, *_ = _act(env, s, 2, m + offset(2, 1, n))
    assert int(s.phase) == PHASE_VOTE and int(s.current_player_idx) == 5
    return s, obs


def _vote(env, s, ballots, key=0):
    """The living players vote in seat order: ballots = {voter: voted for}."""
    out = None
    for voter in seat_order(int(s.start_player_idx), np.asarray(s.alive)):
        # a voter may name any other living player and nothing else
        legal = np.zeros(env.num_actions, bool)
        for p in np.flatnonzero(np.asarray(s.alive)):
            if p != voter:
                legal[offset(voter, p, env.num_agents)] = True
        np.testing.assert_array_equal(np.asarray(env.get_avail_actions(s)), legal)
        out = _act(env, s, voter, offset(voter, ballots[voter], env.num_agents), key)
        s = out[0]
    return out


def test_game_by_hand_the_village_wins():
    env = _env()
    s, obs = _first_day(env)
    # the observation of seat 5 at its vote: a villager, vote phase, day 0
    obs = np.asarray(obs)
    np.testing.assert_array_equal(obs[:8], [1, 0, 0, 0, 0, 1, 1, 0])
    deaths = obs[8:26].reshape(6, 3)
    assert deaths.sum() == 1 and deaths[(4 - 5) % 6, 0] == 1  # seat 4, killed in night 0
    assert not obs[26:38].any()  # a villager sees no seer results
    claims = obs[38:182].reshape(2, 6, 12)
    assert claims.sum() == 2
    assert claims[0, (1 - 5) % 6, (4 - 5) % 6] == 1  # seat 1: "seat 4 is a werewolf"
    assert claims[0, (2 - 5) % 6, (1 - 5) % 6] == 1  # seat 2: "seat 1 is a werewolf"
    first = obs[182:194].reshape(2, 6)
    assert first.sum() == 1 and first[0, 0] == 1  # itself
    assert not obs[194:].any()  # no vote is over

    s, obs, reward, absorbing, done, info = _vote(env, s, {5: 1, 0: 1, 1: 2, 2: 1, 3: 2})
    assert bool(done) and int(s.game_winner) == 0 and bool(absorbing.all())
    assert not bool(s.alive[1]) and int(s.voted_out_day[1]) == 0
    np.testing.assert_array_equal(reward, [10, -10, 10, 10, 10, 10])
    np.testing.assert_array_equal(info["game_winner"], [1, 0, 1, 1, 1, 1])
    assert not np.asarray(env.get_avail_actions(s)).any()


def test_game_by_hand_the_werewolf_survives():
    env = _env()
    n, m = 6, 5
    s, _ = _first_day(env)
    # ballots are hidden while the vote goes on
    for voter, target in [(5, 3), (0, 3)]:
        s, obs, *_ = _act(env, s, voter, offset(voter, target, n))
        assert not np.asarray(obs)[194:].any()
    s, *_ = _act(env, s, 1, offset(1, 3, n))
    s, *_ = _act(env, s, 2, offset(2, 1, n))
    s, obs, reward, _, done, _ = _act(env, s, 3, offset(3, 1, n))
    # seat 3 is voted out with 3 votes to 2; night 1, the seer to act
    assert not bool(done) and not reward.any()
    assert not bool(s.alive[3]) and int(s.voted_out_day[3]) == 0
    assert (int(s.phase), int(s.day), int(s.current_player_idx)) == (PHASE_NIGHT, 1, 2)
    assert int(s.start_player_idx) == 0  # the seat after day 0's first speaker
    obs = np.asarray(obs)
    np.testing.assert_array_equal(obs[:8], [0, 0, 1, 1, 0, 0, 0, 1])
    deaths = obs[8:26].reshape(6, 3)
    assert deaths.sum() == 2 and deaths[(4 - 2) % 6, 0] == 1 and deaths[(3 - 2) % 6, 2] == 1
    seer = obs[26:38].reshape(6, 2)
    assert seer.sum() == 1 and seer[(1 - 2) % 6, 1] == 1
    ballots = obs[194:].reshape(6, 6)
    assert ballots.sum() == 5
    for voter, target in [(5, 3), (0, 3), (1, 3), (2, 1), (3, 1)]:
        assert ballots[(voter - 2) % 6, (target - 2) % 6] == 1
    # the seer may check the living players it has not checked: seats 0 and 5
    legal = np.zeros(3 * m + 1, bool)
    legal[[offset(2, 0, n), offset(2, 5, n)]] = True
    np.testing.assert_array_equal(np.asarray(env.get_avail_actions(s)), legal)
    s, *_ = _act(env, s, 2, offset(2, 0, n))
    assert int(s.seer_results[0]) == REPORT_HUMAN
    # the werewolf kills the seer, which keeps what it has learned
    s, *_ = _act(env, s, 1, offset(1, 2, n))
    assert not bool(s.alive[2]) and int(s.killed_day[2]) == 1
    # day 1: seat 0 speaks first, only the werewolf has a claim turn
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_CLAIM, 1)
    assert int(s.first_speakers[1]) == 0
    s, *_ = _act(env, s, 1, 3 * m)
    assert not np.asarray(s.claim_kind[1]).any()
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_VOTE, 0)
    # a three-way tie: every living player is eliminated about as often, and
    # the game ends either way
    outcomes = []
    for key in range(300):
        final, _, reward, _, done, _ = _vote(env, s, {0: 1, 1: 5, 5: 0}, key)
        assert bool(done)
        (out,) = np.flatnonzero(np.asarray(s.alive) & ~np.asarray(final.alive))
        assert int(final.game_winner) == (0 if out == 1 else 1)
        np.testing.assert_array_equal(
            reward, [10, -10, 10, 10, 10, 10] if out == 1 else [-10, 10, -10, -10, -10, -10]
        )
        outcomes.append(out)
    counts = np.bincount(outcomes, minlength=n)
    assert set(np.flatnonzero(counts)) == {0, 1, 5} and counts[[0, 1, 5]].min() > 60


def test_game_by_hand_revealed_roles():
    """reveal_roles: the role of a player voted out is shown from the next
    step on, that of a player killed at night never."""
    env = _env(reveal=True)
    n = 6
    assert env.obs_dim == 230 + 18
    s, obs = _first_day(env)
    assert not np.asarray(obs)[26:44].any()  # nobody has been voted out
    for voter, target in [(5, 3), (0, 3), (1, 3), (2, 1)]:
        s, *_ = _act(env, s, voter, offset(voter, target, n))
    s, obs, *_ = _act(env, s, 3, offset(3, 1, n))
    # seat 3, a villager, is voted out; the seer (seat 2) acts in night 1
    assert int(s.voted_out_day[3]) == 0 and int(s.current_player_idx) == 2
    obs = np.asarray(obs)
    deaths = obs[8:26].reshape(6, 3)
    assert deaths[(4 - 2) % 6, 0] == 1 and deaths[(3 - 2) % 6, 2] == 1
    revealed = obs[26:44].reshape(6, 3)
    assert revealed.sum() == 1 and revealed[(3 - 2) % 6, VILLAGER] == 1
    seer = obs[44:56].reshape(6, 2)
    assert seer.sum() == 1 and seer[(1 - 2) % 6, 1] == 1
    # the rest of the observation is that of the game without revealed roles
    hidden = _env()
    np.testing.assert_array_equal(
        np.delete(obs, np.arange(26, 44)), np.asarray(hidden.obs_from_state(s))
    )
    # the werewolf kills the seer: no role is shown for it
    s, *_ = _act(env, s, 2, offset(2, 0, n))
    s, obs, *_ = _act(env, s, 1, offset(1, 2, n))
    revealed = np.asarray(obs)[26:44].reshape(6, 3)
    assert revealed.sum() == 1 and revealed[(3 - 1) % 6, VILLAGER] == 1


def test_game_by_hand_revealed_werewolf_and_seer():
    """8 players, 2 werewolves: a werewolf and the seer are voted out and
    shown as such to the next players to act."""
    env = _env(8, 2, True, True)
    n = 8
    roles = [VILLAGER, WEREWOLF, SEER, VILLAGER, WEREWOLF, VILLAGER, VILLAGER, VILLAGER]
    s = crafted(env, roles)
    s = s.replace(
        alive=s.alive.at[1].set(False).at[2].set(False).at[0].set(False),
        voted_out_day=s.voted_out_day.at[1].set(0).at[2].set(1),
        killed_day=s.killed_day.at[0].set(0),
        day=jnp.int32(2),
        phase=jnp.int32(PHASE_VOTE),
        current_player_idx=jnp.int32(5),
    )
    obs = np.asarray(env.obs_from_state(s))
    start = 9 + n * 5
    revealed = obs[start : start + 3 * n].reshape(n, 3)
    assert revealed.sum() == 2
    assert revealed[(1 - 5) % n, WEREWOLF] == 1 and revealed[(2 - 5) % n, SEER] == 1
    np.testing.assert_array_equal(obs, reference_obs(_np(s), env))


def test_seer_gets_no_night_turn_without_somebody_to_check():
    """7 players, last night: the seer has checked both other living players,
    so the werewolf acts at once (and wins)."""
    env = _env(7)
    roles = [SEER, WEREWOLF, VILLAGER, VILLAGER, VILLAGER, VILLAGER, VILLAGER]
    alive = [True, True, True, True, False, False, False]
    results = [NO_REPORT, REPORT_WEREWOLF, REPORT_HUMAN, NO_REPORT, REPORT_HUMAN, 0, 0]
    s = crafted(
        env, roles, alive=alive, seer_results=results, phase=PHASE_VOTE, day=1,
        current_player_idx=0, start_player_idx=0, first_speakers=[5, 0],
        killed_day=[-1, -1, -1, -1, 0, 1, -1], voted_out_day=[-1, -1, -1, -1, -1, -1, 0],
    )
    s, *_ = _vote(env, s, {0: 3, 1: 3, 2: 3, 3: 1})
    assert not bool(s.alive[3]) and not bool(s.done)
    assert (int(s.phase), int(s.day), int(s.current_player_idx)) == (PHASE_NIGHT, 2, 1)
    s, _, reward, _, done, _ = _act(env, s, 1, offset(1, 2, 7))
    assert bool(done) and int(s.game_winner) == 1
    np.testing.assert_array_equal(reward, [-10, 10, -10, -10, -10, -10, -10])


# Seats: 1 and 4 the werewolves, 2 the seer
PACK_ROLES = [VILLAGER, WEREWOLF, SEER, VILLAGER, WEREWOLF, VILLAGER, VILLAGER, VILLAGER]


def test_game_by_hand_two_werewolves_visible_votes():
    """8 players, 2 werewolves, visible votes. The werewolves name the kill
    in turn and see each other and each other's names; a later voter sees the
    earlier ballots; a vote that removes one werewolf does not end the game;
    the last werewolf acts alone."""
    env = _env(8, 2, True)
    n, m = 8, 7
    # layout: role 0:3, phase 3:6, day 6:9, deaths 9:49, seer 49:65,
    # other werewolves 65:73, kill names 73:81, claims 81:465, first speakers
    # 465:489, ballots 489:681
    assert env.obs_dim == 681
    s = crafted(env, PACK_ROLES, start_player_idx=6)
    s, obs, *_ = _act(env, s, 2, offset(2, 1, n))
    # the werewolves act in seat order from seat 6: seat 1, then seat 4
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_NIGHT, 1)
    obs = np.asarray(obs)
    np.testing.assert_array_equal(obs[:9], [0, 1, 0, 1, 0, 0, 1, 0, 0])
    pack = obs[65:81].reshape(2, 8)
    assert pack[0].sum() == 1 and pack[0, (4 - 1) % 8] == 1  # its partner
    assert not pack[1].any()  # nobody has been named yet
    # it may name any human, not its partner
    legal = np.zeros(3 * m + 1, bool)
    legal[[offset(1, p, n) for p in (0, 2, 3, 5, 6, 7)]] = True
    np.testing.assert_array_equal(np.asarray(env.get_avail_actions(s)), legal)
    s, obs, *_ = _act(env, s, 1, offset(1, 5, n))
    assert bool(s.alive.all()) and int(s.kill_votes[1]) == 5
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_NIGHT, 4)
    pack = np.asarray(obs)[65:81].reshape(2, 8)
    assert pack[0].sum() == 1 and pack[0, (1 - 4) % 8] == 1
    assert pack[1].sum() == 1 and pack[1, (5 - 4) % 8] == 1  # seat 1 named seat 5

    # a split: each of the two named players dies about as often
    victims = []
    for key in range(200):
        t, *_ = _act(env, s, 4, offset(4, 0, n), key)
        (victim,) = np.flatnonzero(~np.asarray(t.alive))
        victims.append(victim)
    counts = np.bincount(victims, minlength=n)
    assert set(np.flatnonzero(counts)) == {0, 5} and counts[[0, 5]].min() > 60

    # they agree on seat 5. Day 0: seat 6 speaks first; the claim turns go to
    # seats 1, 2 and 4
    s, obs, *_ = _act(env, s, 4, offset(4, 5, n))
    assert not bool(s.alive[5]) and int(s.killed_day[5]) == 0
    assert int(s.first_speakers[0]) == 6
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_CLAIM, 1)
    pack = np.asarray(obs)[65:81].reshape(2, 8)
    assert pack[1].sum() == 2 and pack[1, (5 - 1) % 8] == 2  # both named seat 5
    # a werewolf may make any report, also about its partner
    np.testing.assert_array_equal(
        np.asarray(env.get_avail_actions(s)), [False] * m + [True] * (2 * m + 1)
    )
    s, *_ = _act(env, s, 1, 2 * m + offset(1, 4, n))  # "seat 4 is not a werewolf"
    assert int(s.current_player_idx) == 2
    s, obs, *_ = _act(env, s, 2, m + offset(2, 1, n))  # "seat 1 is a werewolf"
    assert int(s.current_player_idx) == 4
    obs = np.asarray(obs)
    assert not obs[49:65].any()  # a werewolf sees no seer results
    s, obs, *_ = _act(env, s, 4, m + offset(4, 1, n))  # its partner "a werewolf"
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_VOTE, 6)
    obs = np.asarray(obs)
    assert not obs[65:81].any()  # a villager sees nothing of the pack
    claims = obs[81:465].reshape(3, 8, 16)
    assert claims.sum() == 3
    assert claims[0, (1 - 6) % 8, 8 + (4 - 6) % 8] == 1
    assert claims[0, (2 - 6) % 8, (1 - 6) % 8] == 1
    assert claims[0, (4 - 6) % 8, (1 - 6) % 8] == 1
    assert not obs[489:].any()

    # the vote, from seat 6: every voter sees the ballots cast before its own
    votes = [(6, 1), (7, 3), (0, 1), (1, 3), (2, 1), (3, 1), (4, 3)]
    for i, (voter, target) in enumerate(votes):
        ballots = np.asarray(env.obs_from_state(s))[489:].reshape(3, 8, 8)
        assert ballots.sum() == i and not ballots[1:].any()
        for earlier, named in votes[:i]:
            assert ballots[0, (earlier - voter) % 8, (named - voter) % 8] == 1
        s, obs, reward, _, done, _ = _act(env, s, voter, offset(voter, target, n))
    # seat 1, a werewolf, is voted out 4 to 3: the game goes on with one
    assert not bool(done) and not reward.any()
    assert not bool(s.alive[1]) and int(s.voted_out_day[1]) == 0
    assert (int(s.phase), int(s.day), int(s.current_player_idx)) == (PHASE_NIGHT, 1, 2)
    assert int(s.start_player_idx) == 7 and (np.asarray(s.kill_votes) == -1).all()
    ballots = np.asarray(obs)[489:].reshape(3, 8, 8)
    assert ballots.sum() == 7  # the vote that is over stays on the record

    # night 1: the seer finds seat 4; the last werewolf kills it on its own
    s, obs, *_ = _act(env, s, 2, offset(2, 4, n))
    assert int(s.seer_results[4]) == REPORT_WEREWOLF and int(s.current_player_idx) == 4
    pack = np.asarray(obs)[65:81].reshape(2, 8)
    assert pack[0].sum() == 1 and pack[0, (1 - 4) % 8] == 1  # its dead partner
    assert not pack[1].any()  # the names of night 0 are gone
    s, *_ = _act(env, s, 4, offset(4, 2, n))
    assert not bool(s.alive[2]) and int(s.killed_day[2]) == 1
    # day 1: seat 7 speaks first; only the werewolf has a claim turn
    assert int(s.first_speakers[1]) == 7
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_CLAIM, 4)
    s, *_ = _act(env, s, 4, m + offset(4, 0, n))
    assert (int(s.phase), int(s.current_player_idx)) == (PHASE_VOTE, 7)
    s, _, reward, absorbing, done, info = _vote(env, s, {7: 0, 0: 4, 3: 4, 4: 0, 6: 4})
    assert bool(done) and int(s.game_winner) == 0 and bool(absorbing.all())
    np.testing.assert_array_equal(reward, [10, -10, 10, 10, -10, 10, 10, 10])
    np.testing.assert_array_equal(info["game_winner"], [1, 0, 1, 1, 0, 1, 1, 1])


def test_two_werewolves_win_at_parity():
    """8 players: two werewolves and three humans after night 1; a human is
    voted out and the werewolves, as many as the humans, win at once."""
    env = _env(8, 2, False)
    alive = [True, True, True, True, True, False, False, False]
    s = crafted(
        env, PACK_ROLES, alive=alive, phase=PHASE_VOTE, day=1, current_player_idx=0,
        start_player_idx=0, first_speakers=[6, 0, -1],
        killed_day=[-1, -1, -1, -1, -1, 0, -1, 1], voted_out_day=[-1] * 6 + [0, -1],
    )
    s, _, reward, _, done, _ = _vote(env, s, {0: 1, 1: 3, 2: 1, 3: 4, 4: 3})
    # seats 1 and 3 have two votes each: either a werewolf goes and the game
    # goes on, or a human goes and the werewolves win
    out = int(np.flatnonzero(np.asarray(alive) & ~np.asarray(s.alive))[0])
    assert out in (1, 3)
    if out == 3:
        assert bool(done) and int(s.game_winner) == 1
        np.testing.assert_array_equal(reward, [-10, 10, -10, -10, 10, -10, -10, -10])
    else:
        assert not bool(done) and int(s.phase) == PHASE_NIGHT and int(s.day) == 2
    s = crafted(
        env, PACK_ROLES, alive=alive, phase=PHASE_VOTE, day=1, current_player_idx=0,
        start_player_idx=0, first_speakers=[6, 0, -1],
        killed_day=[-1, -1, -1, -1, -1, 0, -1, 1], voted_out_day=[-1] * 6 + [0, -1],
    )
    s, _, reward, _, done, _ = _vote(env, s, {0: 3, 1: 3, 2: 1, 3: 4, 4: 3})
    assert bool(done) and int(s.game_winner) == 1 and not bool(s.alive[3])
    np.testing.assert_array_equal(reward, [-10, 10, -10, -10, 10, -10, -10, -10])


# ---------------------------------------------------------------- training code


def _selfplay_common():
    for dep in ("distrax", "hydra", "optax"):
        pytest.importorskip(dep)
    from bluffjax.examples import selfplay_common

    return selfplay_common


def _next_decisions(dones, players, last_player):
    """For each (t, b): the step of the acting player's next decision in the
    same game (-1 if none in the rollout), whether the game ends before it,
    and whether it is the decision at the rollout cut-off (t' = T)."""
    T, B = players.shape
    nxt = np.full((T, B), -1)
    terminal = np.zeros((T, B), bool)
    cutoff = np.zeros((T, B), bool)
    for b in range(B):
        for t in range(T):
            p = players[t, b]
            for u in range(t, T):
                if u > t and players[u, b] == p:
                    nxt[t, b] = u
                    break
                if dones[u, b]:
                    terminal[t, b] = True
                    break
            else:
                cutoff[t, b] = last_player[b] == p
    return nxt, terminal, cutoff


def _reward_until(rewards, t, end, b, p):
    """Player p's rewards from step t to step end (inclusive)."""
    return float(rewards[t : end + 1, b, p].sum())


def reference_gae(values, rewards, dones, players, last_value, last_player, gamma, lam):
    """Brute force per-player GAE, in float64, following each player's own
    decisions (see per_player_gae)."""
    T, B = players.shape
    nxt, terminal, cutoff = _next_decisions(dones, players, last_player)
    adv = np.zeros((T, B))
    valid = np.zeros((T, B), bool)
    for b in range(B):
        for t in reversed(range(T)):
            p = players[t, b]
            if terminal[t, b]:
                end = t + int(np.argmax(dones[t:, b]))
                adv[t, b] = _reward_until(rewards, t, end, b, p) - values[t, b]
            elif nxt[t, b] >= 0:
                u = nxt[t, b]
                delta = (
                    _reward_until(rewards, t, u - 1, b, p)
                    + gamma * values[u, b]
                    - values[t, b]
                )
                adv[t, b] = delta + gamma * lam * (adv[u, b] if valid[u, b] else 0.0)
            elif cutoff[t, b]:
                adv[t, b] = (
                    _reward_until(rewards, t, T - 1, b, p)
                    + gamma * last_value[b]
                    - values[t, b]
                )
            else:
                continue
            valid[t, b] = True
    return adv, adv + values, valid


def reference_q_lambda(
    q_max, rewards, dones, players, traces, last_q, last_player, gamma
):
    """Brute force per-player Q(lambda) targets (see per_player_q_lambda_targets)."""
    T, B = players.shape
    nxt, terminal, cutoff = _next_decisions(dones, players, last_player)
    ret = np.zeros((T, B))
    valid = np.zeros((T, B), bool)
    for b in range(B):
        for t in reversed(range(T)):
            p = players[t, b]
            if terminal[t, b]:
                end = t + int(np.argmax(dones[t:, b]))
                ret[t, b] = _reward_until(rewards, t, end, b, p)
            elif nxt[t, b] >= 0:
                u = nxt[t, b]
                c = traces[u, b] if valid[u, b] else 0.0
                boot = (1 - c) * q_max[u, b] + c * ret[u, b]
                ret[t, b] = _reward_until(rewards, t, u - 1, b, p) + gamma * boot
            elif cutoff[t, b]:
                ret[t, b] = _reward_until(rewards, t, T - 1, b, p) + gamma * last_q[b]
            else:
                continue
            valid[t, b] = True
    return np.where(valid, ret, 0.0), valid


@functools.lru_cache(maxsize=None)
def werewolf_rollout(T=96, B=48, seed=0):
    """Random play with auto-reset: (rewards, dones, players, last_player)."""
    env = _env()
    state, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(s, key):
        k_act, k_step = jax.random.split(key)
        avail = jax.vmap(env.get_avail_actions)(s)
        a = jax.random.categorical(k_act, jnp.where(avail, 0.0, -jnp.inf), axis=-1)
        ns, _, r, _, d, _ = jax.vmap(env.step)(jax.random.split(k_step, B), s, a)
        return ns, (r, d, s.current_player_idx)

    last, (r, d, p) = jax.lax.scan(
        one, state, jax.random.split(jax.random.PRNGKey(seed + 1), T)
    )
    return (
        np.asarray(r),
        np.asarray(d),
        np.asarray(p),
        np.asarray(last.current_player_idx),
    )


def _crafted():
    """Two envs, three players: same-team and dead-player gaps, rewards paid
    to players who aren't acting, a game ending mid-rollout, a cut-off."""
    players = np.array([[0, 1], [1, 1], [2, 0], [0, 2], [2, 2], [1, 0]])
    dones = np.zeros((6, 2), bool)
    dones[3, 0] = True  # env 0: a game ends at step 3 (on player 0's move)
    rewards = np.zeros((6, 2, 3))
    rewards[3, 0] = [10, -10, 10]
    rewards[1, 1] = [0, 1, 2]  # non-terminal rewards, also to non-actors
    last_player = np.array([0, 1])
    return rewards, dones, players, last_player


@pytest.mark.parametrize("case", ["crafted", "rollout"])
def test_per_player_gae_matches_brute_force(case):
    sc = _selfplay_common()
    rewards, dones, players, last_player = (
        _crafted() if case == "crafted" else werewolf_rollout()
    )
    rng = np.random.default_rng(0)
    T, B = players.shape
    values = rng.integers(-5, 6, (T, B)).astype(np.float32)
    last_value = rng.integers(-5, 6, B).astype(np.float32)
    for gamma, lam in [(1.0, 1.0), (1.0, 0.0), (0.99, 0.95)]:
        adv, targets, valid = sc.per_player_gae(
            jnp.asarray(values),
            jnp.asarray(rewards, jnp.float32),
            jnp.asarray(dones),
            jnp.zeros(rewards.shape, bool),  # no game reaches the horizon
            jnp.asarray(players),
            jnp.asarray(last_value),
            jnp.asarray(last_player),
            gamma,
            lam,
        )
        ref_adv, ref_targets, ref_valid = reference_gae(
            values, rewards, dones, players, last_value, last_player, gamma, lam
        )
        np.testing.assert_array_equal(valid, ref_valid)
        tol = 0 if gamma == 1.0 else 1e-4
        np.testing.assert_allclose(
            np.where(ref_valid, adv, 0), ref_adv, rtol=0, atol=tol
        )
        np.testing.assert_allclose(
            np.where(ref_valid, targets, 0),
            np.where(ref_valid, ref_targets, 0),
            rtol=0,
            atol=tol,
        )
    if case == "crafted":
        # env 0: the game ends on player 0's move at t=3, which pays players
        # 1 and 2 (t=1, 2) too; t=4, 5 are the next game, unfinished at the
        # cut-off where player 0 is to act.
        np.testing.assert_array_equal(ref_valid[:, 0], [1, 1, 1, 1, 0, 0])
        np.testing.assert_array_equal(ref_targets[1:4, 0], [-10, 10, 10])
        # env 1: player 1 acts twice in a row and is to act at the cut-off;
        # the trailing decisions of players 2 and 0 have no outcome yet.
        np.testing.assert_array_equal(ref_valid[:, 1], [1, 1, 1, 1, 0, 0])


@pytest.mark.parametrize("case", ["crafted", "rollout"])
def test_per_player_q_lambda_matches_brute_force(case):
    sc = _selfplay_common()
    rewards, dones, players, last_player = (
        _crafted() if case == "crafted" else werewolf_rollout()
    )
    rng = np.random.default_rng(1)
    T, B = players.shape
    q_max = rng.integers(-5, 6, (T, B)).astype(np.float32)
    last_q = rng.integers(-5, 6, B).astype(np.float32)
    is_br = rng.random((T, B)) < 0.5
    for gamma, lam in [(1.0, 1.0), (1.0, 0.0), (1.0, 0.5), (0.99, 0.9)]:
        traces = (lam * is_br).astype(np.float32)
        targets, valid = sc.per_player_q_lambda_targets(
            jnp.asarray(q_max),
            jnp.asarray(rewards, jnp.float32),
            jnp.asarray(dones),
            jnp.zeros(rewards.shape, bool),  # no game reaches the horizon
            jnp.asarray(players),
            jnp.asarray(traces),
            jnp.asarray(last_q),
            jnp.asarray(last_player),
            gamma,
        )
        ref, ref_valid = reference_q_lambda(
            q_max, rewards, dones, players, traces, last_q, last_player, gamma
        )
        np.testing.assert_array_equal(valid, ref_valid)
        tol = 0 if gamma == 1.0 and lam in (0.0, 1.0, 0.5) else 1e-4
        np.testing.assert_allclose(targets, ref, rtol=0, atol=tol)


@pytest.mark.parametrize("config", [(6, 1, False), (8, 2, True)], ids=str)
def test_team_evaluation_matches_random_play(config):
    """A uniformly random learner controlling one team against random
    opponents, the werewolves and the humans alternating over the games, wins
    as often as random play does, as the werewolves and as the humans; every
    game has a winner within the horizon, so there are no draws and the return
    is 10 per win and -10 per loss."""
    sc = _selfplay_common()
    n, werewolves, visible = config
    roles, total = random_outcomes(config, num_games=20000, seed=11)
    ww = roles == WEREWOLF
    p_ww = (total > 0)[ww].mean()
    p_human = (total > 0)[~ww].mean()
    game = sc.werewolf_game(
        {
            "env_kwargs": {
                "num_agents": n,
                "num_werewolves": werewolves,
                "visible_votes": visible,
            }
        }
    )

    num_games = 6000
    res = _np(
        jax.jit(lambda key: game.vs_random(sc._act_random, None, num_games, key))(
            jax.random.PRNGKey(20)
        )
    )
    frac = res["learner_werewolf_frac_vs_random"]
    assert frac == 0.5, frac  # an even number of games
    for key, p, games in [
        ("werewolf_win_rate_vs_random", p_ww, frac * num_games),
        ("human_win_rate_vs_random", p_human, (1 - frac) * num_games),
    ]:
        assert abs(res[key] - p) < 5 * np.sqrt(p * (1 - p) / games), (key, res[key], p)
    np.testing.assert_allclose(
        res["win_rate_vs_random"],
        frac * res["werewolf_win_rate_vs_random"]
        + (1 - frac) * res["human_win_rate_vs_random"],
        rtol=1e-5,
    )
    assert res["draw_rate_vs_random"] == 0.0
    np.testing.assert_allclose(
        res["win_rate_vs_random"] + res["loss_rate_vs_random"], 1.0, rtol=1e-6
    )
    np.testing.assert_allclose(
        res["win_rate_decided_vs_random"], res["win_rate_vs_random"], rtol=1e-6
    )
    np.testing.assert_allclose(
        res["avg_return_vs_random"], 20 * res["win_rate_vs_random"] - 10, rtol=1e-5, atol=1e-5
    )  # the mean return is near 0 now that each team is played half the time
    assert 0 < res["avg_episode_length_vs_random"] <= game.env.horizon
