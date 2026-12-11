"""Tests of the Werewolf environment and of the Werewolf NFSP training targets.

Most checks run on random legal play: every reachable state of a few hundred
games is checked against the rules (and the observation against a numpy
reference), so they cover all roles at all indices. Crafted states check each
phase's masks and effects by hand, and a search over every possible course of
a game checks that no game can reach the horizon without a winner.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import (
    CLAIM_DOCTOR,
    CLAIM_NONE,
    CLAIM_SEER_HUMAN,
    CLAIM_SEER_WEREWOLF,
    DOCTOR,
    NUM_PHASES,
    PHASE_ACCUSE_1,
    PHASE_ACCUSE_2,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    SEER,
    VILLAGER,
    WEREWOLF,
    max_game_length,
)

VALID = [(n, k) for n in range(3, 10) for k in range(1, 5) if 2 * k < n]
NUM_GAMES = 400
DAY_PHASES = (PHASE_CLAIM, PHASE_ACCUSE_1, PHASE_ACCUSE_2, PHASE_VOTE)


def _env(n=8, k=2):
    return make("werewolf", num_agents=n, num_werewolves=k)


def _np(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


@functools.lru_cache(maxsize=None)
def random_games(n, k, num_games=NUM_GAMES, seed=0):
    """Random legal play of num_games games with step_env (frozen once over),
    for env.horizon steps.

    Returns numpy records (T, B, ...): the state before each step, its legal
    actions, the action, rewards, done, info, the state after the step, its
    observation, and whether the step belongs to the game (live).
    """
    env = _env(n, k)
    B = num_games
    state, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(carry, key):
        s, over = carry
        avail = jax.vmap(env.get_avail_actions)(s)
        k_act, k_step = jax.random.split(key)
        logits = jnp.where(avail, 0.0, -jnp.inf)
        action = jax.random.categorical(k_act, logits, axis=-1)
        ns, obs, reward, _, done, info = jax.vmap(env.step_env)(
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


def _select(tree, mask):
    return jax.tree_util.tree_map(lambda x: x[mask], tree)


def _at(tree, t, b):
    return jax.tree_util.tree_map(lambda x: x[t, b], tree)


def _winner(alive, roles):
    num_ww = (alive & (roles == WEREWOLF)).sum(-1)
    num_humans = (alive & (roles != WEREWOLF)).sum(-1)
    return np.where(num_ww == 0, 0, np.where(num_ww >= num_humans, 1, -1))


def _absolute(avail_rel, cp):
    """Relative player mask (B, n) -> absolute player mask."""
    n = avail_rel.shape[-1]
    abs_idx = (cp[:, None] + np.arange(n)[None, :]) % n
    out = np.zeros_like(avail_rel)
    np.put_along_axis(out, abs_idx, avail_rel, axis=-1)
    return out


def crafted(env, roles, alive=None, phase=PHASE_NIGHT, **fields):
    """A state with the given roles (night order: doctor, seer, werewolves by
    index) and fields."""
    state, _ = env.reset(jax.random.PRNGKey(0))
    roles = np.asarray(roles)
    night_order = [
        int(np.flatnonzero(roles == DOCTOR)[0]),
        int(np.flatnonzero(roles == SEER)[0]),
        *np.flatnonzero(roles == WEREWOLF).tolist(),
    ]
    alive = np.ones(len(roles), bool) if alive is None else np.asarray(alive, bool)
    state = state.replace(
        roles=jnp.asarray(roles, jnp.int32),
        alive=jnp.asarray(alive),
        night_order=jnp.asarray(night_order, jnp.int32),
        phase=jnp.int32(phase),
    )
    return state.replace(
        **{k: jnp.asarray(v, getattr(state, k).dtype) for k, v in fields.items()}
    )


# roles of the crafted 6-player states: [V, WW, D, V, S, WW]
ROLES6 = [VILLAGER, WEREWOLF, DOCTOR, VILLAGER, SEER, WEREWOLF]


def reference_obs(s, n):
    """The observation of the player to act in state s (numpy, one game),
    from rules.md."""
    cp = int(s.current_player_idx)
    rel = lambda p: (p - cp) % n
    seat = lambda j: (cp + j) % n
    role = int(s.roles[cp])
    out = [np.eye(4)[role], np.eye(NUM_PHASES)[int(s.phase)]]
    out.append([s.alive[seat(j)] for j in range(n)])
    out.append(
        [role == WEREWOLF and j > 0 and s.roles[seat(j)] == WEREWOLF for j in range(n)]
    )
    seer = np.zeros((n, 3))
    if role == SEER:
        for j in range(n):
            seer[j, int(s.seer_results[seat(j)]) + 1] = 1
    out.append(seer.reshape(-1))
    claims = np.zeros((n, 2 * n + 1))
    for p in range(n):
        kind, t = int(s.claim_kind[p]), int(s.claim_target[p])
        if kind == CLAIM_DOCTOR:
            claims[rel(p), 0] = 1
        elif kind == CLAIM_SEER_WEREWOLF:
            claims[rel(p), 1 + rel(t)] = 1
        elif kind == CLAIM_SEER_HUMAN:
            claims[rel(p), 1 + n + rel(t)] = 1
    out.append(claims.reshape(-1))
    acc = np.zeros((2, n, n))
    for r in range(2):
        for p in range(n):
            if s.accusations[r, p] >= 0:
                acc[r, rel(p), rel(int(s.accusations[r, p]))] = 1
    out.append(acc.reshape(-1))
    votes = np.zeros((n, n))
    for p in range(n):
        if s.last_votes[p] >= 0:
            votes[rel(p), rel(int(s.last_votes[p]))] = 1
    out.append(votes.reshape(-1))
    return np.concatenate([np.asarray(x, np.float32).reshape(-1) for x in out])


# ---------------------------------------------------------------- night


@pytest.mark.parametrize("n,k", [(8, 2), (7, 3), (5, 1)])
def test_night_targets_every_role_and_index(n, k):
    """Night masks name the intended players for every role at every index,
    and the chosen target is the player the action names."""
    rec = random_games(n, k)
    m = rec["live"] & (rec["state"].phase == PHASE_NIGHT)
    s, nxt = _select(rec["state"], m), _select(rec["next"], m)
    avail, action = rec["avail"][m], rec["action"][m]
    rows = np.arange(len(action))
    cp, slot = s.current_player_idx, s.night_subphase
    assert (s.night_order[rows, np.minimum(slot, k + 1)] == cp).all()
    assert s.alive[rows, cp].all()

    role = s.roles[rows, cp]
    idx = np.arange(n)[None, :]
    expected = np.where(
        (slot == 0)[:, None],
        s.alive,  # doctor: any living player, itself included
        np.where(
            (slot == 1)[:, None],
            s.alive & (idx != cp[:, None]),  # seer: any other living player
            s.alive & (s.roles != WEREWOLF),  # werewolf: any living human
        ),
    )
    assert (
        role == np.where(slot == 0, DOCTOR, np.where(slot == 1, SEER, WEREWOLF))
    ).all()
    np.testing.assert_array_equal(_absolute(avail[:, :n], cp), expected)
    assert not avail[:, n:].any(), "a claim or the no-op offered at night"

    # Every role acts at every index.
    for r in (DOCTOR, SEER, WEREWOLF):
        assert (np.bincount(cp[role == r], minlength=n) > 0).all()

    # The action names the player it targets.
    target = (cp + action) % n
    assert (action < n).all()
    np.testing.assert_array_equal(nxt.doctor_target[slot == 0], target[slot == 0])
    sm = slot == 1
    np.testing.assert_array_equal(nxt.seer_target[sm], target[sm])
    seen = nxt.seer_results[rows[sm], target[sm]]
    is_ww = s.roles[rows[sm], target[sm]] == WEREWOLF
    np.testing.assert_array_equal(seen, np.where(is_ww, 1.0, -1.0))
    wm = slot >= 2
    np.testing.assert_array_equal(
        nxt.werewolf_targets[rows[wm], slot[wm] - 2], target[wm]
    )


@pytest.mark.parametrize("n,k", [(8, 2), (7, 3)])
def test_night_victim(n, k):
    """The victim is a most-picked target of the living werewolves, a human,
    and survives exactly when the doctor protected it."""
    rec = random_games(n, k)
    s, nxt = rec["state"], rec["next"]
    resolved = (
        rec["live"]
        & (s.phase == PHASE_NIGHT)
        & ((nxt.phase != PHASE_NIGHT) | rec["done"])
    )
    s, nxt = _select(s, resolved), _select(nxt, resolved)
    died = s.alive & ~nxt.alive
    assert (died.sum(-1) <= 1).all()
    ww = s.night_order[:, 2:]
    picks = np.where(np.take_along_axis(s.alive, ww, -1), nxt.werewolf_targets, -1)
    counts = (picks[:, :, None] == np.arange(n)[None, None, :]).sum(1)
    most = counts == counts.max(-1, keepdims=True)
    victim = died.argmax(-1)
    rows = np.arange(len(victim))
    has_victim = died.any(-1)
    assert most[rows, victim][has_victim].all()
    assert (s.roles[rows, victim][has_victim] != WEREWOLF).all()
    assert (victim[has_victim] != nxt.doctor_target[has_victim]).all()
    # Nobody died: the doctor protected a most-picked target.
    saved = ~has_victim
    assert saved.any() and has_victim.any()
    assert (nxt.doctor_target[saved] >= 0).all()
    assert most[rows[saved], nxt.doctor_target[saved]].all()


@pytest.mark.parametrize(
    "dead, actor, slot, legal",
    [
        # roles [V, WW, D, V, S, WW], night order [D=2, S=4, WW=1, WW=5]
        ([], 1, 2, [0, 2, 3, 4]),
        ([], 5, 3, [0, 2, 3, 4]),
        ([], 4, 1, [0, 1, 2, 3, 5]),
        ([], 2, 0, [0, 1, 2, 3, 4, 5]),
        ([3], 1, 2, [0, 2, 4]),
        ([3], 4, 1, [0, 1, 2, 5]),
        ([3], 2, 0, [0, 1, 2, 4, 5]),
    ],
)
def test_crafted_night_masks(dead, actor, slot, legal):
    """A werewolf can't target itself or its partner, the seer can't check
    itself, the doctor can protect itself; dead players are never targets."""
    env = _env(6, 2)
    alive = np.ones(6, bool)
    alive[dead] = False
    state = crafted(
        env, ROLES6, alive, night_subphase=slot, current_player_idx=actor
    )
    avail = np.asarray(env.get_avail_actions(state))
    targets = sorted((actor + np.flatnonzero(avail[:6])) % 6)
    assert targets == legal
    assert not avail[6:].any()


# ---------------------------------------------------------------- day masks


@pytest.mark.parametrize("n,k", VALID)
def test_day_masks(n, k):
    """Claim: a seer claim (either report) about any other living player, the
    doctor claim or no claim. Accuse: another living player or pass. Vote:
    another living player. Every living player always has a legal action."""
    rec = random_games(n, k)
    live, s, avail = rec["live"], rec["state"], rec["avail"]
    cp = s.current_player_idx
    others = s.alive & (np.arange(n) != cp[..., None])
    rel_others = np.take_along_axis(
        others, (cp[..., None] + np.arange(n)) % n, axis=-1
    )
    phase = s.phase
    claim = phase == PHASE_CLAIM
    accuse = (phase == PHASE_ACCUSE_1) | (phase == PHASE_ACCUSE_2)
    vote = phase == PHASE_VOTE
    day = claim | accuse | vote
    m = live & day
    expected = np.concatenate(
        [
            rel_others & (accuse | vote)[..., None],
            rel_others & claim[..., None],
            rel_others & claim[..., None],
            claim[..., None],
            (claim | accuse)[..., None],
        ],
        axis=-1,
    )
    np.testing.assert_array_equal(avail[m], expected[m])
    assert avail[live].any(-1).all()
    for p in DAY_PHASES:
        assert (live & (phase == p)).any()


def test_crafted_day_masks():
    """6 players, 3 (a villager) dead, player 4 (the seer) to act."""
    env = _env(6, 2)
    n = 6
    alive = [1, 1, 1, 0, 1, 1]
    # relative to player 4: 0 = 4 itself, 1 = 5, 2 = 0, 3 = 1, 4 = 2, 5 = 3 (dead)
    others = [0, 1, 1, 1, 1, 0]
    for phase, targets, claims, noop in [
        (PHASE_CLAIM, [0] * 6, others, True),
        (PHASE_ACCUSE_1, others, [0] * 6, True),
        (PHASE_ACCUSE_2, others, [0] * 6, True),
        (PHASE_VOTE, others, [0] * 6, False),
    ]:
        state = crafted(env, ROLES6, alive, phase=phase, current_player_idx=4)
        avail = np.asarray(env.get_avail_actions(state))
        assert avail.shape == (3 * n + 2,)
        np.testing.assert_array_equal(avail[:n], targets)
        np.testing.assert_array_equal(avail[n : 2 * n], claims)
        np.testing.assert_array_equal(avail[2 * n : 3 * n], claims)
        assert avail[3 * n] == (phase == PHASE_CLAIM)
        assert avail[3 * n + 1] == noop


# ---------------------------------------------------------------- claims, accusations, votes


def _act(env, state, actor, action, key=0):
    assert int(state.current_player_idx) == actor
    assert bool(env.get_avail_actions(state)[action]), (actor, action)
    return env.step_env(jax.random.PRNGKey(key), state, jnp.int32(action))


def test_crafted_day():
    """A full day of 6 players from first speaker 2 (3 is dead): claims of
    every kind (true and false), a claim kept by no claim, both accusation
    rounds and the vote, and what player 0 and player 5 observe of them."""
    env = _env(6, 2)
    n = 6
    wolf, human, doctor, noop = n, 2 * n, 3 * n, 3 * n + 1
    alive = [1, 1, 1, 0, 1, 1]
    state = crafted(
        env,
        ROLES6,
        alive,
        phase=PHASE_CLAIM,
        current_player_idx=2,
        start_player_idx=2,
        # earlier claims: 0 said it is the doctor, dead 3 cleared 4
        claim_kind=[CLAIM_DOCTOR, 0, 0, CLAIM_SEER_HUMAN, 0, 0],
        claim_target=[-1, -1, -1, 4, -1, -1],
        last_votes=[1, 3, 3, 1, 3, 3],  # the day before, when 3 was eliminated
    )
    # Claims, in seat order from 2: the doctor tells the truth, the seer
    # reports werewolf 5 (rel. 1), werewolf 5 claims seer and accuses the
    # seer (rel. 5), 0 makes no claim (keeps its doctor claim), werewolf 1
    # says 2 (rel. 1) is not a werewolf.
    for actor, action in [
        (2, doctor), (4, wolf + 1), (5, wolf + 5), (0, noop), (1, human + 1)
    ]:
        state, *_ = _act(env, state, actor, action)
    assert int(state.phase) == PHASE_ACCUSE_1 and int(state.current_player_idx) == 2
    np.testing.assert_array_equal(
        state.claim_kind,
        [CLAIM_DOCTOR, CLAIM_SEER_HUMAN, CLAIM_DOCTOR, CLAIM_SEER_HUMAN,
         CLAIM_SEER_WEREWOLF, CLAIM_SEER_WEREWOLF],
    )
    np.testing.assert_array_equal(state.claim_target, [-1, 2, -1, 4, 5, 4])
    # Accusations: round 1, then round 2
    acc1 = {2: 5, 4: 5, 5: 4, 0: None, 1: 4}
    acc2 = {2: None, 4: 5, 5: 2, 0: 5, 1: 2}
    for rnd, acc in ((PHASE_ACCUSE_1, acc1), (PHASE_ACCUSE_2, acc2)):
        assert int(state.phase) == rnd
        for actor in (2, 4, 5, 0, 1):
            t = acc[actor]
            state, *_ = _act(env, state, actor, noop if t is None else (t - actor) % n)
    np.testing.assert_array_equal(state.accusations, [[-1, 4, 5, -1, 5, 4], [5, 2, -1, -1, 5, 2]])
    assert int(state.phase) == PHASE_VOTE

    # Werewolf 5 observes the day during the vote: yesterday's votes are
    # still shown after two of today's votes
    for actor, t in [(2, 5), (4, 5)]:
        state, *_ = _act(env, state, actor, (t - actor) % n)
    obs = np.asarray(env.obs_from_state(state))
    assert int(state.current_player_idx) == 5
    np.testing.assert_array_equal(obs, reference_obs(_np(state), n))
    o = 4 + NUM_PHASES + 5 * n
    claims = obs[o : o + n * (2 * n + 1)].reshape(n, 2 * n + 1)
    o += n * (2 * n + 1)
    acc = obs[o : o + 2 * n * n].reshape(2, n, n)
    votes = obs[o + 2 * n * n :].reshape(n, n)
    # observer 5: relative j is player (5 + j) % 6
    np.testing.assert_array_equal(claims[1], np.eye(2 * n + 1)[0])  # 0: doctor
    np.testing.assert_array_equal(claims[2], np.eye(2 * n + 1)[1 + n + 3])  # 1: "2 is not"
    np.testing.assert_array_equal(claims[5], np.eye(2 * n + 1)[1 + 0])  # 4: "5 is a werewolf"
    np.testing.assert_array_equal(claims[0], np.eye(2 * n + 1)[1 + 5])  # 5 itself: "4 is"
    np.testing.assert_array_equal(claims[4], np.eye(2 * n + 1)[1 + n + 5])  # dead 3: "4 is not"
    assert acc[0, 0, 5] == 1 and acc[1, 0, 3] == 1  # 5 accused 4, then 2
    assert acc[0].sum() == 4 and acc[1].sum() == 4
    np.testing.assert_array_equal(np.flatnonzero(votes.sum(1)), [0, 1, 2, 3, 4, 5])
    assert votes[4, 2] == 1  # dead 3 voted for 1 yesterday
    # finish the vote: 5 has 3 votes (2, 4, 0), 4 has 2 (5, 1)
    for actor, t in [(5, 4), (0, 5), (1, 4)]:
        state, _, reward, _, done, _ = _act(env, state, actor, (t - actor) % n)
    assert not bool(state.alive[5]) and not bool(done)
    np.testing.assert_array_equal(state.last_votes, [5, 4, 5, -1, 5, 4])
    assert int(state.phase) == PHASE_NIGHT
    np.testing.assert_array_equal(reward, np.zeros(n))
    # the accusations and claims stay visible at night
    np.testing.assert_array_equal(state.accusations[0], [-1, 4, 5, -1, 5, 4])
    np.testing.assert_array_equal(state.claim_target, [-1, 2, -1, 4, 5, 4])


@pytest.mark.parametrize("n,k", [(8, 2), (6, 1), (9, 4)])
def test_public_channels_follow_the_actions(n, k):
    """Replaying the actions of random games: every claim replaces the
    claimer's latest claim (no claim keeps it), accusations are those of the
    current day's rounds (cleared at the start of each day), the votes are
    published when the vote is over (and only then); the observation of every
    state equals the numpy reference."""
    rec = random_games(n, k)
    s, nxt = rec["state"], rec["next"]
    T, B = rec["live"].shape
    num_claims = {kind: 0 for kind in range(4)}
    for b in range(B):
        kind = np.zeros(n, int)
        target = np.full(n, -1)
        acc = np.full((2, n), -1)
        last_votes = np.full(n, -1)
        votes = np.full(n, -1)
        for t in np.flatnonzero(rec["live"][:, b]):
            st = _at(s, t, b)
            phase, cp, a = int(st.phase), int(st.current_player_idx), int(rec["action"][t, b])
            if phase == PHASE_CLAIM and st.phase_progress == 0:
                acc[:] = -1  # a new day
            if phase == PHASE_VOTE and st.phase_progress == 0:
                votes[:] = -1
            np.testing.assert_array_equal(st.claim_kind, kind)
            np.testing.assert_array_equal(st.claim_target, target)
            np.testing.assert_array_equal(st.accusations, acc)
            np.testing.assert_array_equal(st.last_votes, last_votes)
            if phase == PHASE_VOTE:
                np.testing.assert_array_equal(st.votes, votes)
            named = (cp + a % n) % n
            if phase == PHASE_CLAIM:
                if a < 3 * n:
                    kind[cp] = CLAIM_SEER_WEREWOLF if a < 2 * n else CLAIM_SEER_HUMAN
                    target[cp] = named
                elif a == 3 * n:
                    kind[cp], target[cp] = CLAIM_DOCTOR, -1
                num_claims[CLAIM_NONE if a == 3 * n + 1 else kind[cp]] += 1
            elif phase in (PHASE_ACCUSE_1, PHASE_ACCUSE_2):
                acc[phase - PHASE_ACCUSE_1, cp] = named if a < n else -1
            elif phase == PHASE_VOTE:
                votes[cp] = named
                if st.phase_progress + 1 == st.alive.sum():
                    last_votes = votes.copy()
            obs_ref = reference_obs(_at(nxt, t, b), n)
            np.testing.assert_array_equal(rec["obs"][t, b], obs_ref)
    assert min(num_claims.values()) > 20, num_claims


# ---------------------------------------------------------------- turns


def _segments(rec, b):
    """Phases of game b in order: (phase, actors, alive at the start, state)."""
    s = rec["state"]
    out = []
    for t in np.flatnonzero(rec["live"][:, b]):
        phase = s.phase[t, b]
        if not out or out[-1][0] != phase:
            out.append((phase, [], s.alive[t, b].copy(), _at(s, t, b)))
        out[-1][1].append(int(s.current_player_idx[t, b]))
    return out


def _seat_order(first, alive):
    n = len(alive)
    return [(first + i) % n for i in range(n) if alive[(first + i) % n]]


@pytest.mark.parametrize("n,k", [(8, 2), (9, 1)])
def test_dead_players_never_act(n, k):
    rec = random_games(n, k)
    live = rec["live"]
    s = rec["state"]
    cp = s.current_player_idx
    actor_alive = np.take_along_axis(s.alive, cp[..., None], -1)[..., 0]
    assert actor_alive[live].all()


@pytest.mark.parametrize("n,k", VALID)
def test_no_op_only_when_claiming_or_accusing(n, k):
    """The no-op (no claim, pass) is legal only in the claim and accuse
    phases; at night and in the vote every player who acts picks a target."""
    rec = random_games(n, k)
    live, phase, avail = rec["live"], rec["state"].phase, rec["avail"]
    allowed = (phase == PHASE_CLAIM) | (phase == PHASE_ACCUSE_1) | (phase == PHASE_ACCUSE_2)
    np.testing.assert_array_equal(avail[..., 3 * n + 1][live], allowed[live])


@pytest.mark.parametrize("n,k", [(8, 2), (9, 1)])
def test_turn_order(n, k):
    """Each night, the living night actors act once in night order. Each day
    is a claim round, two accusation rounds and a vote, in which every living
    player acts once, in seat order from the day's first speaker, who is the
    next living player after the previous day's first speaker. The first day
    starts at a uniformly random index."""
    rec = random_games(n, k)
    first_day_speaker = []
    num_rotations = 0
    for b in range(NUM_GAMES):
        prev_first = None
        segs = _segments(rec, b)
        for i, (phase, actors, alive, st) in enumerate(segs):
            # A game only ends on the last action of a night or a vote.
            assert phase == (segs[i - 1][0] + 1) % NUM_PHASES if i else phase == PHASE_NIGHT
            if phase == PHASE_NIGHT:
                assert actors == [int(p) for p in st.night_order if alive[p]]
                continue
            first = actors[0]
            assert actors == _seat_order(first, alive)
            if phase == PHASE_CLAIM:
                if prev_first is None:
                    first_day_speaker.append(first)
                else:
                    assert first == _seat_order(prev_first + 1, alive)[0]
                    num_rotations += 1
                prev_first = first
            else:
                assert first == segs[i - 1][1][0]
                np.testing.assert_array_equal(alive, segs[i - 1][2])
    assert len(first_day_speaker) > NUM_GAMES // 2 and num_rotations > 200
    counts = np.bincount(first_day_speaker, minlength=n)
    p = 1.0 / n
    sigma = np.sqrt(p * (1 - p) / len(first_day_speaker))
    assert np.abs(counts / len(first_day_speaker) - p).max() < 5 * sigma, counts


# ---------------------------------------------------------------- endings


@pytest.mark.parametrize("n,k", VALID)
def test_games_end_as_soon_as_a_team_has_won(n, k):
    """Every step: the game is over exactly when a team has won, winners get
    +10 and losers -10 at that step, and nothing is paid otherwise."""
    rec = random_games(n, k)
    live = rec["live"]
    s, nxt = rec["state"], rec["next"]
    won = _winner(nxt.alive, nxt.roles)
    np.testing.assert_array_equal(rec["done"][live], (won >= 0)[live])
    np.testing.assert_array_equal(nxt.game_winner[live], won[live])
    np.testing.assert_array_equal(nxt.absorbing[live], np.broadcast_to(won[..., None] >= 0, nxt.absorbing.shape)[live])
    team_won = np.where(nxt.roles == WEREWOLF, won[..., None] == 1, won[..., None] == 0)
    expected = np.where((won >= 0)[..., None], np.where(team_won, 10.0, -10.0), 0.0)
    np.testing.assert_array_equal(rec["reward"][live], expected[live])
    np.testing.assert_array_equal(
        rec["info"]["game_winner"][live], (team_won & (won >= 0)[..., None])[live]
    )
    assert (_winner(s.alive, s.roles)[live] < 0).all()
    # A team wins only after a night or a vote; every vote eliminates a player.
    ends = rec["done"] & live
    assert np.isin(s.phase[ends], [PHASE_NIGHT, PHASE_VOTE]).all()
    last_vote = live & (s.phase == PHASE_VOTE) & (nxt.phase != PHASE_VOTE)
    np.testing.assert_array_equal((s.alive & ~nxt.alive).sum(-1)[last_vote], 1)


def test_night_checks_for_a_human_win():
    """If the night removes the last werewolf the humans win at once (only an
    illegal action, the last werewolf attacking itself, gets there)."""
    env = _env(6, 2)
    state = crafted(
        env, ROLES6, [1, 1, 1, 1, 1, 0], night_subphase=2, current_player_idx=1
    )
    ns, _, reward, _, done, _ = env.step_env(jax.random.PRNGKey(1), state, 0)
    assert bool(done) and int(ns.game_winner) == 0
    np.testing.assert_array_equal(reward, [10, -10, 10, 10, 10, -10])


def test_night_kill_to_parity_wins_for_the_werewolves():
    env = _env(6, 2)
    state = crafted(
        env,
        ROLES6,
        [1, 1, 1, 1, 0, 1],
        night_subphase=3,
        current_player_idx=5,
        werewolf_targets=[0, -1],
        doctor_target=3,
    )
    ns, _, reward, _, done, info = env.step_env(jax.random.PRNGKey(1), state, 1)
    assert bool(done) and int(ns.game_winner) == 1
    assert not bool(ns.alive[0])
    np.testing.assert_array_equal(reward, [-10, 10, -10, -10, -10, 10])
    np.testing.assert_array_equal(info["game_winner"], [0, 1, 0, 0, 0, 1])


@functools.lru_cache(maxsize=None)
def longest_game(n, k):
    """The most steps any game can take, over every course of play: a search
    over (living werewolves, doctor alive, seer alive, living villagers), each
    night killing any living human or (with a living doctor) nobody, each vote
    eliminating any living player."""

    def won(w, d, s, v):
        return w == 0 or w >= d + s + v

    @functools.lru_cache(maxsize=None)
    def night(w, d, s, v):
        steps = d + s + w
        outcomes = [(w, 0, s, v)] if d else []
        outcomes += [(w, d, 0, v)] if s else []
        outcomes += [(w, d, s, v - 1)] if v else []
        if d:
            outcomes.append((w, d, s, v))  # saved
        return steps + max(0 if won(*o) else day(*o) for o in outcomes)

    @functools.lru_cache(maxsize=None)
    def day(w, d, s, v):
        steps = 4 * (w + d + s + v)
        outcomes = [(w - 1, d, s, v)]
        outcomes += [(w, 0, s, v)] if d else []
        outcomes += [(w, d, 0, v)] if s else []
        outcomes += [(w, d, s, v - 1)] if v else []
        return steps + max(0 if won(*o) else night(*o) for o in outcomes)

    return night(k, 1, 1, n - 2 - k)


@pytest.mark.parametrize("n,k", VALID)
def test_no_game_reaches_the_horizon(n, k):
    """No timeout can happen: the horizon is at least the longest possible
    game (exhaustive search), and every random game ends with a winner within
    it."""
    env = _env(n, k)
    assert env.horizon == max_game_length(n, k) == (n - 2) * (2 * n + k + 8)
    assert longest_game(n, k) <= env.horizon
    rec = random_games(n, k)  # asserts every game finishes within the horizon
    length = rec["live"].sum(0)
    assert length.max() <= longest_game(n, k)
    final = rec["next"].game_winner[length - 1, np.arange(NUM_GAMES)]
    assert (final >= 0).all()


def test_long_random_play_has_no_timeout():
    """50k random 8-player games, each played to the end: every one has a
    winner within the horizon."""
    env = _env()
    B = 50_000

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(k_reset, B))

        def one(c, key_t):
            s, length = c
            k_a, k_s = jax.random.split(key_t)
            avail = jax.vmap(env.get_avail_actions)(s)
            a = jax.random.categorical(k_a, jnp.where(avail, 0.0, -jnp.inf), axis=-1)
            ns, _, _, _, done, _ = jax.vmap(env.step_env)(jax.random.split(k_s, B), s, a)
            ns = jax.tree_util.tree_map(
                lambda new, old: jnp.where(s.done.reshape((B,) + (1,) * (new.ndim - 1)), old, new),
                ns, s,
            )
            return (ns, length + ~s.done), None

        (s, length), _ = jax.lax.scan(
            one, (state, jnp.zeros(B, jnp.int32)), jax.random.split(k_play, env.horizon)
        )
        return s.done, s.game_winner, length

    done, winner, length = _np(run(jax.random.PRNGKey(42)))
    assert done.all() and (winner >= 0).all()
    assert length.max() <= longest_game(8, 2) <= env.horizon


# ---------------------------------------------------------------- set-up


@pytest.mark.parametrize("n,k", VALID)
def test_player_and_werewolf_counts(n, k):
    env = _env(n, k)
    dim = 9 + 6 * n + 5 * n * n
    assert env.obs_dim == dim and env.num_actions == 3 * n + 2
    states, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 200))
    states = _np(states)
    assert obs.shape == (200, dim)
    counts = np.stack([(states.roles == r).sum(-1) for r in range(4)], -1)
    np.testing.assert_array_equal(
        counts, np.broadcast_to([n - 2 - k, k, 1, 1], counts.shape)
    )
    order_roles = np.take_along_axis(states.roles, states.night_order, -1)
    np.testing.assert_array_equal(
        order_roles, np.broadcast_to([DOCTOR, SEER] + [WEREWOLF] * k, order_roles.shape)
    )
    assert (
        np.sort(states.night_order, -1)[:, 1:]
        != np.sort(states.night_order, -1)[:, :-1]
    ).all()


def test_default_is_eight_players_two_werewolves():
    env = make("werewolf")
    assert env.num_agents == 8 and env.num_werewolves == 2
    assert env.num_actions == 26 and env.obs_dim == 377 and env.horizon == 156
    roles = np.asarray(env.reset(jax.random.PRNGKey(0))[0].roles)
    assert sorted(roles.tolist()) == [VILLAGER] * 4 + [WEREWOLF] * 2 + [DOCTOR, SEER]


@pytest.mark.parametrize("n,k", [(5, 3), (6, 3), (4, 2), (6, 0)])
def test_invalid_counts_raise(n, k):
    with pytest.raises(ValueError):
        _env(n, k)


@pytest.mark.parametrize("n,k", [(8, 2), (7, 3), (9, 1)])
def test_roles_start_and_night_order_are_uniform(n, k):
    B = 20000
    env = _env(n, k)
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(5), B))
    states = _np(states)
    expected = {VILLAGER: n - 2 - k, WEREWOLF: k, DOCTOR: 1, SEER: 1}
    for role, count in expected.items():
        p = count / n
        freq = (states.roles == role).mean(0)
        assert np.abs(freq - p).max() < 5 * np.sqrt(p * (1 - p) / B), (role, freq)
    if k >= 2:
        # The werewolf with the lower index acts first half of the time.
        lower_first = (states.night_order[:, 2] < states.night_order[:, 3]).mean()
        assert abs(lower_first - 0.5) < 5 * np.sqrt(0.25 / B), lower_first
    p = 1 / n
    freq = np.bincount(states.start_player_idx, minlength=n) / B
    assert np.abs(freq - p).max() < 5 * np.sqrt(p * (1 - p) / B), freq


# ---------------------------------------------------------------- seat symmetry

ROTATED_FIELDS = {
    # per-player arrays (claim targets, accusations and votes also hold
    # player indices)
    "roles",
    "alive",
    "seer_results",
    "absorbing",
    "claim_kind",
    "claim_target",
    "accusations",
    "votes",
    "last_votes",
    # player indices
    "night_order",
    "doctor_target",
    "seer_target",
    "werewolf_targets",
    "current_player_idx",
    "start_player_idx",
}
OTHER_FIELDS = {
    "phase",
    "night_subphase",
    "phase_progress",
    "done",
    "game_winner",
    "timestep",
}


def rotate(s, k, n):
    """Moves every player k seats on: per-player arrays roll by k and player
    indices (>= 0) are shifted by k."""
    roll = lambda x, axis=0: jnp.roll(x, k, axis=axis)
    shift = lambda x: jnp.where(x >= 0, (x + k) % n, x)
    return s.replace(
        roles=roll(s.roles),
        alive=roll(s.alive),
        seer_results=roll(s.seer_results),
        absorbing=roll(s.absorbing),
        claim_kind=roll(s.claim_kind),
        claim_target=shift(roll(s.claim_target)),
        accusations=shift(roll(s.accusations, axis=1)),
        votes=shift(roll(s.votes)),
        last_votes=shift(roll(s.last_votes)),
        night_order=shift(s.night_order),
        doctor_target=shift(s.doctor_target),
        seer_target=shift(s.seer_target),
        werewolf_targets=shift(s.werewolf_targets),
        current_player_idx=shift(s.current_player_idx),
        start_player_idx=shift(s.start_player_idx),
    )


@pytest.mark.parametrize("n,k", [(8, 2), (7, 3)])
def test_seat_rotation_equivariance(n, k):
    """Rotating every per-player field by k seats leaves the observation and
    the legal actions unchanged, and step_env with the same action and key
    gives the rotated next state and rewards."""
    env = _env(n, k)
    state_fields = set(env.reset(jax.random.PRNGKey(0))[0].__dataclass_fields__)
    assert state_fields == ROTATED_FIELDS | OTHER_FIELDS
    rec = random_games(n, k)
    m = rec["live"]
    states = _select(rec["state"], m)
    actions = rec["action"][m]
    num = len(actions)
    shifts = np.arange(num) % (n - 1) + 1
    keys = jax.random.split(jax.random.PRNGKey(7), num)

    def check(s, a, shift, key):
        r = rotate(s, shift, n)
        s1, o1, rew1, _, d1, info1 = env.step_env(key, s, a)
        s2, o2, rew2, _, d2, info2 = env.step_env(key, r, a)
        same_next = jax.tree_util.tree_map(
            lambda x, y: jnp.all(x == y), rotate(s1, shift, n), s2
        )
        return dict(
            obs=jnp.all(env.obs_from_state(s) == env.obs_from_state(r)),
            avail=jnp.all(env.get_avail_actions(s) == env.get_avail_actions(r)),
            next_state=jnp.all(jnp.stack(jax.tree_util.tree_leaves(same_next))),
            next_obs=jnp.all(o1 == o2),
            rewards=jnp.all(jnp.roll(rew1, shift) == rew2),
            winner=jnp.all(
                jnp.roll(info1["game_winner"], shift) == info2["game_winner"]
            ),
            done=d1 == d2,
        )

    ok = _np(jax.jit(jax.vmap(check))(states, actions, jnp.asarray(shifts), keys))
    for name, v in ok.items():
        assert v.all(), f"{name}: {np.mean(~v):.4f} of {num} states differ"
    assert rec["done"][m].sum() > 100  # terminal steps are covered
    for p in range(NUM_PHASES):
        assert (states.phase == p).any()


@functools.lru_cache(maxsize=None)
def random_outcomes(n, k, num_games, seed):
    """Roles and total rewards of num_games random games."""
    env = _env(n, k)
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


def test_win_rates_equal_across_indices():
    """Random play: the win rate of each index, per role, is equal within
    noise (the old night masks made a werewolf at index 0 win 81% vs 61%)."""
    roles, total = random_outcomes(8, 2, num_games=20000, seed=11)
    win = total > 0
    for team in ("werewolf", "human"):
        on_team = (roles == WEREWOLF) if team == "werewolf" else (roles != WEREWOLF)
        games = on_team.sum(0)
        rate = (win & on_team).sum(0) / games
        pooled = (win & on_team).sum() / on_team.sum()
        sigma = np.sqrt(pooled * (1 - pooled) / games)
        assert (np.abs(rate - pooled) < 5 * sigma).all(), (team, rate, pooled)


def uniform_elimination_village_win(n, k):
    """Exact village win probability when every vote eliminates a uniformly
    random living player and each night the werewolves' victim is a uniformly
    random living human, saved with probability 1 / (living players) while the
    doctor lives (it protects a uniformly random living player)."""
    from fractions import Fraction

    @functools.lru_cache(maxsize=None)
    def night(w, h, doc):
        if w == 0:
            return Fraction(1)
        if w >= h:
            return Fraction(0)
        if not doc:
            return day(w, h - 1, False)
        save = Fraction(1, w + h)
        killed = Fraction(1, h) * day(w, h - 1, False) + Fraction(h - 1, h) * day(
            w, h - 1, True
        )
        return save * day(w, h, True) + (1 - save) * killed

    @functools.lru_cache(maxsize=None)
    def day(w, h, doc):
        if w == 0:
            return Fraction(1)
        if w >= h:
            return Fraction(0)
        a = w + h
        p = Fraction(w, a) * night(w - 1, h, doc)
        if doc:
            p += Fraction(1, a) * night(w, h - 1, False)
        return p + Fraction(h - doc, a) * night(w, h - 1, doc)

    return night(k, n - k, True)


@pytest.mark.parametrize("n,k,expected", [(6, 2, 0.1297), (8, 2, 0.2215)])
def test_random_play_village_win_rate(n, k, expected):
    """Random voting eliminates a uniformly random living player (all players
    are alike to random voters), so random play's village win rate is the
    exact value of uniform elimination: 13.0% for 2 werewolves and 4 humans,
    22.1% for 2 werewolves and 6 humans."""
    p = float(uniform_elimination_village_win(n, k))
    assert abs(p - expected) < 1e-4
    roles, total = random_outcomes(n, k, num_games=20000, seed=11)
    village = total[np.arange(len(roles)), np.argmax(roles != WEREWOLF, -1)] > 0
    sigma = np.sqrt(p * (1 - p) / len(village))
    assert abs(village.mean() - p) < 5 * sigma, (village.mean(), p)


# ---------------------------------------------------------------- NFSP targets


def _training_modules():
    for dep in ("distrax", "hydra", "optax", "wandb"):
        pytest.importorskip(dep)
    from bluffjax.examples.werewolf import werewolf_ppo_nfsp as ppo
    from bluffjax.examples.werewolf import werewolf_pqn_nfsp as pqn

    return ppo, pqn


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
    ppo, _ = _training_modules()
    rewards, dones, players, last_player = (
        _crafted() if case == "crafted" else werewolf_rollout()
    )
    rng = np.random.default_rng(0)
    T, B = players.shape
    values = rng.integers(-5, 6, (T, B)).astype(np.float32)
    last_value = rng.integers(-5, 6, B).astype(np.float32)
    for gamma, lam in [(1.0, 1.0), (1.0, 0.0), (0.99, 0.95)]:
        adv, targets, valid = ppo.per_player_gae(
            jnp.asarray(values),
            jnp.asarray(rewards, jnp.float32),
            jnp.asarray(dones),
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
    _, pqn = _training_modules()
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
        targets, valid = pqn.per_player_q_lambda_targets(
            jnp.asarray(q_max),
            jnp.asarray(rewards, jnp.float32),
            jnp.asarray(dones),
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


def test_reservoir_matches_algorithm_r():
    ppo, pqn = _training_modules()
    capacity, batch, obs_dim, actions = 50, 64, 3, 4
    for module in (ppo, pqn):
        buf = module.SLBufferState(
            obs=jnp.zeros((capacity, obs_dim)),
            action_mask=jnp.zeros((capacity, actions), bool),
            action=jnp.full((capacity,), -1, jnp.int32),
            seen=jnp.int32(0),
            size=jnp.int32(0),
        )
        ref_obs = np.zeros((capacity, obs_dim))
        ref_action = np.full(capacity, -1)
        seen = 0
        rng = np.random.default_rng(2)
        for i in range(8):
            obs = rng.normal(size=(batch, obs_dim)).astype(np.float32)
            mask = rng.random((batch, actions)) < 0.5
            action = rng.integers(0, actions, batch).astype(np.int32)
            valid = rng.random(batch) < 0.7
            key = jax.random.PRNGKey(i)
            buf = module.reservoir_append(
                buf,
                jnp.asarray(obs),
                jnp.asarray(mask),
                jnp.asarray(action),
                jnp.asarray(valid),
                key,
            )
            # Algorithm R one item at a time, with the same uniform draws
            valid_i = jnp.asarray(valid, jnp.int32)
            k = jnp.int32(seen) + jnp.cumsum(valid_i) - valid_i
            j = np.asarray(jax.random.randint(key, k.shape, 0, k + 1, dtype=jnp.int32))
            for r in range(batch):
                if not valid[r]:
                    continue
                slot = seen if seen < capacity else j[r]
                if slot < capacity:
                    ref_obs[slot], ref_action[slot] = obs[r], action[r]
                seen += 1
            np.testing.assert_array_equal(
                np.asarray(buf.obs), ref_obs.astype(np.float32)
            )
            np.testing.assert_array_equal(np.asarray(buf.action), ref_action)
            assert int(buf.seen) == seen and int(buf.size) == min(seen, capacity)


def test_team_evaluation_matches_random_play():
    """A uniformly random learner controlling one team against random
    opponents, the werewolves and the humans alternating over the games, wins
    as often as random play does, as the werewolves and as the humans; every
    game has a winner within the horizon, so there are no draws and the return
    is 10 per win and -10 per loss."""
    ppo, pqn = _training_modules()
    roles, total = random_outcomes(8, 2, num_games=20000, seed=11)
    ww = roles == WEREWOLF
    p_ww = (total > 0)[ww].mean()
    p_human = (total > 0)[~ww].mean()
    env = _env()

    def act(params, obs, action_mask, rng):
        return jax.random.categorical(rng, jnp.where(action_mask, 0.0, -jnp.inf))

    num_games = 6000
    for i, module in enumerate((ppo, pqn)):
        result = jax.jit(
            lambda key, m=module: m.play_eval_games(
                env, act, None, act, None, num_games, key
            )
        )(jax.random.PRNGKey(20 + i))
        side = np.asarray(result.werewolf)
        np.testing.assert_array_equal(side, (side[0] + np.arange(num_games)) % 2)
        res = _np(module.eval_metrics("x", result))
        frac = res["learner_werewolf_frac_x"]
        assert frac == 0.5, frac  # an even number of games
        for key, p, games in [
            ("win_rate_as_werewolf_x", p_ww, frac * num_games),
            ("win_rate_as_human_x", p_human, (1 - frac) * num_games),
        ]:
            assert abs(res[key] - p) < 5 * np.sqrt(p * (1 - p) / games), (
                key,
                res[key],
                p,
            )
        np.testing.assert_allclose(
            res["win_rate_x"],
            frac * res["win_rate_as_werewolf_x"]
            + (1 - frac) * res["win_rate_as_human_x"],
            rtol=1e-5,
        )
        assert res["draw_rate_x"] == 0.0
        np.testing.assert_allclose(res["win_rate_x"] + res["loss_rate_x"], 1.0, rtol=1e-6)
        np.testing.assert_allclose(res["win_rate_decided_x"], res["win_rate_x"], rtol=1e-6)
        np.testing.assert_allclose(
            res["avg_return_x"], 20 * res["win_rate_x"] - 10, rtol=1e-5, atol=1e-5
        )  # the mean return is near 0 now that each team is played half the time
        assert 0 < res["avg_episode_length_x"] <= env.horizon
