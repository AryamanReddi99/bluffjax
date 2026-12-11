"""Tests of the scripted Werewolf agents (bluffjax/agents/werewolf_heuristic.py):
the observation view matches the env's state, every agent only plays legal
actions, the informed seer only makes true claims and the rest of the village
none, the counter-claiming werewolves keep one fake seer and vote together,
and the informed village wins most games against random werewolves."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.agents.werewolf_heuristic import (
    make_counter_claiming_werewolves,
    make_informed_village,
    make_team_policy,
    random_policy,
    view,
)
from bluffjax.environments.werewolf.werewolf import (
    CLAIM_NONE,
    CLAIM_SEER_HUMAN,
    CLAIM_SEER_WEREWOLF,
    PHASE_ACCUSE_1,
    PHASE_CLAIM,
    PHASE_VOTE,
    SEER,
    WEREWOLF,
)

TEAMS = {
    "random/random": lambda env: (random_policy, random_policy),
    "informed/random": lambda env: (make_informed_village(env), random_policy),
    "informed/counter": lambda env: (
        make_informed_village(env),
        make_counter_claiming_werewolves(env),
    ),
    "random/counter": lambda env: (random_policy, make_counter_claiming_werewolves(env)),
}


@functools.lru_cache(maxsize=None)
def play(n, k, teams, num_games, seed=0):
    """num_games games of the village and werewolf policies of `teams`,
    each to the end. Returns the env and numpy records (T, B, ...)."""
    env = make("werewolf", num_agents=n, num_werewolves=k)
    policy = make_team_policy(*TEAMS[teams](env))
    B = num_games
    state, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(c, key):
        s, o, over = c
        avail = jax.vmap(env.get_avail_actions)(s)
        k_a, k_s = jax.random.split(key)
        a = jax.vmap(policy)(jax.random.split(k_a, B), o, avail)
        ns, no, _, _, done, _ = jax.vmap(env.step_env)(jax.random.split(k_s, B), s, a)
        keep = lambda new, old: jnp.where(
            over.reshape((B,) + (1,) * (new.ndim - 1)), old, new
        )
        rec = dict(state=s, obs=o, avail=avail, action=a, next=ns, live=~over)
        return (jax.tree_util.tree_map(keep, ns, s), keep(no, o), over | done), rec

    keys = jax.random.split(jax.random.PRNGKey(seed + 1), env.horizon)
    (s, _, over), rec = jax.jit(
        lambda c: jax.lax.scan(one, c, keys)
    )((state, obs, jnp.zeros(B, bool)))
    assert bool(over.all())
    rec["winner"] = s.game_winner
    return env, jax.tree_util.tree_map(np.asarray, rec)


CASES = [(8, 2), (6, 1), (9, 3)]


@pytest.mark.parametrize("n,k", CASES)
def test_view_matches_the_state(n, k):
    env, rec = play(n, k, "random/random", 64)
    m = rec["live"]
    s = jax.tree_util.tree_map(lambda x: x[m], rec["state"])
    v = jax.tree_util.tree_map(np.asarray, jax.vmap(lambda o: view(o, n))(rec["obs"][m]))
    cp = s.current_player_idx
    rows = np.arange(len(cp))
    seats = (cp[:, None] + np.arange(n)) % n  # absolute player of each relative index
    rel = lambda x: np.take_along_axis(x, seats, -1)
    role = s.roles[rows, cp]
    np.testing.assert_array_equal(v.role, role)
    np.testing.assert_array_equal(v.phase, s.phase)
    np.testing.assert_array_equal(v.alive, rel(s.alive))
    is_seer = (role == SEER)[:, None]
    np.testing.assert_array_equal(v.found_werewolf, is_seer & (rel(s.seer_results) == 1))
    np.testing.assert_array_equal(v.found_human, is_seer & (rel(s.seer_results) == -1))
    kind, target = rel(s.claim_kind), rel(s.claim_target)
    rel_target = np.where(target >= 0, (target - cp[:, None]) % n, -1)
    for claim, field in ((CLAIM_SEER_WEREWOLF, v.claim_werewolf), (CLAIM_SEER_HUMAN, v.claim_human)):
        expected = (kind == claim)[..., None] & (rel_target[..., None] == np.arange(n))
        np.testing.assert_array_equal(field, expected)
    received = (s.accusations[..., None] == np.arange(n)).sum((1, 2))
    np.testing.assert_array_equal(v.accused_today, rel(received))


@pytest.mark.parametrize("teams", sorted(TEAMS))
@pytest.mark.parametrize("n,k", CASES)
def test_only_legal_actions(n, k, teams):
    env, rec = play(n, k, teams, 256)
    m = rec["live"]
    legal = np.take_along_axis(rec["avail"], rec["action"][..., None], -1)[..., 0]
    assert legal[m].all()
    phases = rec["state"].phase[m]
    assert set(np.unique(phases)) == set(range(5))


def _claims(env, rec):
    """(state, action, role of the actor) of every claim turn."""
    m = rec["live"] & (rec["state"].phase == PHASE_CLAIM)
    s = jax.tree_util.tree_map(lambda x: x[m], rec["state"])
    cp = s.current_player_idx
    return s, rec["action"][m], s.roles[np.arange(len(cp)), cp]


@pytest.mark.parametrize("n,k", CASES)
def test_informed_village_claims(n, k):
    """The seer claims whenever another living player has been checked, and
    truthfully (about such a player); the doctor and the villagers never
    claim."""
    env, rec = play(n, k, "informed/counter", 256)
    s, action, role = _claims(env, rec)
    seer = role == SEER
    assert (action[(role != SEER) & (role != WEREWOLF)] == env.noop_action).all()
    cp = s.current_player_idx
    others = s.alive & (np.arange(n) != cp[:, None])
    has_report = (others & (s.seer_results != 0)).any(-1)
    np.testing.assert_array_equal(action[seer] != env.noop_action, has_report[seer])
    assert has_report[seer].mean() > 0.8
    seer = seer & has_report
    a = action[seer]
    assert ((a >= n) & (a < 3 * n)).all()
    cp = cp[seer]
    named = (cp + a % n) % n
    rows = np.arange(len(a))
    said_werewolf = a < 2 * n
    np.testing.assert_array_equal(
        s.seer_results[seer][rows, named], np.where(said_werewolf, 1.0, -1.0)
    )


@pytest.mark.parametrize("n,k", CASES)
def test_counter_claiming_werewolves(n, k):
    """After each claim round exactly one living werewolf has a seer claim, it
    names a living human a werewolf, and every living werewolf accuses and
    votes for that player."""
    env, rec = play(n, k, "random/counter", 256)
    s, nxt = rec["state"], rec["next"]
    accusing = rec["live"] & (s.phase == PHASE_ACCUSE_1) & (s.phase_progress == 0)
    st = jax.tree_util.tree_map(lambda x: x[accusing], s)
    wolves = (st.roles == WEREWOLF) & st.alive
    fake = wolves & (st.claim_kind == CLAIM_SEER_WEREWOLF)
    np.testing.assert_array_equal(fake.sum(-1), 1)
    named = st.claim_target[fake]
    rows = np.arange(len(named))
    assert st.alive[rows, named].all() and (st.roles[rows, named] != WEREWOLF).all()
    assert not (wolves & ~fake & (st.claim_kind != CLAIM_NONE)).any()
    # the werewolves' votes at the end of each day: all for the named player
    last_vote = rec["live"] & (s.phase == PHASE_VOTE) & (nxt.phase != PHASE_VOTE)
    end = jax.tree_util.tree_map(lambda x: x[last_vote], nxt)
    start = jax.tree_util.tree_map(lambda x: x[last_vote], s)
    voters = (start.roles == WEREWOLF) & start.alive
    fake = voters & (start.claim_kind == CLAIM_SEER_WEREWOLF)
    target = start.claim_target[np.arange(len(fake)), np.argmax(fake, -1)]
    np.testing.assert_array_equal(
        np.where(voters, end.last_votes, -1), np.where(voters, target[:, None], -1)
    )


def test_informed_village_beats_random_werewolves():
    """2 werewolves and 6 humans: random play gives the village 22%; the
    informed village wins most games against random werewolves (67% in the
    probe), and naive trust in seer claims loses to counter-claiming
    werewolves (4% in the probe)."""
    rates = {}
    for teams in ("random/random", "informed/random", "informed/counter"):
        _, rec = play(8, 2, teams, 4000, seed=5)
        rates[teams] = (rec["winner"] == 0).mean()
    half_width = 5 * np.sqrt(0.25 / 4000)
    assert abs(rates["random/random"] - 0.2215) < half_width, rates
    assert rates["informed/random"] > 0.5 + half_width, rates
    assert rates["informed/counter"] < rates["random/random"], rates
