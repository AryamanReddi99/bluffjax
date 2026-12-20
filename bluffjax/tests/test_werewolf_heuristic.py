"""Tests of the scripted Werewolf agents (bluffjax/agents/werewolf_heuristic.py):
the observation view matches the env's state, every agent only plays legal
actions, the informed seer reports a result about a living player whenever it
has one, the counter-claiming werewolves keep one fake seer, vote together
and name the same player at night, and each scripted team beats random play
of the other."""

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
    VILLAGER,
    NO_REPORT,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    REPORT_HUMAN,
    REPORT_WEREWOLF,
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
def play(
    n: int, w: int, visible: bool, teams: str, num_games: int, seed: int = 0,
    reveal: bool = False,
):
    """num_games games of the village and werewolf policies of `teams`,
    each to the end. Returns the env and numpy records (T, B, ...)."""
    env = make(
        "werewolf", num_agents=n, num_werewolves=w, visible_votes=visible,
        reveal_roles=reveal,
    )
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


# (players, werewolves, visible votes, revealed roles)
CASES = [
    (6, 1, False, False), (6, 1, True, False), (8, 2, False, False),
    (8, 2, True, False), (9, 3, True, False), (6, 1, False, True),
    (8, 2, True, True),
]


def _live(rec, mask=None):
    """(state, next state, action) of the live steps (of those in mask)."""
    m = rec["live"] if mask is None else rec["live"] & mask
    pick = lambda tree: jax.tree_util.tree_map(lambda x: x[m], tree)
    return pick(rec["state"]), pick(rec["next"]), rec["action"][m]


@pytest.mark.parametrize("n,w,visible,reveal", CASES)
def test_view_matches_the_state(n, w, visible, reveal):
    env, rec = play(n, w, visible, "random/random", 64, reveal=reveal)
    s, _, _ = _live(rec)
    obs = rec["obs"][rec["live"]]
    v = jax.tree_util.tree_map(np.asarray, jax.vmap(lambda o: view(o, env))(obs))
    cp = s.current_player_idx
    rows = np.arange(len(cp))
    seats = (cp[:, None] + np.arange(n)) % n  # absolute player of each relative index
    rel = lambda x: np.take_along_axis(x, seats, -1)  # (..., n) by relative player

    def named(target):
        """(..., n) relative one-hot of absolute players, zero for -1."""
        shape = (len(cp),) + (1,) * (target.ndim - 1)
        relative = (target - cp.reshape(shape)) % n
        return (target >= 0)[..., None] & (relative[..., None] == np.arange(n))

    role = s.roles[rows, cp]
    np.testing.assert_array_equal(v.role, role)
    np.testing.assert_array_equal(v.phase, s.phase)
    np.testing.assert_array_equal(v.day, s.day)
    np.testing.assert_array_equal(v.alive, rel(s.alive))
    np.testing.assert_array_equal(v.killed_at_night, rel(s.killed_day >= 0))
    shown = rel(s.voted_out_day >= 0) & reveal
    for role_id, field in (
        (VILLAGER, v.revealed_villager), (WEREWOLF, v.revealed_werewolf), (SEER, v.revealed_seer)
    ):
        np.testing.assert_array_equal(field, shown & (rel(s.roles) == role_id))
    assert v.revealed_villager.any() == reveal
    is_seer = (role == SEER)[:, None]
    results = rel(s.seer_results)
    np.testing.assert_array_equal(v.found_werewolf, is_seer & (results == REPORT_WEREWOLF))
    np.testing.assert_array_equal(v.found_human, is_seer & (results == REPORT_HUMAN))

    is_werewolf = (role == WEREWOLF)[:, None]
    several = w > 1
    partners = rel(s.roles == WEREWOLF) & (np.arange(n) > 0) & is_werewolf
    np.testing.assert_array_equal(v.partners, partners & several)
    kill_names = named(s.kill_votes).sum(1) * is_werewolf
    np.testing.assert_array_equal(v.kill_names, kill_names * several)

    # [game, day, reporter, player], reporters relative too
    by_reporter = lambda x: np.take_along_axis(x, seats[:, None, :, None], 2)
    target = named(s.claim_target)
    for kind, field in ((REPORT_WEREWOLF, v.claim_werewolf), (REPORT_HUMAN, v.claim_human)):
        expected = by_reporter(target & (s.claim_kind == kind)[..., None])
        np.testing.assert_array_equal(field, expected)
    np.testing.assert_array_equal(v.first_speakers, named(s.first_speakers))

    days = np.arange(env.num_ballot_days)
    shown = np.ones((len(cp), len(days)), bool) if visible else days < s.day[:, None]
    ballots = by_reporter(named(s.ballots[:, : env.num_ballot_days]))
    np.testing.assert_array_equal(v.ballots, ballots & shown[:, :, None, None])
    if visible:
        # no day follows the last night of some games
        today = (np.arange(env.num_days) == s.day[:, None])[:, :, None, None]
        np.testing.assert_array_equal(v.votes_today, (ballots & today).sum((1, 2)))
    else:
        assert not v.votes_today.any()


@pytest.mark.parametrize("teams", sorted(TEAMS))
@pytest.mark.parametrize("n,w,visible,reveal", CASES)
def test_only_legal_actions(n, w, visible, reveal, teams):
    env, rec = play(n, w, visible, teams, 256, reveal=reveal)
    m = rec["live"]
    legal = np.take_along_axis(rec["avail"], rec["action"][..., None], -1)[..., 0]
    assert legal[m].all()
    assert set(np.unique(rec["state"].phase[m])) == {PHASE_NIGHT, PHASE_CLAIM, PHASE_VOTE}


@pytest.mark.parametrize("n,w,visible,reveal", CASES)
def test_informed_seer_reports(n, w, visible, reveal):
    """The seer reports whenever it has a result about another living player,
    about such a player and truthfully; a living werewolf it has found comes
    first, then a living human it has not reported yet."""
    env, rec = play(n, w, visible, "informed/counter", 256, reveal=reveal)
    s, _, action = _live(rec, rec["state"].phase == PHASE_CLAIM)
    cp = s.current_player_idx
    rows = np.arange(len(cp))
    seer = s.roles[rows, cp] == SEER
    assert seer.sum() > 150
    s = jax.tree_util.tree_map(lambda x: x[seer], s)
    action, cp, rows = action[seer], cp[seer], rows[: seer.sum()]

    results = np.where(s.alive, s.seer_results, NO_REPORT)
    results[rows, cp] = NO_REPORT
    has_result = (results != NO_REPORT).any(-1)
    np.testing.assert_array_equal(action != env.silent_action, has_result)
    assert 0.5 < has_result.mean() < 1.0

    m = env.num_others
    a, r, c = action[has_result], results[has_result], cp[has_result]
    named = (c + 1 + a % m) % n
    said = np.where(a < env.human_report_offset, REPORT_WEREWOLF, REPORT_HUMAN)
    assert (a >= env.werewolf_report_offset).all()
    held = r[np.arange(len(a)), named]
    np.testing.assert_array_equal(said, held)
    knows_werewolf = (r == REPORT_WEREWOLF).any(-1)
    np.testing.assert_array_equal(said == REPORT_WEREWOLF, knows_werewolf)
    assert knows_werewolf.any() and not knows_werewolf.all()

    # a human result is reported again only when every one has been reported
    before = s.claim_kind[has_result][np.arange(len(a)), :, c] == REPORT_HUMAN
    before_target = s.claim_target[has_result][np.arange(len(a)), :, c]
    reported = (before[..., None] & (before_target[..., None] == np.arange(n))).any(1)
    new = (r == REPORT_HUMAN) & ~reported
    repeats = (said == REPORT_HUMAN) & reported[np.arange(len(a)), named]
    assert not (repeats & new.any(-1)).any()


@pytest.mark.parametrize("n,w,visible,reveal", CASES)
@pytest.mark.parametrize("village", ["random", "informed"])
def test_counter_claiming_werewolves(n, w, visible, reveal, village):
    """On every day exactly one living werewolf makes a report, it calls a
    living human a werewolf and every living werewolf votes for that player;
    at night every werewolf names the same player. With revealed roles the
    report calls a living human reporter a werewolf, or without one a living
    human human, and the werewolves all vote for the accused or else for one
    human that was not called human."""
    env, rec = play(n, w, visible, f"{village}/counter", 256, reveal=reveal)
    s, nxt = rec["state"], rec["next"]

    # the last vote of each day: the record of the day is complete after it
    start, end, _ = _live(rec, (s.phase == PHASE_VOTE) & (nxt.phase != PHASE_VOTE))
    rows = np.arange(len(start.day))
    wolves = (start.roles == WEREWOLF) & start.alive
    kind = start.claim_kind[rows, start.day]
    target = start.claim_target[rows, start.day]
    fake = wolves & (kind != NO_REPORT)
    np.testing.assert_array_equal(fake.sum(-1), 1)
    seat = np.argmax(fake, -1)
    accuses = kind[rows, seat] == REPORT_WEREWOLF
    named = target[rows, seat]
    assert start.alive[rows, named].all() and (start.roles[rows, named] != WEREWOLF).all()
    ballots = end.ballots[rows, start.day]
    voted = np.where(wolves, ballots, -1).max(-1)  # one player for the whole pack
    np.testing.assert_array_equal(
        np.where(wolves, ballots, -1), np.where(wolves, voted[:, None], -1)
    )
    assert (start.roles[rows, voted] != WEREWOLF).all()
    np.testing.assert_array_equal(voted == named, accuses)
    if reveal:
        # the accused is a human that had made a report before this day
        earlier = np.arange(env.num_days) < start.day[:, None]
        reporter = ((start.claim_kind != NO_REPORT) & earlier[:, :, None]).any(1)
        reporter |= start.claim_kind[rows, start.day] != NO_REPORT
        human_reporter = reporter & start.alive & (start.roles != WEREWOLF)
        assert human_reporter[rows, named][accuses].all()
        assert accuses.any() and not accuses.all()
    else:
        assert accuses.all()

    # the last name of each night
    start, end, _ = _live(rec, (s.phase == PHASE_NIGHT) & (nxt.phase != PHASE_NIGHT))
    wolves = (start.roles == WEREWOLF) & start.alive
    names = np.where(wolves, end.kill_votes, -1)
    assert (names.max(-1) >= 0).all()
    np.testing.assert_array_equal(names, np.where(wolves, names.max(-1)[:, None], -1))


@pytest.mark.parametrize("n,w,visible", [(6, 1, False), (8, 2, True)])
def test_informed_village_reads_the_revealed_roles(n, w, visible):
    """With revealed roles a human votes for a werewolf whenever a living
    reporter stands refuted: it called a player shown as a villager or the
    seer a werewolf, or one shown as a werewolf human."""
    env, rec = play(n, w, visible, "informed/random", 2000, reveal=True)
    s, _, action = _live(rec, rec["state"].phase == PHASE_VOTE)
    cp = s.current_player_idx
    rows = np.arange(len(cp))
    idx = np.arange(n)
    werewolf = s.roles == WEREWOLF
    shown = s.voted_out_day >= 0
    names = s.claim_target[..., None] == idx  # [game, day, reporter, player]
    says_werewolf = (names & (s.claim_kind == REPORT_WEREWOLF)[..., None]).any(1)
    says_human = (names & (s.claim_kind == REPORT_HUMAN)[..., None]).any(1)
    refuted = (says_werewolf & (shown & ~werewolf)[:, None, :]).any(-1) | (
        says_human & (shown & werewolf)[:, None, :]
    ).any(-1)
    assert not (refuted & ~werewolf).any()  # the seer's reports are true
    votes = ~werewolf[rows, cp] & (refuted & s.alive).any(-1)
    assert votes.sum() > 100
    target = (cp + 1 + action) % n
    assert werewolf[rows, target][votes].all()


def test_scripted_teams_beat_random_play():
    """8 players, 2 werewolves, visible votes: the werewolves win 77% of
    random games; the informed village holds random werewolves far below
    that, the counter-claiming werewolves beat a random village more often,
    and the two scripted teams against each other end up between."""
    games = 4000
    rates = {
        teams: (play(8, 2, True, teams, games, seed=5)[1]["winner"] == 1).mean()
        for teams in TEAMS
    }
    margin = 5 * np.sqrt(0.25 / games)
    assert abs(rates["random/random"] - 81 / 105) < margin, rates
    assert rates["informed/random"] < 0.5 - margin, rates
    assert rates["random/counter"] > rates["random/random"] + margin, rates
    assert rates["informed/random"] < rates["informed/counter"] < rates["random/counter"], rates
