"""Scripted Werewolf agents.

Every agent is a pure function `policy(rng, obs, avail) -> action` of the
acting player's observation and legal-action mask, made for a Werewolf env
by a make_* function (the observation layout depends on the env's settings,
see bluffjax/environments/werewolf/werewolf.py). It reads only the
observation: players are relative to the acting player (0 is itself) and so
are its choices. Among equally good legal actions it picks uniformly at
random.

- random_policy: a uniformly random legal action (either team).
- make_informed_village: the humans' scripted play.
    * Seer: at night it checks a random unchecked living player; every day
      it reports a result about a living player: a werewolf it has found,
      else a human it has not reported yet, else a human it has. It stays
      silent only when it has no result about a living player.
    * What a human knows for sure. Only the seer and the werewolves make
      reports, and the werewolves cannot kill a werewolf, so a reporter
      killed at night was the seer: its reports are true and every other
      reporter is a werewolf. A reporter that calls the acting player or a
      player killed at night a werewolf is a werewolf. The seer knows its
      results, and that every other reporter is a werewolf. With revealed
      roles (the env's reveal_roles): a player voted out and shown as the
      seer was the seer, with the same consequences; a reporter that called
      a player shown as a villager or the seer a werewolf, or a player shown
      as a werewolf human, is a werewolf; and a reporter that called a
      player shown as a werewolf a werewolf is *confirmed* (a werewolf can
      give up a partner, so this is no proof).
    * Vote: the most suspected living player. Suspicion is +100 for a known
      werewolf and -100 for a known human; otherwise +2 for a reporter if
      there has been more than one and -3 for a confirmed one, +1 per
      reporter (not a known werewolf) that called the player a werewolf,
      unless the player is a reporter itself (two reporters calling each
      other werewolves say nothing), and -1 per such reporter that called it
      human, a confirmed reporter's reports counting three times and also
      against another reporter; and +0.1 per ballot cast for it so far today
      (visible votes only), so that equally suspected players are settled by
      the votes already cast.
- make_counter_claiming_werewolves: the werewolves' scripted play.
    * Claim: one living werewolf plays the seer: the werewolf that speaks
      first on the first day, and when it is dead a remaining one. Every day
      it calls a living human a werewolf: a human reporter (the real seer),
      else the player it called a werewolf before, else a random one. The
      other werewolves stay silent.
    * Vote: every werewolf votes for the player that report names today.
    * Night: a werewolf names the player an earlier werewolf has named this
      night, else a living human reporter, else a random living human.
    * With revealed roles a false accusation is found out as soon as the
      accused is voted out, so the werewolf that plays the seer only calls a
      human reporter a werewolf; without one it calls a living human human,
      which is true (one it has not called human before, if there is one).
      Every werewolf then votes for the accused, else for the first living
      human in seat order from the day's first speaker that was not called
      human today.
- make_team_policy(village, werewolves): each player follows its team's
  policy (the role is in the observation).

Werewolf-team win rates of 8 players, 2 werewolves and visible votes (20000
games each): random against random 0.77, random werewolves against the
informed village 0.01, counter-claiming werewolves against a random village
0.89 and against the informed village 0.29. With revealed roles as well: 0.77,
0.01, 0.90 and 0.10 (a village that can check reports is much stronger).
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from bluffjax.environments.werewolf.werewolf import (
    NUM_PHASES,
    NUM_ROLES,
    PHASE_CLAIM,
    PHASE_NIGHT,
    SEER,
    VILLAGER,
    WEREWOLF,
    Werewolf,
)
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


class View(NamedTuple):
    """An observation's fields. Every player axis (n) and every player named
    is relative to the acting player (0 is itself)."""

    role: IntArray
    phase: IntArray
    day: IntArray
    alive: BoolArray  # (n,)
    killed_at_night: BoolArray  # (n,)
    # (n,) the roles shown of the players voted out; False without reveal_roles
    revealed_villager: BoolArray
    revealed_werewolf: BoolArray
    revealed_seer: BoolArray
    found_werewolf: BoolArray  # (n,) the seer's results; False unless the seer
    found_human: BoolArray  # (n,)
    partners: BoolArray  # (n,) the other werewolves; False unless a werewolf
    kill_names: FloatArray  # (n,) werewolves that named the player this night
    claim_werewolf: BoolArray  # (days, n, n) [day, reporter, called a werewolf]
    claim_human: BoolArray  # (days, n, n) [day, reporter, called human]
    first_speakers: BoolArray  # (days, n)
    ballots: BoolArray  # (ballot days, n, n) [day, voter, voted for]
    votes_today: FloatArray  # (n,) ballots cast for the player in today's vote


def view(obs: FloatArray, env: Werewolf) -> View:
    """The fields of an observation of env."""
    n, days = env.num_agents, env.num_days
    sizes = [
        NUM_ROLES,
        NUM_PHASES,
        env.num_nights,
        n * env.num_death_bits,
        env.num_reveal_bits,
        2 * n,
        env.num_pack_bits,
        days * n * 2 * n,
        days * n,
        env.num_ballot_days * n * n,
    ]
    assert sum(sizes) == env.obs_dim
    starts = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
    role, phase, day, deaths, revealed, seer, pack, claims, first, ballots = (
        obs[a:b] for a, b in zip(starts[:-1], starts[1:])
    )
    day = jnp.argmax(day).astype(jnp.int32)
    deaths = deaths.reshape(n, env.num_death_bits) > 0
    if env.reveal_roles:
        revealed = revealed.reshape(n, NUM_ROLES) > 0
    else:
        revealed = jnp.zeros((n, NUM_ROLES), bool)
    seer = seer.reshape(n, 2) > 0
    claims = claims.reshape(days, n, 2, n) > 0
    ballots = ballots.reshape(env.num_ballot_days, n, n) > 0
    if env.num_pack_bits:
        partners, kill_names = pack[:n] > 0, pack[n:]
    else:
        partners, kill_names = jnp.zeros(n, bool), jnp.zeros(n, jnp.float32)
    if env.visible_votes:
        # no day follows the last night of some games: nothing then
        today = jnp.arange(days) == day
        votes_today = (ballots & today[:, None, None]).sum((0, 1)).astype(jnp.float32)
    else:
        votes_today = jnp.zeros(n, jnp.float32)
    return View(
        role=jnp.argmax(role).astype(jnp.int32),
        phase=jnp.argmax(phase).astype(jnp.int32),
        day=day,
        alive=~deaths.any(-1),
        killed_at_night=deaths[:, :days].any(-1),
        revealed_villager=revealed[:, VILLAGER],
        revealed_werewolf=revealed[:, WEREWOLF],
        revealed_seer=revealed[:, SEER],
        found_werewolf=seer[:, 1],
        found_human=seer[:, 0],
        partners=partners,
        kill_names=kill_names,
        claim_werewolf=claims[:, :, 0],
        claim_human=claims[:, :, 1],
        first_speakers=first.reshape(days, n) > 0,
        ballots=ballots,
        votes_today=votes_today,
    )


def _pick(rng: PRNGKeyArray, score: FloatArray, avail: BoolArray) -> IntArray:
    """A legal action of the highest score, uniformly at random among them."""
    score = jnp.where(avail, score, -jnp.inf)
    best = avail & (score == score.max())
    return jax.random.categorical(rng, jnp.where(best, 0.0, -jnp.inf)).astype(jnp.int32)


def _actions(
    env: Werewolf, target: FloatArray, werewolf_report: FloatArray, human_report: FloatArray
) -> FloatArray:
    """Scores of the actions from scores (n,) of the players as a target, as
    the subject of a werewolf report and of a human report; staying silent
    scores 0."""
    return jnp.concatenate(
        [target[1:], werewolf_report[1:], human_report[1:], jnp.zeros(1)]
    ).astype(jnp.float32)


def random_policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """A uniformly random legal action."""
    return jax.random.categorical(rng, jnp.where(avail, 0.0, -jnp.inf)).astype(jnp.int32)


def make_informed_village(env: Werewolf) -> Policy:
    """The humans' scripted play (module docstring)."""
    not_self = jnp.arange(env.num_agents) > 0

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        v = view(obs, env)
        is_seer = v.role == SEER
        says_werewolf = v.claim_werewolf.any(0)  # (reporter, player)
        says_human = v.claim_human.any(0)
        reporter = (says_werewolf | says_human).any(-1)

        # what the acting player knows for sure
        dead_seer = (reporter & v.killed_at_night) | v.revealed_seer
        no_werewolf = v.killed_at_night | v.revealed_villager | v.revealed_seer
        liar = says_werewolf[:, 0] | (says_werewolf & no_werewolf).any(-1)
        liar = liar | (says_human & v.revealed_werewolf).any(-1) | v.revealed_werewolf
        liar = liar | (reporter & ~dead_seer & dead_seer.any())
        liar = (liar | (reporter & is_seer)) & not_self
        werewolf = liar | (says_werewolf & dead_seer[:, None]).any(0) | v.found_werewolf
        human = (says_human & dead_seer[:, None]).any(0) | v.found_human

        believed = reporter & ~liar & not_self
        confirmed = believed & (says_werewolf & v.revealed_werewolf).any(-1)
        weight = (believed * (1.0 + 2.0 * confirmed))[:, None]
        suspicion = (
            100.0 * werewolf
            - 100.0 * human
            + 2.0 * (reporter & (reporter.sum() > 1))
            - 3.0 * confirmed
            + (says_werewolf * weight * (~reporter | confirmed[:, None])).sum(0)
            - (says_human * weight).sum(0)
            + 0.1 * v.votes_today
        )

        # the seer's reports: a living werewolf, a new living human, a
        # living human again; never a dead player
        reported = says_human[0]
        werewolf_report = jnp.where(v.alive, 3.0, -1.0)
        human_report = jnp.where(v.alive, jnp.where(reported, 1.0, 2.0), -1.0)

        target = jnp.where(v.phase == PHASE_NIGHT, 0.0, suspicion)
        return _pick(rng, _actions(env, target, werewolf_report, human_report), avail)

    return policy


def make_counter_claiming_werewolves(env: Werewolf) -> Policy:
    """The werewolves' scripted play (module docstring)."""

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        v = view(obs, env)
        pack = v.partners.at[0].set(True)
        says_werewolf = v.claim_werewolf.any(0)  # (reporter, player)
        reporter = (says_werewolf | v.claim_human.any(0)).any(-1)
        human = v.alive & ~pack
        human_reporter = human & reporter

        # night: follow an earlier werewolf, else a human reporter
        kill = 4.0 * (v.kill_names > 0) + 2.0 * human_reporter

        # claim: silent if a living partner plays the seer, otherwise call a
        # human reporter a werewolf, else the same player as before
        plays_seer = ~(v.partners & v.alive & reporter).any()
        today = (jnp.arange(env.num_days) == v.day)[:, None, None]
        by_pack = (pack & v.alive)[:, None]
        named_today = (v.claim_werewolf & today & by_pack).any((0, 1))
        if env.reveal_roles:
            # only a human reporter is called a werewolf; without one a human
            # is called human, a new one first
            accuse = jnp.where(human_reporter & plays_seer, 1.0, -1.0)
            clear = jnp.where(human & plays_seer, 2.0 - v.claim_human.any(0)[0], -1.0)
            clear = jnp.where(human_reporter.any(), -1.0, clear)
            # vote: the accused, else the first human from the first speaker
            # that the pack has not called human today
            cleared_today = (v.claim_human & today & by_pack).any((0, 1))
            first = jnp.argmax((v.first_speakers & today[:, 0]).any(0))
            order = (jnp.arange(env.num_agents) - first) % env.num_agents
            vote = 4.0 * named_today + 1.0 - order / env.num_agents - 2.0 * cleared_today
            vote = jnp.where(human, vote, -3.0)
        else:
            accuse = 1.0 + 4.0 * human_reporter + 2.0 * says_werewolf[0]
            accuse = jnp.where(human & plays_seer, accuse, -1.0)
            clear = jnp.full(env.num_agents, -1.0)
            # vote: the living human a werewolf has called a werewolf today
            vote = jnp.where(human, 4.0 * named_today, -1.0)

        target = jnp.where(v.phase == PHASE_NIGHT, kill, vote)
        return _pick(rng, _actions(env, target, accuse, clear), avail)

    return policy


def make_team_policy(village: Policy, werewolves: Policy) -> Policy:
    """Each player follows its team's policy."""

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        return jnp.where(
            obs[WEREWOLF] > 0, werewolves(rng, obs, avail), village(rng, obs, avail)
        )

    return policy
