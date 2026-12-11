"""Scripted Werewolf agents.

Every agent is a pure function `policy(rng, obs, avail) -> action` of the
acting player's observation and legal-action mask, made for a Werewolf env
by a make_* function (the observation layout depends on num_agents, see
bluffjax/environments/werewolf/werewolf.py). It reads only the observation:
players are relative to the acting player (0 is itself) and so are its
choices. Ties are broken uniformly at random.

- random_policy: a uniformly random legal action (either team).
- make_informed_village: the humans' scripted play.
    * Seer: at night it checks an unchecked living player, preferring other
      seer claimers (who must be lying); every day it claims truthfully: a
      living werewolf it has found, else a living human it has found.
    * Doctor: protects a living seer claimer it doesn't know to be lying
      (any living player when there is none). Doctor and villagers make no
      claim.
    * Suspicion of each other living player: +1 per seer claim naming it a
      werewolf and -1 per seer claim clearing it, counting the latest claims
      of every player (dead ones too) not known to be lying; +3 if it is
      known to be lying; for the seer, +10 / -10 for its own findings. A
      player is known to be lying if it names the acting player a werewolf,
      or claims the acting player's role (doctor or seer).
    * Accuse (both rounds): the most suspected player if its suspicion is
      positive, else pass. Vote: the most suspected player, ties broken by
      the accusations it received today.
- make_counter_claiming_werewolves: one werewolf claims to be the seer and
  names a human a werewolf (the real seer if a human has claimed seer, else
  its previous target while alive, else a random human), renewing the claim
  every day; the werewolf that speaks first takes the role, the others make
  no claim. Every werewolf accuses (both rounds) and votes for the player
  that claim names, and at night attacks a living human seer claimer (a
  random human when there is none).
- make_team_policy(village, werewolves): each player follows its team's
  policy (the role is in the observation).
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.environments.werewolf.werewolf import (
    DOCTOR,
    NUM_PHASES,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    SEER,
    WEREWOLF,
    Werewolf,
)
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


class View(NamedTuple):
    """The observation's fields (players relative to the acting player)."""

    role: IntArray
    phase: IntArray
    alive: BoolArray  # (n,)
    teammates: BoolArray  # (n,) the other werewolves, if a werewolf
    found_werewolf: BoolArray  # (n,) seer only
    found_human: BoolArray  # (n,) seer only
    unchecked: BoolArray  # (n,) seer only (all True otherwise)
    claim_doctor: BoolArray  # (n,) claimer
    claim_werewolf: BoolArray  # (n, n) claimer, named player
    claim_human: BoolArray  # (n, n)
    accused_today: FloatArray  # (n,) accusations received in today's rounds


def view(obs: FloatArray, n: int) -> View:
    """Splits a Werewolf observation of an n-player env into its fields."""
    sizes = [4, NUM_PHASES, n, n, 3 * n, n * (2 * n + 1), 2 * n * n, n * n]
    parts = jnp.split(obs, np.cumsum(sizes)[:-1])
    role, phase, alive, teammates, seer, claims, accusations, _ = parts
    seer = seer.reshape(n, 3)
    claims = claims.reshape(n, 2 * n + 1) > 0
    return View(
        role=jnp.argmax(role),
        phase=jnp.argmax(phase),
        alive=alive > 0,
        teammates=teammates > 0,
        found_werewolf=seer[:, 2] > 0,
        found_human=seer[:, 0] > 0,
        unchecked=~(seer[:, 0] > 0) & ~(seer[:, 2] > 0),
        claim_doctor=claims[:, 0],
        claim_werewolf=claims[:, 1 : n + 1],
        claim_human=claims[:, n + 1 :],
        accused_today=accusations.reshape(2, n, n).sum((0, 1)),
    )


def _pick(rng: PRNGKeyArray, *preferences: BoolArray) -> tuple[IntArray, BoolArray]:
    """A uniformly random index of the first non-empty mask, and whether any
    mask was non-empty."""
    choice, found = jnp.int32(0), jnp.bool_(False)
    for i, mask in enumerate(preferences):
        logits = jnp.where(mask, 0.0, -jnp.inf)
        c = jax.random.categorical(jax.random.fold_in(rng, i), logits)
        choice = jnp.where(found, choice, c)
        found = found | mask.any()
    return choice.astype(jnp.int32), found


def random_policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """A uniformly random legal action."""
    return jax.random.categorical(rng, jnp.where(avail, 0.0, -jnp.inf)).astype(jnp.int32)


def make_informed_village(env: Werewolf) -> Policy:
    n = env.num_agents
    me = jnp.arange(n) == 0

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        v = view(obs, n)
        k_night, k_claim, k_choice = jax.random.split(rng, 3)
        others = v.alive & ~me
        is_seer, is_doctor = v.role == SEER, v.role == DOCTOR
        seer_claimer = v.claim_werewolf.any(1) | v.claim_human.any(1)
        liar = ~me & (
            v.claim_werewolf[:, 0]
            | (is_seer & seer_claimer)
            | (is_doctor & v.claim_doctor)
        )
        trusted = (~me & ~liar).astype(jnp.float32)[:, None]
        suspicion = (
            3.0 * liar
            + (trusted * (v.claim_werewolf.astype(jnp.float32) - v.claim_human)).sum(0)
            + 10.0 * is_seer * (v.found_werewolf.astype(jnp.float32) - v.found_human)
        )
        noise = jax.random.uniform(k_choice, (n,))
        ranked = suspicion + 0.01 * v.accused_today + 0.001 * noise
        suspect = jnp.argmax(jnp.where(others, ranked, -jnp.inf)).astype(jnp.int32)

        # Night
        protect, _ = _pick(k_night, v.alive & seer_claimer & ~liar, v.alive)
        check, _ = _pick(k_night, others & v.unchecked & liar, others & v.unchecked, others)
        night = jnp.where(is_doctor, protect, check)

        # Claim (the seer only)
        report, has_report = _pick(
            k_claim, others & v.found_werewolf, others & v.found_human
        )
        offset = jnp.where(
            (others & v.found_werewolf).any(),
            env.seer_werewolf_claim_offset,
            env.seer_human_claim_offset,
        )
        claim = jnp.where(is_seer & has_report, offset + report, env.noop_action)

        accuse = jnp.where(suspicion[suspect] > 0, suspect, env.noop_action)
        return jnp.select(
            [v.phase == PHASE_NIGHT, v.phase == PHASE_CLAIM, v.phase == PHASE_VOTE],
            [night, claim, suspect],
            accuse,
        ).astype(jnp.int32)

    return policy


def make_counter_claiming_werewolves(env: Werewolf) -> Policy:
    n = env.num_agents
    me = jnp.arange(n) == 0

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        v = view(obs, n)
        k_night, k_claim, k_target = jax.random.split(rng, 3)
        pack = (v.teammates | me) & v.alive
        humans = v.alive & ~pack
        seer_claimer = v.claim_werewolf.any(1) | v.claim_human.any(1)
        human_claimers = humans & seer_claimer

        # The pack's fake seer: a living werewolf with a seer claim, or this
        # one if there is none yet
        fake_seer = seer_claimer[0] | ~(pack & ~me & seer_claimer).any()
        named = (v.claim_werewolf & pack[:, None]).any(0) & humans

        target, _ = _pick(k_target, named, human_claimers, humans)
        night, _ = _pick(k_night, human_claimers, humans)
        renewed, _ = _pick(k_claim, human_claimers, v.claim_werewolf[0] & humans, humans)
        claim = jnp.where(
            fake_seer, env.seer_werewolf_claim_offset + renewed, env.noop_action
        )
        return jnp.select(
            [v.phase == PHASE_NIGHT, v.phase == PHASE_CLAIM], [night, claim], target
        ).astype(jnp.int32)

    return policy


def make_team_policy(village: Policy, werewolves: Policy) -> Policy:
    """Each player follows its team's policy."""

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        werewolf = jnp.argmax(obs[:4]) == WEREWOLF
        return jnp.where(
            werewolf, werewolves(rng, obs, avail), village(rng, obs, avail)
        ).astype(jnp.int32)

    return policy
