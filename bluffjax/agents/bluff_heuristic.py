"""Heuristic Bluff agent that uses the challenge mechanism.

`make_policy(env)` returns a pure function `policy(rng, obs, avail) -> action`
of the acting player's observation and legal-action mask, for a Bluff env of
any size (the observation layout depends on the env's constructor arguments,
see `bluffjax/environments/bluff/bluff.py`). It is deterministic; rng is
accepted for the common heuristic signature.

Decisions (rank offsets are relative, offset 0 is the reference rank):
- name a rank (free lead): the rank it holds most cards of;
- claim size: the number of cards it holds of the rank to claim, at least 1
  (a one-card bluff when it holds none), within the legal sizes;
- play: a card of the claimed rank while it holds one, otherwise a card of
  the held rank furthest ahead in the claiming cycle;
- challenge or pass: challenge when the claim is provably false from its own
  hand (its cards of the claimed rank plus the claimed number exceed the
  cards of a rank in the deck), or when the claimant has no cards left and
  would win unless caught; otherwise pass.
"""

from collections.abc import Callable

import jax.numpy as jnp

from bluffjax.environments.bluff.bluff import (
    CLAIM,
    MAX_CLAIM,
    NAME_RANK,
    NUM_PHASES,
    PLAY,
    Bluff,
)
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

CHALLENGE_ACTION, PASS_ACTION = 0, 1

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


def make_policy(env: Bluff) -> Policy:
    R, C, D, n = env.num_ranks, env.cards_per_rank, env.deck_size, env.num_agents
    rank_block = C * R
    hand_sizes_start = 3 * rank_block + D
    claim_size_start = 3 * rank_block + (n + 1) * D
    claimant_start = claim_size_start + MAX_CLAIM
    phase_start = claimant_start + n
    offsets = jnp.arange(env.action_dim)

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        del rng
        # own hand by rank offset, without the cards picked so far
        hand = obs[:rank_block].reshape(C, R).sum(0)
        hand_by_action = jnp.zeros(env.action_dim).at[:R].set(hand)
        phase = jnp.argmax(obs[phase_start : phase_start + NUM_PHASES])
        claim_size = obs[claim_size_start : claim_size_start + MAX_CLAIM].sum()
        hand_sizes = (
            obs[hand_sizes_start : hand_sizes_start + n * D].reshape(n, D).sum(1)
        )
        claimant = jnp.argmax(obs[claimant_start : claimant_start + n])

        name = jnp.argmax(jnp.where(avail, hand_by_action, -1.0))
        size = jnp.clip(hand[0], 1, avail.sum()).astype(jnp.int32) - 1
        furthest = jnp.argmax(jnp.where(avail, offsets, -1))
        play = jnp.where(avail[0], 0, furthest)
        provably_false = hand[0] + claim_size > C
        claimant_would_win = hand_sizes[claimant] == 0
        challenge = jnp.where(
            provably_false | claimant_would_win, CHALLENGE_ACTION, PASS_ACTION
        )
        return jnp.select(
            [phase == NAME_RANK, phase == CLAIM, phase == PLAY],
            [name, size, play],
            challenge,
        ).astype(jnp.int32)

    return policy
