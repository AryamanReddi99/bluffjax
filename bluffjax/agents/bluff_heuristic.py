"""Heuristic Bluff agent that uses the challenge mechanism.

`make_policy(env)` returns a pure function `policy(rng, obs, avail) -> action`
of the acting player's observation and legal-action mask, for a Bluff env of
any size (the observation layout and the action indices depend on the env's
constructor arguments, see `bluffjax/environments/bluff/bluff.py`). It is
deterministic; rng is accepted for the common heuristic signature.

Decisions (rank offsets are relative, offset 0 is the reference rank):
- name a rank: the rank it holds most cards of, among those it may name
  (any rank on a free lead);
- build the claim: put down a card of the claimed rank while it holds one,
  then stop; with none to begin with, a one-card bluff with a card of the
  held rank furthest ahead in the claiming cycle;
- challenge or pass: challenge when the claim is provably false from its own
  hand (its cards of the claimed rank plus the claimed number exceed the
  cards of a rank in the deck), or when the claimant has no cards left and
  would go out unless caught; otherwise pass.
"""

from collections.abc import Callable

import jax.numpy as jnp

from bluffjax.environments.bluff.bluff import NAME_RANK, PLAY, Bluff
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


def make_policy(env: Bluff) -> Policy:
    R, C, D, n = env.num_ranks, env.cards_per_rank, env.deck_size, env.num_agents
    blocks = env.obs_blocks
    first_card, stop = env.play_action_start, env.stop_action
    offsets = jnp.arange(R)

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        del rng
        hand = obs[blocks["hand"]].reshape(C, R).sum(0)  # by rank offset
        phase = jnp.argmax(obs[blocks["phase"]])
        claim_size = obs[blocks["claim_size"]].sum()
        hand_sizes = obs[blocks["hand_sizes"]].reshape(n, D).sum(1)
        claimant = jnp.argmax(obs[blocks["claimant"]])

        name = jnp.argmax(jnp.where(avail[:R], hand, -1.0))
        held = avail[first_card:stop]  # the rank offsets it can put down
        furthest = jnp.argmax(jnp.where(held, offsets, -1))
        play = jnp.where(
            held[0], first_card, jnp.where(avail[stop], stop, first_card + furthest)
        )
        provably_false = hand[0] + claim_size > C
        claimant_would_go_out = hand_sizes[claimant] == 0
        challenge = jnp.where(
            provably_false | claimant_would_go_out,
            env.challenge_action,
            env.pass_action,
        )
        return jnp.select(
            [phase == NAME_RANK, phase == PLAY], [name, play], challenge
        ).astype(jnp.int32)

    return policy
