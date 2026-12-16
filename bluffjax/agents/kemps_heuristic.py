"""Scripted Kemps players: the reference a learner is measured against.

make_kemps_heuristic(env, keyed, eavesdrop) returns a pure function
`policy(rng, obs, avail) -> action` of one player's observation row and
legal-action mask (vmap it over the players), the interface of every scripted
policy. It reads only the observation, whose layout is Kemps.obs_from_state's,
and never the environment state. The mask tells it which swaps exist; every
action it picks is legal (tested in tests/test_kemps.py). rng is used for the
pre-game tokens only.

Collecting is greedy. A hand is worth the sum, over its ranks, of the squared
number of cards of the rank (four of a kind 16, three and one 10, two pairs
8, ...). At a game step the player takes the swap that raises this value the
most, the first in action order on ties (it gives its least valuable card and
takes the most useful one), and passes when no swap raises it; so it keeps
four of a kind once it holds them.

What the player does about four of a kind follows the env's rules:
- call_about="self": it declares KEMPS as soon as it holds four of a kind.
- call_about="partner" with a signal channel of two symbols or more: its hand
  state is one bit, code = 1 if it holds four of a kind. At every signal step
  it emits the symbol (code + key) mod comm_dim, and at a game step it
  declares KEMPS if its partner's latest symbol, decoded the same way, says
  the partner holds four of a kind.
    keyed=False: key = 0, the fixed public convention (symbol 1 means four of
        a kind), which the opponents can read too.
    keyed=True: key = the sender's first pre-game token, which only its
        partner sees. Tokens are drawn uniformly at random, so with
        pregame_vocab a multiple of comm_dim a symbol by itself says nothing
        about the hand. (Somebody who remembers a player's earlier symbols
        sees the symbol change when the hand is completed; the observation
        holds the latest symbol only.)
- call_about="partner" without such a channel: it never declares KEMPS, as
  nothing tells it about its partner's hand.
- eavesdrop=True (two teams): it declares STOP KEMPS if an opponent's latest
  symbol, read with the fixed public convention (the only one readable
  without the key), says that opponent holds four of a kind. KEMPS comes
  first when both apply.
At a pre-game step it sends a uniformly random token, and at a signal step
that it has no use for symbol 0.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from bluffjax.environments.kemps.kemps import (
    GAME,
    GROUP_FEATURES,
    HAND_SIZE,
    MAX_TEAMS,
    NUM_GROUPS,
    NUM_STEP_TYPES,
    PREGAME,
    Kemps,
)
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]

SYMBOL_FOUR = 1  # the public convention's symbol for "I hold four of a kind"


class ObsLayout:
    """Where each part of one player's observation row is (the order of
    Kemps.obs_from_state)."""

    def __init__(self, env: Kemps) -> None:
        self.env = env
        groups = NUM_GROUPS * GROUP_FEATURES
        self.hand = slice(0, groups)
        self.center = slice(groups, 2 * groups)
        self.center_age = slice(2 * groups, 2 * groups + env.sweep_after)
        self.step_type = slice(self.center_age.stop, self.center_age.stop + NUM_STEP_TYPES)
        self.pregame = slice(
            self.step_type.stop,
            self.step_type.stop + 2 * env.num_pregame_steps * env.pregame_vocab,
        )
        # within self.pregame: the partner's tokens
        self.partner_tokens = slice(
            self.pregame.start + env.num_pregame_steps * env.pregame_vocab, self.pregame.stop
        )
        self.symbols = slice(self.pregame.stop, self.pregame.stop + 2 * MAX_TEAMS * env.comm_dim)
        # within self.symbols: the partner's row, and the opponents' two rows
        self.partner_symbol = slice(
            self.symbols.start + env.comm_dim, self.symbols.start + 2 * env.comm_dim
        )
        self.opponent_symbols = slice(self.partner_symbol.stop, self.symbols.stop)

    def groups(self, obs: FloatArray, part: slice) -> tuple[IntArray, IntArray]:
        """The (4,) groups of `part` (self.hand or self.center): their number
        of cards (0 where there is no group) and the number of cards of their
        rank on the other side."""
        features = obs[part].reshape(NUM_GROUPS, GROUP_FEATURES)
        copies = (features[:, :NUM_GROUPS] * jnp.arange(1, NUM_GROUPS + 1)).sum(axis=1)
        other = (features[:, NUM_GROUPS:] * jnp.arange(NUM_GROUPS)).sum(axis=1)
        return copies.astype(jnp.int32), other.astype(jnp.int32)

    def step_type_of(self, obs: FloatArray) -> IntArray:
        return jnp.argmax(obs[self.step_type])

    def first_tokens(self, obs: FloatArray) -> IntArray:
        """(2,) the observer's and its partner's first pre-game token (0
        before it is sent)."""
        tokens = obs[self.pregame].reshape(2, self.env.num_pregame_steps, self.env.pregame_vocab)
        return jnp.argmax(tokens[:, 0], axis=1)

    def latest_symbols(self, obs: FloatArray) -> tuple[IntArray, BoolArray]:
        """(4,) the latest symbol of the observer, its partner and the two
        opponents, and whether there is one."""
        latest = obs[self.symbols].reshape(2 * MAX_TEAMS, self.env.comm_dim)
        return jnp.argmax(latest, axis=1), latest.sum(axis=1) > 0


def make_kemps_heuristic(env: Kemps, keyed: bool, eavesdrop: bool) -> Policy:
    if keyed and env.num_pregame_steps == 0:
        raise ValueError("keyed=True needs a pre-game step to draw the key in")
    if eavesdrop and (env.num_teams == 1 or env.comm_dim <= SYMBOL_FOUR):
        raise ValueError("eavesdrop=True needs an opposing team and its symbols")
    layout = ObsLayout(env)
    signals = env.call_about == "partner" and env.comm_dim > SYMBOL_FOUR

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        held, _ = layout.groups(obs, layout.hand)
        _, held_of_center = layout.groups(obs, layout.center)
        has_four = held[0] == HAND_SIZE

        # Change of the hand's value for swap (i, j): one card more of centre
        # group j's rank, one card fewer of hand group i's.
        change = ((2 * held_of_center + 1)[None, :] - (2 * held - 1)[:, None]).reshape(-1)
        change = jnp.where(avail[: env.num_swaps], change, -1)
        best = jnp.argmax(change)
        action = jnp.where(change[best] > 0, best, env.action_pass)

        symbol = jnp.int32(0)
        if signals or eavesdrop:
            latest, present = layout.latest_symbols(obs)
        if eavesdrop:
            said_four = present[2:] & (latest[2:] == SYMBOL_FOUR)
            action = jnp.where(said_four.any(), env.action_stop, action)
        if env.call_about == "self":
            action = jnp.where(has_four, env.action_kemps, action)
        elif signals:
            keys = layout.first_tokens(obs) if keyed else jnp.zeros(2, dtype=jnp.int32)
            partner_code = (latest[1] - keys[1]) % env.comm_dim
            action = jnp.where(present[1] & (partner_code == 1), env.action_kemps, action)
            symbol = (has_four + keys[0]) % env.comm_dim

        step_type = layout.step_type_of(obs)
        token = jax.random.randint(rng, (), 0, env.pregame_vocab)
        action = jnp.where(step_type == GAME, action, env.signal_offset + symbol)
        action = jnp.where(step_type == PREGAME, env.pregame_offset + token, action)
        return action.astype(jnp.int32)

    return policy
