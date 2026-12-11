"""Scripted Kemps players that signal with or without a secret key.

make_kemps_heuristic(env, keyed, eavesdrop) returns a pure function
`policy(rng, obs, avail) -> action` of one player's observation row and
legal-action mask (vmap it over the players), the interface of every
scripted policy. It reads only the observation, whose layout is
Kemps.obs_from_state's, and never the environment state; the mask is not
needed, as every action it picks is legal (a swap only of a rank in hand for
a rank in the centre; tested in tests/test_kemps_heuristic.py).

The player's hand state is one bit, code = 1 if it holds four of a kind.
- Pre-game step: a uniformly random token (the only use of rng besides
  tie-breaks).
- Signal step: the signal (code + key) mod comm_dim with keyed=True, the
  signal code with keyed=False (the fixed public convention).
- Game step, in this order of preference:
    KEMPS if the partner's latest signal, decoded with the team's convention,
        says it holds four of a kind;
    with eavesdrop=True, STOP KEMPS against the team of the first opponent
        (nearest seat after the player) whose latest signal, read with the
        fixed convention (the only one readable without the key), says it
        holds four of a kind;
    NOOP if the player holds four of a kind;
    else collect the rank r with the most cards in hand (ties broken towards
        a rank in the centre, then at random): if the centre has a card of r,
        swap a card of the rank with the fewest cards in hand (other than r)
        for it; else NOOP.

The key of a signal is known to both partners and to nobody else. It is a
pseudo-random function (jax.random.fold_in) of the sender's pre-game tokens,
then the receiver's, then the centre cards. The pair's tokens are its secret;
the centre makes the key change whenever a card moves (every swap or sweep),
so that a change of hand never shows as a change of signal under a fixed
key. A signal step and the game step after it see the same centre, so the
partner decodes the latest signal with the key it was sent with.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from bluffjax.environments.kemps.kemps import GAME, NUM_STEP_TYPES, PREGAME, SIGNAL, Kemps
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


class ObsLayout:
    """Slices of a Kemps observation row (Kemps.obs_from_state)."""

    def __init__(self, env: Kemps) -> None:
        d = env.deck_size
        self.env = env
        self.hand = slice(0, d)
        self.center = slice(d, 2 * d)
        self.step_type = slice(2 * d, 2 * d + NUM_STEP_TYPES)
        start = 2 * d + NUM_STEP_TYPES
        self.pregame = slice(start, start + 2 * env.num_pregame_steps * env.pregame_vocab)
        self.signals = slice(self.pregame.stop, env.obs_dim)

    def pair_tokens(self, obs: FloatArray) -> IntArray:
        """(2, num_pregame_steps) the pair's pre-game tokens, row 0 own, row 1
        the partner's."""
        env = self.env
        one_hot = obs[self.pregame].reshape(2, env.num_pregame_steps, env.pregame_vocab)
        return jnp.argmax(one_hot, axis=-1)

    def latest_signals(self, obs: FloatArray) -> tuple[IntArray, BoolArray]:
        """(num_agents,) every player's latest signal, relative seats (row j
        the player j seats after the observer), and whether it has one."""
        env = self.env
        one_hot = obs[self.signals].reshape(env.num_agents, env.signal_history, env.comm_dim)
        latest = one_hot[:, 0]
        return jnp.argmax(latest, axis=-1), latest.sum(axis=-1) > 0


def signal_key(
    env: Kemps, sender_tokens: IntArray, receiver_tokens: IntArray, center: FloatArray
) -> IntArray:
    """The key in 0..comm_dim-1 of a signal from `sender` to its partner
    `receiver` sent with the centre `center` (binary, (deck_size,))."""
    key = jax.random.PRNGKey(0)
    for token in jnp.concatenate([sender_tokens, receiver_tokens]):
        key = jax.random.fold_in(key, token)
    for card in jnp.nonzero(center, size=env.num_center)[0]:
        key = jax.random.fold_in(key, card)
    return jax.random.randint(key, (), 0, env.comm_dim)


def make_kemps_heuristic(env: Kemps, keyed: bool, eavesdrop: bool) -> Policy:
    layout = ObsLayout(env)
    n, k, R, S = env.num_agents, env.num_teams, env.num_ranks, env.num_suits

    def policy(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        rng_token, rng_tie = jax.random.split(rng)
        hand_counts = obs[layout.hand].reshape(R, S).sum(axis=-1)
        center_counts = obs[layout.center].reshape(R, S).sum(axis=-1)
        center = obs[layout.center]
        step_type = jnp.argmax(obs[layout.step_type])
        tokens = layout.pair_tokens(obs)
        signals, has_signal = layout.latest_signals(obs)
        code = (hand_counts >= 4).any().astype(jnp.int32)

        # Pre-game: a random token.
        token = env.pregame_offset + jax.random.randint(rng_token, (), 0, env.pregame_vocab)

        # Signal: own hand state, keyed for the partner.
        own_key = signal_key(env, tokens[0], tokens[1], center) if keyed else 0
        signal = env.signal_offset + (code + own_key) % env.comm_dim

        # Game: decode the partner, read the opponents with the fixed convention.
        partner_key = signal_key(env, tokens[1], tokens[0], center) if keyed else 0
        partner_four = has_signal[k] & ((signals[k] - partner_key) % env.comm_dim == 1)
        rel = jnp.arange(n)
        is_opponent = rel % k != 0
        opp_four = is_opponent & has_signal & (signals == 1)
        accused = jnp.argmax(opp_four)  # nearest such opponent
        stop = env.action_kemps + accused % k

        score = hand_counts + 0.5 * (center_counts > 0)
        score = score + 1e-3 * jax.random.uniform(rng_tie, (R,))
        target = jnp.argmax(score)
        others = jnp.where((hand_counts > 0) & (jnp.arange(R) != target), hand_counts, R * S)
        lose = jnp.argmin(others)
        can_swap = (center_counts[target] > 0) & (others[lose] < R * S)
        collect = jnp.where(can_swap & (code == 0), lose * R + target, env.action_noop)
        game = jnp.where(
            partner_four,
            env.action_kemps,
            jnp.where(eavesdrop & opp_four.any(), stop, collect),
        )

        action = jnp.select(
            [step_type == PREGAME, step_type == SIGNAL, step_type == GAME],
            [token, signal, game],
        )
        return action.astype(jnp.int32)

    return policy
