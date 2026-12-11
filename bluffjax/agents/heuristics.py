"""Hand-written heuristic bots, ported from the browser demo (docs/index.html).

Every bot is a pure function `policy(rng, obs, avail) -> action` of the acting
player's observation and legal-action mask (plus a PRNG key), so it can be
jitted and vmapped inside a rollout. It never reads the environment state.
Each decision draws one uniform number r, as the demo's bots do with
Math.random(), and compares it against the same thresholds.

For the turn-based games obs and avail are the acting player's observation and
mask, as returned by the env. Goofspiel is simultaneous: obs and avail are one
player's row of the env's (num_agents, ...) arrays; vmap the policy over the
players.

What the demo bots read from the state, and where it comes from here:
- Own cards and the board: the card one-hots at the start of every poker
  observation (Leduc and Kuhn: rank one-hots; 7-Card Stud: own face-down cards
  plus seat 0's face-up cards, community cards included).
- Facing a bet. Kuhn: the opponent's chips one-hot is above our own. Leduc,
  Limit Hold'em: fold (Leduc) or call (Limit) is legal exactly when facing a
  bet. 7-Card Stud: call and fold both legal (at the bring-in's first decision
  fold is illegal, see below). No-Limit Hold'em and 5-Card Draw: the
  observation's highest chips in the pot (dim 53) exceeds our own (dim 52).
  The demo compares this betting round's chips (round_raised); the totals
  differ from it only by chips put in on earlier streets, which every player
  still able to act has matched, so with the env's equal stacks the two
  agree.
- 7-Card Stud bring-in decision (demo: 3rd street with only antes in): the
  only state where fold is illegal; there exactly call and raise are legal.
- 5-Card Draw draw stage: the draw actions (5-36) are legal. A draw action's
  bit j keeps the card at position j of the hand sorted by card id, which is
  the order of the hand one-hot's set bits.
- Goofspiel: the prize card one-hot opens the observation. The demo clips
  the bid it aims at to 0..12; here to the hand's range, for any num_cards.
No demo bot uses anything the observation lacks, so the decisions are the
demo's up to the source of randomness, including the strengths that sit
exactly on a threshold (see _as_compared_in_js).
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.utils.game_utils.poker_utils import _card_rank, _straight_high
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Policy = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]

_CARD_RANKS = _card_rank(jnp.arange(52))  # 2..14, ace high
_RANK_VALUES = jnp.arange(2, 15)
# Every strength the betting policy compares against.
_THRESHOLDS = (0.2, 0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.93)


def _as_compared_in_js(strengths: np.ndarray) -> jnp.ndarray:
    """float32 strengths that compare with the float32 thresholds as the
    demo's float64 strengths compare with its thresholds.

    Several strengths equal a threshold in exact arithmetic, and the demo's
    float64 rounding puts them on either side of it (0.75 * 0.8 =
    0.6000000000000001 > 0.6, while 0.1 + 0.35 + 9 / 60 = 0.6 is not > 0.6);
    a strength off by one float32 ulp keeps the demo's side.
    """
    out = strengths.astype(np.float32)
    for t in _THRESHOLDS:
        t32 = np.float32(t)
        above = strengths > t
        out = np.where(above & (out <= t32), np.nextafter(t32, np.float32(1)), out)
        out = np.where(~above & (out > t32), t32, out)
    return jnp.asarray(out)


def _hand_strength_table() -> jnp.ndarray:
    """The demo's handStrength, in float64 with its order of operations, for
    every (two cards or not, category 0-7, top rank, second rank)."""
    cat = np.arange(8.0)[:, None, None]
    top = np.arange(2.0, 15.0)[None, :, None]
    second = np.arange(2.0, 15.0)[None, None, :]
    high = (top - 2) / 12
    two = np.where(cat > 0, 0.55 + (top - 2) / 30, 0.1 + high * 0.35 + (second - 2) / 60)
    more = np.broadcast_to(cat / 6 + high * 0.15 + 0.05, two.shape)
    return _as_compared_in_js(np.minimum(1, np.stack([more, two])))


_HAND_STRENGTH = _hand_strength_table()  # (2, 8, 13, 13)
# Leduc: [no public card, public card out] x J, Q, K, and a pair of the public card.
_LEDUC_STRENGTH = _as_compared_in_js(
    np.array([[0.25, 0.5, 0.75], [0.25 * 0.8, 0.5 * 0.8, 0.75 * 0.8]])
)
_LEDUC_PAIR = _as_compared_in_js(np.array(0.95))


def hand_strength(cards: FloatArray) -> FloatArray:
    """The demo's rough hand strength in [0, 1] of the cards in a 52-card
    multi-hot (card = 13 * suit + rank index, rank index 0 = ace).

    With three or more cards: made-hand category (pair 1, two pair 2, trips
    3, straight 4, flush 5, full house 6, quads 7; a straight flush counts as
    a flush) / 6 + 0.15 * (top rank - 2) / 12 + 0.05, capped at 1. With two
    cards (Hold'em preflop): a pair is 0.55 + (rank - 2) / 30, otherwise
    0.1 + 0.35 * (top - 2) / 12 + (second - 2) / 60. Values are the demo's
    float64 ones rounded to float32 (see _as_compared_in_js).
    """
    present = cards > 0.5
    num_cards = jnp.sum(present)
    counts = jnp.sum(present[:, None] & (_CARD_RANKS[:, None] == _RANK_VALUES), axis=0)
    group = jnp.sort(counts)[::-1]  # largest rank group first
    flush = jnp.max(jnp.sum(present.reshape(4, 13), axis=1)) >= 5
    straight = _straight_high(counts > 0) > 0
    category = jnp.select(
        [
            group[0] >= 4,
            (group[0] == 3) & (group[1] >= 2),
            flush,
            straight,
            group[0] == 3,
            (group[0] == 2) & (group[1] == 2),
            group[0] == 2,
        ],
        [7, 6, 5, 4, 3, 2, 1],
        0,
    )
    # Ranks of the cards held, highest first (missing cards count as 2, as in
    # the demo's `ranks[1] ?? 2`).
    ranks = jnp.sort(jnp.where(present, _CARD_RANKS, 2))[::-1]
    two_cards = (num_cards <= 2).astype(jnp.int32)
    return _HAND_STRENGTH[two_cards, category, ranks[0] - 2, ranks[1] - 2]


def _betting_policy(
    r: FloatArray,
    strength: FloatArray,
    facing: BoolArray,
    avail: BoolArray,
    action_ids: dict[str, int],
) -> IntArray:
    """The demo's shared poker betting policy (pokerBot).

    action_ids maps the intents fold, call, check, raise, raiseHalf, raisePot
    and allIn to this game's action ids; intents the game lacks are left out.
    Rules are tried in order and the first that fires is taken.
    """

    def ok(intent):
        return avail[action_ids[intent]]

    def first(rules, default):
        rules = [(i, c) for i, c in rules if i in action_ids]
        conds = [ok(i) & c for i, c in rules]
        return jnp.select(conds, [action_ids[i] for i, _ in rules], default)

    s = strength
    call_or_check = jnp.where(ok("call"), action_ids["call"], action_ids["check"])
    check_or_call = jnp.where(ok("check"), action_ids["check"], action_ids["call"])
    facing_rules = [
        ("allIn", (s > 0.93) & (r < 0.5)),
        ("raise", (s > 0.7) & (r < 0.45)),
        ("raisePot", (s > 0.8) & (r < 0.3)),
        ("raiseHalf", (s > 0.65) & (r < 0.4)),
        ("fold", r < jnp.maximum(0.0, 0.55 - s)),
    ]
    open_rules = [
        ("raise", jnp.where(s > 0.6, r < 0.6, r < 0.12)),
        ("raiseHalf", jnp.where(s > 0.55, r < 0.55, r < 0.1)),
        ("raisePot", (s > 0.85) & (r < 0.4)),
    ]
    return jnp.where(
        facing,
        first(facing_rules, call_or_check),
        first(open_rules, check_or_call),
    ).astype(jnp.int32)


# Action ids per betting scheme (the demo's inline Leduc map, LIMIT_MAP and NL_MAP).
_LEDUC_ACTIONS = {"fold": 0, "call": 1, "check": 1, "raise": 2}
_LIMIT_ACTIONS = {"call": 0, "raise": 1, "fold": 2, "check": 3}
_NL_ACTIONS = {"call": 0, "check": 0, "raiseHalf": 1, "raisePot": 2, "allIn": 3, "fold": 4}


def kuhn_poker(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """Kuhn (0 = check / fold, 1 = bet / call). Facing a bet: call with the
    king, with the queen 35% of the time, else fold. Otherwise: bet the king
    70% of the time and bluff the jack 33%, check the queen."""
    r = jax.random.uniform(rng)
    card = jnp.argmax(obs[0:3])
    facing = obs[6] > obs[4]  # opponent has 2 chips in, we have 1
    call = (card == 2) | ((card == 1) & (r < 0.35))
    bet = jnp.where(card == 2, r < 0.7, (card == 0) & (r < 0.33))
    return jnp.where(facing, call, bet).astype(jnp.int32)


def leduc_holdem(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """Leduc: strength 0.95 with a pair of the public card, else 0.25 / 0.5 /
    0.75 for J / Q / K, times 0.8 once the public card is out."""
    r = jax.random.uniform(rng)
    card = jnp.argmax(obs[2:5])
    public_out = jnp.sum(obs[5:8]) > 0
    pair = public_out & (jnp.argmax(obs[5:8]) == card)
    strength = jnp.where(pair, _LEDUC_PAIR, _LEDUC_STRENGTH[public_out.astype(jnp.int32), card])
    facing = avail[0]  # fold is legal only when facing a bet
    return _betting_policy(r, strength, facing, avail, _LEDUC_ACTIONS)


def texas_limit_holdem(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    r = jax.random.uniform(rng)
    facing = avail[0]  # call is legal only when facing a bet
    return _betting_policy(r, hand_strength(obs[:52]), facing, avail, _LIMIT_ACTIONS)


def texas_nolimit_holdem(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    r = jax.random.uniform(rng)
    facing = obs[53] > obs[52]
    return _betting_policy(r, hand_strength(obs[:52]), facing, avail, _NL_ACTIONS)


def five_card_draw(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """5-Card Draw: no-limit betting on hand strength; at the draw keep every
    card that pairs another, or with no pair keep kings and aces."""
    r = jax.random.uniform(rng)
    hand = obs[:52]
    hand_ids = jnp.nonzero(hand > 0.5, size=5)[0]  # ascending card id
    ranks = _CARD_RANKS[hand_ids]
    paired = jnp.sum(ranks[:, None] == ranks, axis=1) >= 2
    keep = jnp.where(jnp.any(paired), paired, ranks >= 13)
    draw = 5 + jnp.sum(keep.astype(jnp.int32) << jnp.arange(5))
    facing = obs[53] > obs[52]
    bet = _betting_policy(r, hand_strength(hand), facing, avail, _NL_ACTIONS)
    return jnp.where(jnp.any(avail[5:]), draw, bet).astype(jnp.int32)


def seven_card_stud(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """7-Card Stud: limit betting on the strength of all own cards. At the
    bring-in's first decision complete 60% of the time with strength above
    0.2 (a pair or better) and 10% otherwise, else post the bring-in."""
    r = jax.random.uniform(rng)
    own = obs[:52] + jnp.sum(obs[52 : 52 + 5 * 52].reshape(5, 52), axis=0)
    strength = hand_strength(own)
    bring_in = avail[0] & ~avail[2]  # the only decision where fold is illegal
    complete = avail[1] & (r < jnp.where(strength > 0.2, 0.6, 0.1))
    facing = avail[0] & avail[2]
    bet = _betting_policy(r, strength, facing, avail, _LIMIT_ACTIONS)
    return jnp.where(bring_in, complete.astype(jnp.int32), bet).astype(jnp.int32)


def goofspiel(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    """Goofspiel: aim at the prize's own card shifted by a uniform -2..+2
    (the demo's round((r - 0.5) * 5)), clipped to the hand's range, and bid
    the closest card still in hand (the lower one on a tie)."""
    num_cards = avail.shape[-1]
    r = jax.random.uniform(rng)
    prize = jnp.argmax(obs[:num_cards])
    shift = jnp.floor((r - 0.5) * 5 + 0.5).astype(jnp.int32)  # Math.round
    want = jnp.clip(prize + shift, 0, num_cards - 1)
    dist = jnp.where(avail, jnp.abs(jnp.arange(num_cards) - want), num_cards)
    return jnp.argmin(dist).astype(jnp.int32)


HEURISTICS: dict[str, Policy] = {
    "kuhn_poker": kuhn_poker,
    "leduc_holdem": leduc_holdem,
    "texas_limit_holdem": texas_limit_holdem,
    "texas_nolimit_holdem": texas_nolimit_holdem,
    "five_card_draw": five_card_draw,
    "seven_card_stud": seven_card_stud,
    "goofspiel": goofspiel,
}


def heuristic_policy(game_name: str) -> Policy:
    """The heuristic bot of a game: fn(rng, obs, avail) -> action (int32)."""
    if game_name not in HEURISTICS:
        raise ValueError(
            f"No heuristic for {game_name}. Available: {sorted(HEURISTICS)}"
        )
    return HEURISTICS[game_name]
