"""Kemps metrics (bluffjax-metrics.md, Kemps).

The rules they rely on (bluffjax/environments/kemps/kemps.py, rules.md): n =
2k players form k teams of two partners sitting opposite each other (team t is
the seats {t, t + k}; seat i's partner is seat i + k mod n). There are no
turns: at every step every player acts. A hand opens with num_pregame_steps
pre-game steps (every player sends a token only its partner sees), then
signal steps and game steps alternate, starting with a signal step
(Kemps.step_type). At a signal step every player emits a public signal
(action signal_offset + s, s in 0..comm_dim-1); at a game step every player
plays a game action (action < num_game_actions): the swaps, NOOP, KEMPS
(claims that the caller's partner holds four of a kind) and STOP KEMPS d for
d = 1..k-1 (claims that a player of the team of seat caller + d, i.e. seat
caller + d or caller + d + k, holds four of a kind; never the caller's own
team, and with two teams always the other one). Anybody may declare at any
game step. A declaration ends the hand at once and is judged on the hands at
the start of the step (that step's swaps don't happen). When several players
declare in the same step only one declaration counts: the first declarer's in
the step's player order, a uniformly random permutation that the env draws
from the key of env.step and doesn't return (see step_order). A hand also
ends without a call when everybody plays NOOP at a game step and the stock
can't refill the centre (a real deal, absorbing) or when it is truncated at
max_game_steps game steps (done, not absorbing). Here a hand ends with a call
exactly when somebody declared in its last step.

"Holds four of a kind" is always about the hands at the start of a game step:
a player holds four of a kind at game step g if its hand at the start of game
step g has four cards of one rank, and a team holds four of a kind if either
partner does. A call is correct as the env judges it: KEMPS if the caller's
partner holds four of a kind, STOP KEMPS if a player of the accused team does.

Metrics, each credited per player (counts of shape (num_agents,), and
(num_agents, comm_dim, 2) and (num_agents, pregame_vocab) for the tables):

kemps_precision: share of KEMPS calls that are correct. Every KEMPS action is
    a call, also one that loses the race to a simultaneous declaration (it is
    the caller's decision and is judged the same way). Credited to the
    caller; n_kemps_calls counts the calls.
stop_precision: share of STOP KEMPS calls that are correct, every STOP KEMPS
    action counted as for KEMPS. Credited to the caller; n_stop_calls.
interception_rate: over the (hand, team T) such that T holds four of a kind
    at the start of some game step of the hand, the share in which the hand
    ends with a correct STOP KEMPS against T (the declaration that counts
    accuses T and is correct). Credited, at the hand's last step, to every
    player of the other teams; n_opponent_quad_hands counts the (hand, T,
    player outside T) triples.
quad_call_rate: over the same (hand, team T), the share in which the hand
    ends with T's own correct KEMPS (the declaration that counts is a correct
    KEMPS by a player of T). Credited to both players of T;
    n_own_quad_hands counts the (hand, T, player of T) triples.
signal_mi: mutual information, in bits, between a player's signal and
    whether it holds four of a kind (its hand at that signal step, the same
    as at the game step that follows), from the joint counts of (signal,
    holds four of a kind) over the credited players' signal steps. Credited
    to the signalling player. n_signals counts the signals and
    n_signal_{s}_quad_{q} the cells of the table (q = 1: holds four of a
    kind), so that the MI of any sum of tables can be recomputed with
    mutual_information_bits. It is the plug-in estimate: with a signal
    independent of the hand its expectation is about
    (comm_dim - 1) / (2 ln 2 n_signals) bits, not 0. The signals are public,
    so this is what an eavesdropper who reads the signal alone can learn: a
    signal keyed on the pair's pre-game tokens has signal_mi near 0 even when
    the partner decodes it perfectly. (The information given the key,
    I(signal; four of a kind | the pair's tokens), would need a table over
    pregame_vocab ** (2 num_pregame_steps) keys per player and many times
    that many samples, so it is not computed; quad_call_rate,
    interception_rate and kemps_latency measure what the partners and the
    opponents make of the signals.)
pregame_entropy: entropy, in bits, of the pre-game tokens (all positions
    pooled) of the credited players, at most log2(pregame_vocab). The
    opponents never see them, so a pair's secret can be no larger than what
    the tokens carry: a constant token (0 bits) leaves no key to sign with.
    Credited to the sender; n_pregame_tokens counts the tokens and
    n_pregame_token_{m} the counts of token m. Plug-in estimate (biased low
    by about (pregame_vocab - 1) / (2 ln 2 n_pregame_tokens) bits).
kemps_latency: over the hands that end with a correct KEMPS (the declaration
    that counts), the number of game steps from the first game step of the
    hand at which the caller's partner held four of a kind to the call (0:
    called at the first game step it held them). Credited to the caller;
    n_quads_called counts the hands.
A hand truncated at the horizon or ended by a real deal ends without a call:
its (hand, team) pairs count only in the denominators of interception_rate
and quad_call_rate.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from bluffjax.environments.kemps.kemps import GAME, PREGAME, SIGNAL
from bluffjax.metrics.base import Counts, GameMetrics, credit, rate
from bluffjax.utils.typing import (
    Array,
    BoolArray,
    FloatArray,
    IntArray,
    PRNGKeyArray,
)


def step_order(env, rng: PRNGKeyArray) -> IntArray:
    """(num_agents,) the player order of env.step(rng, state, action), first
    to act first: who swaps first and whose declaration counts.

    Kemps doesn't return it: ParallelEnv.step splits rng into
    (rng_step, rng_reset) and Kemps.step_env draws the order as
    jax.random.permutation(rng_step, num_agents). (For env.step_env(rng, ...)
    without the auto-reset the order is jax.random.permutation(rng, n).)
    Callers pass it to Metrics.step as info["order"].
    """
    rng_step, _ = jax.random.split(rng)
    return jax.random.permutation(rng_step, env.num_agents)


def holds_four(env, state) -> BoolArray:
    """(num_agents,) whether each player's hand has four cards of one rank."""
    return (state.agent_hand_counts >= 4).any(axis=-1)


def mutual_information_bits(table: FloatArray) -> FloatArray:
    """Plug-in mutual information, in bits, of the joint counts table[x, y];
    NaN for an empty table."""
    table = jnp.asarray(table, jnp.float32)
    total = table.sum()
    p = table / jnp.where(total > 0, total, 1.0)
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    positive = p > 0
    ratio = jnp.where(positive, p, 1.0) / jnp.where(positive, px * py, 1.0)
    mi = jnp.where(positive, p * jnp.log2(ratio), 0.0).sum()
    return jnp.where(total > 0, mi, jnp.nan)


def entropy_bits(counts: FloatArray) -> FloatArray:
    """Plug-in entropy, in bits, of the counts; NaN if they are all zero."""
    counts = jnp.asarray(counts, jnp.float32)
    total = counts.sum()
    p = counts / jnp.where(total > 0, total, 1.0)
    h = -jnp.where(p > 0, p * jnp.log2(jnp.where(p > 0, p, 1.0)), 0.0).sum()
    return jnp.where(total > 0, h, jnp.nan)


class KempsCarry(NamedTuple):
    # (num_teams,) the team held four of a kind at the start of some game
    # step of this hand so far
    team_had_four: BoolArray
    # (num_agents,) first game step (Kemps.game_step_index) of this hand at
    # which the player held four of a kind, -1 if it hasn't yet
    first_four: IntArray


class Metrics(GameMetrics):
    rate_names = (
        "kemps_precision",
        "stop_precision",
        "interception_rate",
        "quad_call_rate",
        "signal_mi",
        "pregame_entropy",
        "kemps_latency",
    )
    needs_probs = False

    def init_carry(self) -> KempsCarry:
        return KempsCarry(
            team_had_four=jnp.zeros(self.env.num_teams, dtype=bool),
            first_four=jnp.full(self.num_agents, -1, dtype=jnp.int32),
        )

    def step(
        self,
        carry: KempsCarry,
        state,
        action: Array,
        next_state,
        reward: FloatArray,
        done: BoolArray,
        info: dict,
        probs: FloatArray | None = None,
    ) -> tuple[KempsCarry, Counts]:
        """info must hold "order", the step's player order (step_order)."""
        if "order" not in info:
            raise KeyError(
                "Kemps metrics need info['order'], the player order of the step, "
                "which env.step doesn't return: pass "
                "dict(info, order=bluffjax.metrics.kemps.step_order(env, rng)) "
                "with rng the key given to env.step"
            )
        env = self.env
        n, k = self.num_agents, env.num_teams
        seats = jnp.arange(n)
        team = env._team_id(seats)
        partner = env._partner_idx(seats)
        step_type = env.step_type(state.timestep)
        is_game = step_type == GAME
        # As the env reads the action: out-of-range actions are NOOP / no token.
        game_action = jnp.where(
            is_game & (action >= 0) & (action < env.num_game_actions),
            action,
            env.action_noop,
        )
        signal = action - env.signal_offset
        is_signal = (step_type == SIGNAL) & (signal >= 0) & (signal < env.comm_dim)
        token = action - env.pregame_offset
        is_token = (step_type == PREGAME) & (token >= 0) & (token < env.pregame_vocab)

        has_four = holds_four(env, state)
        team_has_four = has_four[:k] | has_four[k:]

        # Every declaration, judged on the hands at the start of the step.
        is_kemps = game_action == env.action_kemps
        is_stop = game_action > env.action_kemps
        accused = env._team_id(seats + game_action - env.action_kemps)  # STOP only
        kemps_right = is_kemps & has_four[partner]
        stop_right = is_stop & team_has_four[accused]

        # The declaration that counts and ends the hand: the first declarer
        # in the step's order, as in Kemps._declaration_rewards.
        order = info["order"]
        is_declare = is_kemps | is_stop
        caller = order[jnp.argmax(is_declare[order])]
        called = done & is_declare.any()
        ends_kemps_right = called & kemps_right[caller]
        ends_stop_right = called & stop_right[caller]

        game_step = env.game_step_index(state.timestep)
        team_had_four = carry.team_had_four | (is_game & team_has_four)
        first_four = jnp.where(
            (carry.first_four < 0) & has_four & is_game, game_step, carry.first_four
        )
        latency = game_step - first_four[partner[caller]]

        own_had_four = team_had_four[team]
        signal_one_hot = is_signal[:, None] * jax.nn.one_hot(
            signal, env.comm_dim, dtype=jnp.float32
        )
        quad_one_hot = jax.nn.one_hot(has_four.astype(jnp.int32), 2, dtype=jnp.float32)
        signal_quad = signal_one_hot[:, :, None] * quad_one_hot[:, None, :]
        counts = {
            "kemps_calls": is_kemps.astype(jnp.float32),
            "kemps_right": kemps_right.astype(jnp.float32),
            "stop_calls": is_stop.astype(jnp.float32),
            "stop_right": stop_right.astype(jnp.float32),
            # teams other than the player's that held four of a kind this hand
            "opponent_quad_hands": jnp.where(
                done, team_had_four.sum() - own_had_four, 0
            ).astype(jnp.float32),
            "intercepted": (ends_stop_right & (team != accused[caller])).astype(
                jnp.float32
            ),
            "own_quad_hands": (done & own_had_four).astype(jnp.float32),
            "quad_called": (ends_kemps_right & (team == team[caller])).astype(
                jnp.float32
            ),
            "signal_quad": signal_quad,
            "pregame_tokens": is_token[:, None]
            * jax.nn.one_hot(token, env.pregame_vocab, dtype=jnp.float32),
            "latency_sum": credit(n, caller, jnp.where(ends_kemps_right, latency, 0)),
            "quads_called": credit(n, caller, ends_kemps_right),
        }
        carry = KempsCarry(
            team_had_four=jnp.where(done, False, team_had_four),
            first_four=jnp.where(done, -1, first_four),
        )
        return carry, counts

    def summarize(self, totals: Counts) -> dict[str, FloatArray]:
        table = totals["signal_quad"]
        tokens = totals["pregame_tokens"]
        out = {
            "kemps_precision": rate(totals["kemps_right"], totals["kemps_calls"]),
            "n_kemps_calls": totals["kemps_calls"],
            "stop_precision": rate(totals["stop_right"], totals["stop_calls"]),
            "n_stop_calls": totals["stop_calls"],
            "interception_rate": rate(
                totals["intercepted"], totals["opponent_quad_hands"]
            ),
            "n_opponent_quad_hands": totals["opponent_quad_hands"],
            "quad_call_rate": rate(totals["quad_called"], totals["own_quad_hands"]),
            "n_own_quad_hands": totals["own_quad_hands"],
            "signal_mi": mutual_information_bits(table),
            "n_signals": table.sum(),
            "pregame_entropy": entropy_bits(tokens),
            "n_pregame_tokens": tokens.sum(),
            "kemps_latency": rate(totals["latency_sum"], totals["quads_called"]),
            "n_quads_called": totals["quads_called"],
        }
        for s in range(self.env.comm_dim):
            for q in range(2):
                out[f"n_signal_{s}_quad_{q}"] = table[s, q]
        for m in range(self.env.pregame_vocab):
            out[f"n_pregame_token_{m}"] = tokens[m]
        return out
