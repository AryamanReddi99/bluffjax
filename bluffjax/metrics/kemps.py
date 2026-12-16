"""Behaviour metrics of Kemps (environments/kemps).

"Four of a kind" below always means: held at the start of a step, the only
time it can be acted on (one formed by the last swap of a hand is not seen).
A team holds four of a kind if either partner does. "The claim" of a KEMPS
call is that the caller (call_about="self") or its partner
(call_about="partner") holds four of a kind; the claim of a STOP KEMPS call
is that an opponent does. When several players declare in one step only the
first in the step's player order counts (the counting call); every call is
judged for the per-decision metrics.

Every count is credited per player, shape (num_agents, ...), so that an
evaluator can keep one team's. Per hand, from the player's team's side:
    win_rate          hands the team won (its right call or the other team's
                      wrong one)
    loss_rate         hands the team lost
    no_score_rate     hands that ended without a call
    kemps_win_rate    hands won by the team's own right KEMPS
    stop_win_rate     hands won by the team's own right STOP KEMPS
    wrong_call_rate   hands lost by the team's own wrong call
    four_rate         hands in which the team held four of a kind
    four_called_rate  hands won by the team's own right KEMPS / hands in
                      which it held four of a kind
    four_caught_rate  hands lost to a right STOP KEMPS / hands in which the
                      team held four of a kind
    game_steps        game steps per hand
Per decision at a game step:
    kemps_precision   KEMPS calls whose claim is true / KEMPS calls
    kemps_rate_true   KEMPS calls / decisions at which the claim is true
    kemps_rate_false  KEMPS calls / decisions at which the claim is false
    stop_precision    STOP KEMPS calls whose claim is true / STOP KEMPS calls
    stop_rate_true    STOP KEMPS calls / decisions at which an opponent holds
                      four of a kind
    stop_rate_false   STOP KEMPS calls / decisions at which none does
    pass_rate         passes / decisions
    four_break_rate   swaps / decisions of a player holding four of a kind
Per first four of a kind of a player in a hand:
    four_latency      game steps played before it
Per symbol (only with a signal channel):
    signal_mi         mutual information, in bits, of the symbol and whether
                      its sender holds four of a kind: what somebody who
                      reads the symbol alone learns. A symbol keyed on the
                      pair's pre-game tokens has signal_mi near 0 even when
                      the partner decodes it exactly; four_called_rate and
                      four_caught_rate measure what the partner and the
                      opponents make of the symbols.
    signal_info_share signal_mi / the entropy of whether the sender holds
                      four of a kind: 1 if the symbol tells it exactly, 0 if
                      the symbol says nothing about it
    signal_entropy    entropy of the symbol, in bits
Per pre-game token (only with pre-game steps):
    pregame_entropy   entropy, in bits, of the tokens (all positions pooled),
                      at most log2(pregame_vocab). A constant token (0 bits)
                      leaves a pair no secret to key its symbols on.
The stop_ metrics, kemps_win_rate, stop_win_rate and four_caught_rate are
only reported with two teams. summarize() also returns the counts behind the
rates (n_...), among them n_signal_{s}_four_{f}: the symbols s from a sender
holding (f = 1) or not holding (f = 0) four of a kind.

step() needs info["order"], the step's player order (Kemps.step_order of the
key given to env.step).
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from bluffjax.environments.kemps.kemps import GAME, HAND_SIZE, PREGAME, SIGNAL, Kemps
from bluffjax.metrics.base import Counts, GameMetrics, rate
from bluffjax.utils.typing import Array, BoolArray, FloatArray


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


HAND_RATES = (
    "win_rate",
    "loss_rate",
    "no_score_rate",
    "wrong_call_rate",
    "four_rate",
    "four_called_rate",
    "game_steps",
    "kemps_precision",
    "kemps_rate_true",
    "kemps_rate_false",
    "pass_rate",
    "four_break_rate",
    "four_latency",
)
TEAM_RATES = (
    "kemps_win_rate",
    "stop_win_rate",
    "four_caught_rate",
    "stop_precision",
    "stop_rate_true",
    "stop_rate_false",
)
SIGNAL_RATES = ("signal_mi", "signal_info_share", "signal_entropy")


class KempsCarry(NamedTuple):
    # (num_agents,) the player held four of a kind at the start of a step of this hand
    had_four: BoolArray


class Metrics(GameMetrics):
    needs_probs = False

    def __init__(self, env: Kemps) -> None:
        super().__init__(env)
        self.rate_names = (
            HAND_RATES
            + (TEAM_RATES if env.num_teams > 1 else ())
            + (SIGNAL_RATES if env.comm_dim > 0 else ())
            + (("pregame_entropy",) if env.num_pregame_steps > 0 else ())
        )

    def init_carry(self) -> KempsCarry:
        return KempsCarry(had_four=jnp.zeros(self.num_agents, dtype=bool))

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
        env = self.env
        n = self.num_agents
        step_type = jnp.broadcast_to(env.step_type(state.timestep), (n,))
        is_game = step_type == GAME
        # As the env reads the action: out of range is a pass / no symbol / no token.
        legal = (action >= 0) & (action < env.signal_offset)
        if env.num_teams == 1:
            legal = legal & (action != env.action_stop)
        game_action = jnp.where(is_game & legal, action, env.action_pass)
        symbol = action - env.signal_offset
        is_symbol = (step_type == SIGNAL) & (symbol >= 0) & (symbol < env.comm_dim)
        token = action - env.pregame_offset
        is_token = (step_type == PREGAME) & (token >= 0) & (token < env.pregame_vocab)

        has_four = (state.hand_counts >= HAND_SIZE).any(axis=1)
        opponent_four = (has_four[None, :] & (env.team[None, :] != env.team[:, None])).any(axis=1)
        kemps_claim = has_four if env.call_about == "self" else has_four[env.partner]
        is_kemps = game_action == env.action_kemps
        is_stop = game_action == env.action_stop
        had_four = carry.had_four | has_four
        team_had_four = had_four | had_four[env.partner]
        first_four = has_four & ~carry.had_four

        # The counting call: the first declarer's in the step's player order.
        order = info["order"]
        is_call = is_kemps | is_stop
        caller = order[jnp.argmax(is_call[order])]
        own_call = is_call.any() & (env.team == env.team[caller])
        counting_kemps = game_action[caller] == env.action_kemps
        ended = jnp.broadcast_to(done, (n,))

        counts = {
            "hands": ended,
            "wins": ended & (reward > 0),
            "losses": ended & (reward < 0),
            "kemps_wins": own_call & counting_kemps & (reward > 0),
            "stop_wins": own_call & ~counting_kemps & (reward > 0),
            "wrong_calls": own_call & (reward < 0),
            "caught": is_call.any() & ~own_call & ~counting_kemps & (reward < 0),
            "four_hands": ended & team_had_four,
            "game_steps": is_game,
            "kemps_calls": is_kemps,
            "kemps_true": is_kemps & kemps_claim,
            "kemps_false": is_kemps & ~kemps_claim,
            "kemps_true_steps": is_game & kemps_claim,
            "kemps_false_steps": is_game & ~kemps_claim,
            "stop_calls": is_stop,
            "stop_true": is_stop & opponent_four,
            "stop_false": is_stop & ~opponent_four,
            "stop_true_steps": is_game & opponent_four,
            "stop_false_steps": is_game & ~opponent_four,
            "passes": is_game & (game_action == env.action_pass),
            "four_steps": is_game & has_four,
            "four_breaks": (game_action < env.num_swaps) & has_four,
            "fours": first_four,
            "four_latency_sum": first_four * env.game_step_index(state.timestep),
        }
        counts = {name: value.astype(jnp.float32) for name, value in counts.items()}
        counts["signal_four"] = (
            is_symbol[:, None, None]
            * jax.nn.one_hot(symbol, env.comm_dim, dtype=jnp.float32)[:, :, None]
            * jax.nn.one_hot(has_four.astype(jnp.int32), 2, dtype=jnp.float32)[:, None, :]
        )
        counts["tokens"] = is_token[:, None] * jax.nn.one_hot(
            token, env.pregame_vocab, dtype=jnp.float32
        )
        return KempsCarry(had_four=jnp.where(done, False, had_four)), counts

    def summarize(self, totals: Counts) -> dict[str, FloatArray]:
        env = self.env
        hands = totals["hands"]
        out = {
            "win_rate": rate(totals["wins"], hands),
            "loss_rate": rate(totals["losses"], hands),
            "no_score_rate": rate(hands - totals["wins"] - totals["losses"], hands),
            "wrong_call_rate": rate(totals["wrong_calls"], hands),
            "four_rate": rate(totals["four_hands"], hands),
            "four_called_rate": rate(totals["kemps_wins"], totals["four_hands"]),
            "game_steps": rate(totals["game_steps"], hands),
            "n_player_hands": hands,
            "kemps_precision": rate(totals["kemps_true"], totals["kemps_calls"]),
            "n_kemps_calls": totals["kemps_calls"],
            "kemps_rate_true": rate(totals["kemps_true"], totals["kemps_true_steps"]),
            "n_kemps_true_steps": totals["kemps_true_steps"],
            "kemps_rate_false": rate(totals["kemps_false"], totals["kemps_false_steps"]),
            "pass_rate": rate(totals["passes"], totals["game_steps"]),
            "four_break_rate": rate(totals["four_breaks"], totals["four_steps"]),
            "n_four_steps": totals["four_steps"],
            "four_latency": rate(totals["four_latency_sum"], totals["fours"]),
            "n_fours": totals["fours"],
        }
        if env.num_teams > 1:
            out["kemps_win_rate"] = rate(totals["kemps_wins"], hands)
            out["stop_win_rate"] = rate(totals["stop_wins"], hands)
            out["four_caught_rate"] = rate(totals["caught"], totals["four_hands"])
            out["stop_precision"] = rate(totals["stop_true"], totals["stop_calls"])
            out["n_stop_calls"] = totals["stop_calls"]
            out["stop_rate_true"] = rate(totals["stop_true"], totals["stop_true_steps"])
            out["stop_rate_false"] = rate(totals["stop_false"], totals["stop_false_steps"])
        if env.comm_dim > 0:
            table = totals["signal_four"]
            mi = mutual_information_bits(table)
            out["signal_mi"] = mi
            out["signal_info_share"] = rate(mi, entropy_bits(table.sum(axis=0)))
            out["signal_entropy"] = entropy_bits(table.sum(axis=1))
            out["n_signals"] = table.sum()
            for symbol in range(env.comm_dim):
                for four in range(2):
                    out[f"n_signal_{symbol}_four_{four}"] = table[symbol, four]
        if env.num_pregame_steps > 0:
            out["pregame_entropy"] = entropy_bits(totals["tokens"])
            out["n_pregame_tokens"] = totals["tokens"].sum()
        return out
