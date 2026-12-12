"""
Exact head-to-head expectations in the games small enough to enumerate:
Kuhn Poker, Leduc Hold'em and two-player Goofspiel with at most
goofspiel_exploitability.MAX_CARDS cards. evaluate.py reports them next to
the sampled values, as a check on the sampler.

A policy is its table over every information state (policy_table): rows
ExactGame.obs (the env's observation there) and ExactGame.legal, from the
policy's probs, or for a policy without one (the Heuristic) estimated from
`draws` sampled actions per state. The value of a pair is the expectation of
a mirrored deal's mean: A's expected outcome per game, averaged over A's two
seats (with the env's random first player, over the two positions):
    Kuhn, Leduc   return (chips) and the win, loss and draw probabilities,
                  summed over the terminal histories of the game tree (chance
                  probability x both players' action probabilities, as
                  leduc_exploitability.expected_returns_from_policy_arrays)
    Goofspiel     return (points) only, by goofspiel_exploitability's
                  backward pass over the decision states:
                  (V(A, B) - V(B, A)) / 2, V the first seat's expected return
"""

import itertools
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.examples.head_to_head.participants import Policy
from bluffjax.utils.game_utils import goofspiel_exploitability as GE
from bluffjax.utils.game_utils import kuhn_exploitability as KE
from bluffjax.utils.game_utils import leduc_exploitability as LE

# Heuristic tables: draws per state, at most this many actions in all
MAX_TABLE_ACTIONS = 2**28
MAX_TABLE_DRAWS = 2**16
MIN_TABLE_DRAWS = 2**10


class ExactGame(NamedTuple):
    obs: np.ndarray  # (S, obs_dim) the observation at every information state
    legal: np.ndarray  # (S, num_actions) its legal actions
    # tables (N, S, num_actions) -> {metric: (N, N)}, [a, b] A = table a
    outcomes: Callable[[np.ndarray], dict[str, np.ndarray]]


def exact_game(env_id: str, env) -> ExactGame | None:
    """The exact evaluation of the game (bluffjax.make id env_id), or None
    if it has none."""
    if env_id == "kuhn_poker":
        legal = np.ones((len(KE.INFOSETS), 2), dtype=bool)
        return ExactGame(KE.INFOSET_OBS, legal, _tree_outcomes(_kuhn_terminals()))
    if env_id == "leduc_holdem":
        obs, legal = LE._infoset_inputs(LE._INFOSET_LIST)
        return ExactGame(obs, legal, _tree_outcomes(LE._terminal_histories()))
    if env_id == "goofspiel" and env.num_agents == 2 and env.deck_size <= GE.MAX_CARDS:
        tables = GE.device_tables(GE.build_tables(env.deck_size))
        return ExactGame(
            np.asarray(tables.obs), np.asarray(tables.legal), _goofspiel_outcomes(tables)
        )
    return None


def table_draws(num_states: int) -> int:
    """Sampled actions per state of an estimated table (a power of 2)."""
    draws = 2 ** int(np.log2(max(MAX_TABLE_ACTIONS // num_states, 1)))
    return int(np.clip(draws, MIN_TABLE_DRAWS, MAX_TABLE_DRAWS))


def policy_table(game: ExactGame, policy: Policy, key, draws: int) -> np.ndarray:
    """(S, num_actions) float64 action probabilities of the policy at every
    state: policy.probs, or the frequencies of `draws` actions sampled with
    policy.act when it has no probs."""
    obs, legal = jnp.asarray(game.obs), jnp.asarray(game.legal)
    if policy.probs is not None:
        table = jax.jit(policy.probs)(policy.params, obs, legal)
    else:
        num_actions = legal.shape[-1]

        def row(x):
            o, m, k = x
            keys = jax.random.split(k, draws)
            actions = jax.vmap(lambda kk: policy.act(policy.params, o, m, kk))(keys)
            return jnp.bincount(actions, length=num_actions) / draws

        keys = jax.random.split(key, obs.shape[0])
        table = jax.jit(lambda o, m, k: jax.lax.map(row, (o, m, k), batch_size=64))(
            obs, legal, keys
        )
    table = np.asarray(table, dtype=np.float64)
    illegal = np.where(game.legal, 0.0, table).sum(-1).max()
    if illegal > 1e-6 or np.abs(table.sum(-1) - 1.0).max() > 1e-5:
        raise ValueError(f"not a policy over the legal actions (illegal mass {illegal:.1e})")
    return table


# =============================================================================
# Kuhn, Leduc: terminal histories
# =============================================================================


def _kuhn_terminals() -> dict[str, np.ndarray]:
    """Every terminal history of Kuhn (deal and actions) in the format of
    leduc_exploitability._terminal_histories, rows in KE.INFOSETS order
    (player 0 acts first)."""
    index = {k: i for i, k in enumerate(KE.INFOSETS)}
    deals = list(itertools.permutations(range(3), 2))
    histories = []
    for hands in deals:
        stack = [()]
        while stack:
            hist = stack.pop()
            if KE.is_terminal(hist):
                histories.append((1.0 / len(deals), KE.get_returns(hands, hist), hands, hist))
                continue
            for a in KE.get_legal_actions(hist):
                stack.append(hist + (a,))
    depth = max(len(h) for *_, h in histories)
    shape = (len(histories), depth)
    out = {
        "chance": np.array([p for p, *_ in histories], dtype=np.float64),
        "returns": np.array([r for _, r, *_ in histories], dtype=np.float64),
        "row": np.zeros(shape, dtype=np.int64),
        "action": np.zeros(shape, dtype=np.int64),
        "player": np.full(shape, -1, dtype=np.int64),
    }
    for z, (_, _, hands, hist) in enumerate(histories):
        for d, a in enumerate(hist):
            player = KE.get_current_player(hist[:d])
            out["row"][z, d] = index[KE.infoset_key(hands[player], hist[:d])]
            out["action"][z, d] = a
            out["player"][z, d] = player
    return out


def _tree_outcomes(h: dict[str, np.ndarray]) -> Callable:
    """outcomes() of a game given by its terminal histories h (chance,
    returns (Z, 2), and per decision row, action, player; player 0 acts
    first)."""

    def outcomes(tables: np.ndarray) -> dict[str, np.ndarray]:
        probs = np.asarray(tables, dtype=np.float64)[:, h["row"], h["action"]]  # (N, Z, D)
        # reach[k, s, z]: table k's probability of its own actions along z in position s
        reach = np.stack(
            [np.where(h["player"] == s, probs, 1.0).prod(-1) for s in (0, 1)], axis=1
        )
        out = {}
        for name, f in (("return", lambda r: r), ("win", lambda r: r > 0),
                        ("loss", lambda r: r < 0), ("draw", lambda r: r == 0)):
            total = 0.0
            for s in (0, 1):
                weight = h["chance"] * f(h["returns"][:, s])
                total = total + (reach[:, s] * weight) @ reach[:, 1 - s].T
            out[name] = total / 2.0
        return out

    return outcomes


# =============================================================================
# Goofspiel
# =============================================================================


def _goofspiel_outcomes(tables: GE.DeviceTables) -> Callable:
    # one backward pass per pair, in sequence (a pass holds (S, N, N) arrays)
    @jax.jit
    def value(tables, probs):
        return jax.lax.map(
            lambda a: jax.lax.map(lambda b: GE.expected_value(tables, a, b), probs), probs
        )

    def outcomes(probs: np.ndarray) -> dict[str, np.ndarray]:
        # v[a, b]: the first seat's expected return, table a against table b
        v = np.asarray(value(tables, jnp.asarray(probs, jnp.float32)), dtype=np.float64)
        return {"return": (v - v.T) / 2.0}

    return outcomes
