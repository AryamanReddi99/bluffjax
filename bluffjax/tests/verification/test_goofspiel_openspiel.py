"""Exact Goofspiel exploitability (bluffjax/utils/game_utils/goofspiel_exploitability.py)
against OpenSpiel's.

Variant: our two-player Goofspiel with N cards is OpenSpiel's
goofspiel(num_cards=N, points_order="random", imp_info=False,
returns_type="point_difference"): prizes in a uniformly random order, a tie
for the highest bid discards the prize, every bid is shown after the round.
OpenSpiel's point_difference return is a player's points minus the mean
points of all players, (p0 - p1) / 2 with two players; ours is p0 - p1. All
values (returns, best-response values, NashConv, exploitability) are
therefore exactly twice OpenSpiel's. OpenSpiel plays the last round
automatically (one card left in each hand); there our tables hold a forced
single-card decision, so this changes nothing.

OpenSpiel's exploitability works on the turn-based conversion of the
simultaneous game, where player 1's information state hides player 0's
pending bid, and on its information states (point-card sequence, who won
each round, both hands, points). Its best response is computed over these
information states; ours over the decision states (hands, prizes to come,
current prize, points). Each information state determines one decision
state, so a decision-state policy maps onto OpenSpiel's information states;
the walk below builds that map from the true history and checks that it is
a function. The policies compared are uniform play, random Dirichlet
policies (one shared by both seats and an asymmetric pair), the backward-
induction equilibrium and, when the run directories are present, trained
networks from runs/2026-11-02_goofspiel_exploitability. Computations are in
float64.
"""

import functools
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

pyspiel = pytest.importorskip("pyspiel")

from bluffjax.environments.goofspiel.goofspiel import Goofspiel  # noqa: E402
from bluffjax.utils.game_utils import goofspiel_exploitability as G  # noqa: E402

# Our point difference is p0 - p1, OpenSpiel's (p0 - p1) / 2.
SCALE = 2.0
RUNS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "runs", "2026-11-02_goofspiel_exploitability",
)


def openspiel_game(n, turn_based=True):
    params = {
        "num_cards": n,
        "points_order": "random",
        "imp_info": False,
        "returns_type": "point_difference",
        "players": 2,
    }
    game = pyspiel.load_game("goofspiel", params)
    return pyspiel.convert_to_turn_based(game) if turn_based else game


@functools.lru_cache(maxsize=None)
def infostate_map(n):
    """{information state string: (player, decision-state index from that
    player's own view, legal bids)} over every decision node of OpenSpiel's
    turn-based game, from a walk that tracks the true state alongside.

    Raises if an information state maps to two decision states."""
    t = G.build_tables(n)
    game = openspiel_game(n)
    found = {}
    expanded = set()  # player 0 information states already walked below

    def record(key, entry):
        if found.setdefault(key, entry) != entry:
            raise AssertionError(f"information state maps to two states: {key!r}")

    def visit(s, h0, h1, rem, prize, p0, p1, pending):
        if s.is_terminal():
            return
        if s.is_chance_node():
            for c, _ in s.chance_outcomes():
                visit(s.child(c), h0, h1, rem, c, p0, p1, None)
            return
        player = s.current_player()
        key = s.information_state_string(player)
        legal = tuple(s.legal_actions())
        if player == 0:
            record(key, (0, t.index(h0, h1, rem, prize, p0, p1), legal))
            # The information state fixes the state and so the whole subtree.
            if key in expanded:
                return
            expanded.add(key)
            for a in legal:
                visit(s.child(a), h0, h1, rem, prize, p0, p1, a)
            return
        record(key, (1, t.index(h1, h0, rem, prize, p1, p0), legal))
        a = pending
        for b in legal:
            value = prize + 1
            visit(
                s.child(b),
                h0 & ~(1 << a),
                h1 & ~(1 << b),
                rem & ~(1 << prize),
                None,
                p0 + (value if a > b else 0),
                p1 + (value if b > a else 0),
                None,
            )

    full = (1 << n) - 1
    visit(game.new_initial_state(), full, full, full, None, 0, 0, None)
    for player, i, legal in found.values():
        assert legal == tuple(np.nonzero(t.legal[i])[0]), "legal bids differ"
    return found


def to_openspiel(n, probs0, probs1):
    """OpenSpiel tabular policy: player p's information states read probs_p
    at their decision state."""
    probs = (np.asarray(probs0), np.asarray(probs1))
    return {
        key: [(a, float(probs[player][i, a])) for a in legal]
        for key, (player, i, legal) in infostate_map(n).items()
    }


def openspiel_values(n, policy):
    """(exploitability, BR value of seat 0, BR value of seat 1, expected
    return of seat 0), OpenSpiel's, in our units."""
    game = openspiel_game(n)
    root = game.new_initial_state()
    br0 = pyspiel.TabularBestResponse(game, 0, policy).value(root.history_str())
    br1 = pyspiel.TabularBestResponse(game, 1, policy).value(root.history_str())
    ev0 = pyspiel.expected_returns(root, pyspiel.TabularPolicy(policy), -1, True)[0]
    expl = pyspiel.exploitability(game, policy)
    return tuple(SCALE * v for v in (expl, br0, br1, ev0))


def our_values(n, probs0, probs1):
    d = G.device_tables(G.build_tables(n))
    p0, p1 = jnp.asarray(probs0), jnp.asarray(probs1)
    return tuple(
        float(v)
        for v in (
            G.exploitability(d, p0, p1),
            G.best_response_value(d, p1),
            G.best_response_value(d, p0),
            G.expected_value(d, p0, p1),
        )
    )


def dirichlet_policy(n, seed, alpha):
    legal = G.build_tables(n).legal
    x = np.random.default_rng(seed).gamma(alpha, size=legal.shape) * legal
    x[legal & (x == 0)] = 1e-300  # keep every legal bid in the support
    return x / x.sum(-1, keepdims=True)


def policies(n):
    legal = G.build_tables(n).legal
    uniform = legal / legal.sum(-1, keepdims=True)
    nash, _ = G.nash_policy(n)
    out = {
        "uniform": (uniform, uniform),
        "nash": (nash, nash),
        "uniform_vs_dirichlet": (uniform, dirichlet_policy(n, 7, 0.5)),
        "dirichlet_pair": (dirichlet_policy(n, 1, 1.0), dirichlet_policy(n, 2, 0.3)),
    }
    for seed, alpha in ((3, 1.0), (4, 0.3), (5, 0.1)):
        p = dirichlet_policy(n, seed, alpha)
        out[f"dirichlet_{alpha}_{seed}"] = (p, p)
    return out


def assert_match(n, probs0, probs1, tol=1e-10):
    with enable_x64():
        ours = our_values(n, probs0, probs1)
    theirs = openspiel_values(n, to_openspiel(n, probs0, probs1))
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=tol)
    return ours, theirs


@pytest.mark.parametrize("n", [3, 4])
def test_returns_match_openspiel(n):
    """Random games played in both: the same prizes and bids give our
    return = 2 x OpenSpiel's point_difference return, every round."""
    env = Goofspiel(num_agents=2, num_cards=n)
    game = openspiel_game(n, turn_based=False)
    rng = np.random.default_rng(n)
    step = jax.jit(env.step_env)
    for g in range(30):
        state, _ = env.reset(jax.random.PRNGKey(g))
        deck = np.asarray(state.deck)
        s = game.new_initial_state()
        total = np.zeros(2)
        for r in range(n):
            if s.is_chance_node():
                s.apply_action(int(deck[r]))
            avail = np.asarray(env.get_avail_actions(state))
            bids = [int(rng.choice(np.nonzero(a)[0])) for a in avail]
            if not s.is_terminal():  # OpenSpiel plays the last round itself
                assert [s.legal_actions(p) for p in (0, 1)] == [
                    list(np.nonzero(a)[0]) for a in avail
                ]
                s.apply_actions(bids)
            state, _, rew, _, _, _ = step(jax.random.PRNGKey(0), state, jnp.array(bids))
            total += np.asarray(rew)
        assert s.is_terminal()
        np.testing.assert_allclose(total, SCALE * np.asarray(s.returns()), atol=1e-6)


@pytest.mark.parametrize("n", [3, 4])
def test_infostate_map(n):
    """Every decision state reachable before the last round is the image of
    some OpenSpiel information state; the map is a function (infostate_map
    raises otherwise)."""
    t = G.build_tables(n)
    found = infostate_map(n)
    last = t.levels[-1].start
    hit = {i for player, i, _ in found.values() if player == 0}
    assert hit == set(range(last))
    hit1 = {i for player, i, _ in found.values() if player == 1}
    assert hit1 == set(range(last))


@pytest.mark.parametrize("n", [3, 4])
def test_exploitability_matches_openspiel(n):
    for name, (p0, p1) in policies(n).items():
        ours, theirs = assert_match(n, p0, p1)
        if name == "uniform":
            assert ours[0] == pytest.approx((n * n - 1) / 6, abs=1e-12)
        if name == "nash":
            assert abs(ours[0]) < 1e-7


def _checkpoints(n):
    """(name, network, path, greedy) of the trained networks of the N-card
    runs, one seed per kind."""
    from bluffjax.networks.mlp import (
        ActorCriticDiscreteMLP,
        ActorDiscreteMLP,
        QNetworkDiscreteMLP,
    )

    out = []
    kinds = (
        ("checkpoints", "ppo_nfsp", "avg_policy_0", ActorCriticDiscreteMLP, False),
        ("checkpoints", "pqn_nfsp", "avg_policy_0", ActorDiscreteMLP, False),
        ("checkpoints", "pqn_nfsp", "br_0", QNetworkDiscreteMLP, True),
        ("leduc_best", "ppo_nfsp_leduc_best", "avg_policy_0", ActorCriticDiscreteMLP, False),
        ("leduc_best", "pqn_nfsp_leduc_best", "avg_policy_0", ActorDiscreteMLP, False),
    )
    for folder, algo, file, cls, greedy in kinds:
        pattern = os.path.join(RUNS, folder, f"n{n}", f"goofspiel_{algo}_n{n}_*", "full", f"{file}.msgpack")
        for path in sorted(glob.glob(pattern))[:1]:
            out.append((f"{algo}/{file}", cls(action_dim=n, hidden_dim=128), path, greedy))
    for path in sorted(glob.glob(os.path.join(RUNS, "ppo", f"final_n{n}", "*", "full", "policy_0.msgpack")))[:1]:
        out.append(("ppo/policy_0", ActorCriticDiscreteMLP(action_dim=n, hidden_dim=128), path, False))
    return out


def network_probs(n, network, path, greedy):
    """(S, N) float64 policy of a saved network over the decision states."""
    from bluffjax.examples.run_utils import load_params

    t = G.build_tables(n)
    params = load_params(path, network.init(jax.random.PRNGKey(0), jnp.zeros(t.obs.shape[1])))
    out = network.apply(params, jnp.asarray(t.obs))
    out = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=np.float64)
    out = np.where(t.legal, out, -np.inf)
    if greedy:
        return np.eye(n)[out.argmax(-1)]
    e = np.exp(out - out.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@pytest.mark.parametrize("n", [3, 4])
def test_trained_networks_match_openspiel(n):
    nets = _checkpoints(n)
    if not nets:
        pytest.skip("no Goofspiel run directories")
    for _, network, path, greedy in nets:
        p = network_probs(n, network, path, greedy)
        assert_match(n, p, p)
