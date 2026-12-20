"""Exact solution of a tiny two-player Bluff, as an externally checkable
reference.

The game is wrapped as an OpenSpiel python game (`python_tiny_bluff`) whose
dynamics are the plain-Python reference (references/bluff_reference.py, which
test_bluff_reference.py and test_bluff_exhaustive.py check against the JAX
env node by node). The root is a chance node over the env's deal: every
(hands, pile, start player), with the probability that the env's uniform
shuffle and uniform start player give it. A player's information state is
its own history: the env observation at each of its turns and the action it
took, so the game has perfect recall even though one env observation alone
does not (it does not show, for example, the cards the player picked for
earlier claims). The step limit is part of the solved game: a game cut off
there pays 0 to both players, as the env does.

The game is solved twice, independently:
- OpenSpiel's CFR+, whose average policy's NashConv must fall below a
  threshold. For speed it runs on a native copy of the game: the tree is
  extracted once from the python game, written as a Gambit .efg file and
  loaded with pyspiel.load_efg_game. The NashConv is computed three ways
  that must agree: by this file's best response on the extracted tree, and
  by OpenSpiel on the native copy and on the python game itself;
- an exact sequence-form linear program (scipy HiGHS) on the extracted tree,
  for each start player.

Both seats are symmetric (observations and actions are relative), so the
game value is 0 for each seat before the start player is drawn, and the
value of the subgame where seat p starts is +v for p and -v for the other
seat, v being the value of moving first. The tests check the symmetry, the
CFR+ value against the LP value, and that the deterministic heuristic of
bluffjax/agents/bluff_heuristic.py is exploitable: its exact best-response
value is computed on the same tree. The heuristic is fed the reference's
observation, which test_bluff_exhaustive.py shows equal to the env's at
every node of this game (its 2-rank, 2-suit tree with horizon 16 contains
this one).
"""

import collections
import functools
import itertools

import jax
import numpy as np
import pytest

pyspiel = pytest.importorskip("pyspiel")
scipy_sparse = pytest.importorskip("scipy.sparse")
scipy_optimize = pytest.importorskip("scipy.optimize")

from bluffjax import make  # noqa: E402
from bluffjax.agents.bluff_heuristic import make_policy  # noqa: E402
from bluffjax.tests.verification.references.bluff_reference import BluffReference  # noqa: E402

GAME_NAME = "python_tiny_bluff"
DEFAULT_PARAMS = {"num_ranks": 2, "num_suits": 2, "horizon": 12}
NUM_PLAYERS = 2


@functools.cache
def deal_outcomes(num_ranks, num_suits):
    """[(hands, pile, start player, probability)] of the env's deal."""
    C = num_suits
    D = num_ranks * C
    per = D // NUM_PLAYERS
    cards = [r for r in range(num_ranks) for _ in range(C)]
    counts = collections.Counter()
    for perm in itertools.permutations(range(D)):
        hands = np.zeros((NUM_PLAYERS, num_ranks), np.int64)
        for p in range(NUM_PLAYERS):
            for i in perm[p * per : (p + 1) * per]:
                hands[p, cards[i]] += 1
        pile = np.zeros(num_ranks, np.int64)
        for i in perm[NUM_PLAYERS * per :]:
            pile[cards[i]] += 1
        counts[(hands.tobytes(), pile.tobytes())] += 1
    total = sum(counts.values()) * NUM_PLAYERS
    return [
        (np.frombuffer(h, np.int64).reshape(NUM_PLAYERS, num_ranks), np.frombuffer(p, np.int64), s, c / total)
        for (h, p), c in sorted(counts.items())
        for s in range(NUM_PLAYERS)
    ]


_GAME_TYPE = pyspiel.GameType(
    short_name=GAME_NAME,
    long_name="Tiny two-player Bluff (BluffJAX reference dynamics)",
    dynamics=pyspiel.GameType.Dynamics.SEQUENTIAL,
    chance_mode=pyspiel.GameType.ChanceMode.EXPLICIT_STOCHASTIC,
    information=pyspiel.GameType.Information.IMPERFECT_INFORMATION,
    utility=pyspiel.GameType.Utility.ZERO_SUM,
    reward_model=pyspiel.GameType.RewardModel.TERMINAL,
    max_num_players=NUM_PLAYERS,
    min_num_players=NUM_PLAYERS,
    provides_information_state_string=True,
    provides_information_state_tensor=False,
    provides_observation_string=True,
    provides_observation_tensor=False,
    parameter_specification=DEFAULT_PARAMS,
)


class TinyBluffGame(pyspiel.Game):
    def __init__(self, params=None):
        params = {**DEFAULT_PARAMS, **(params or {})}
        self.config = dict(
            num_agents=NUM_PLAYERS,
            num_decks=1,
            num_ranks=params["num_ranks"],
            num_suits=params["num_suits"],
            horizon=params["horizon"],
        )
        self.deals = deal_outcomes(params["num_ranks"], params["num_suits"])
        probe = BluffReference(**self.config)
        info = pyspiel.GameInfo(
            num_distinct_actions=probe.action_dim,
            max_chance_outcomes=len(self.deals),
            num_players=NUM_PLAYERS,
            min_utility=-1.0,
            max_utility=1.0,
            utility_sum=0.0,
            max_game_length=params["horizon"],
        )
        super().__init__(_GAME_TYPE, info, params)

    def new_initial_state(self):
        return TinyBluffState(self)

    def make_py_observer(self, iig_obs_type=None, params=None):
        perfect_recall = iig_obs_type is None or iig_obs_type.perfect_recall
        return TinyBluffObserver(perfect_recall)


class TinyBluffState(pyspiel.State):
    def __init__(self, game):
        super().__init__(game)
        # plain attributes only: OpenSpiel copies python states to clone them
        self.config = game.config
        self.deals = deal_outcomes(game.config["num_ranks"], game.config["num_suits"])
        self.ref = None  # the reference env, once dealt
        self.deal = None  # index into deals
        self.history_by_player = [[] for _ in range(NUM_PLAYERS)]  # (obs string, action)
        self.total_rewards = np.zeros(NUM_PLAYERS)

    def current_player(self):
        if self.ref is None:
            return pyspiel.PlayerId.CHANCE
        if self.ref.done:
            return pyspiel.PlayerId.TERMINAL
        return self.ref.current_player()

    def _legal_actions(self, player):
        return [int(a) for a in np.flatnonzero(self.ref.legal_actions())]

    def chance_outcomes(self):
        return [(i, d[3]) for i, d in enumerate(self.deals)]

    def obs_string(self):
        return "".join("1" if x else "0" for x in self.ref.observation())

    def _apply_action(self, action):
        if self.ref is None:
            hands, pile, start, _ = self.deals[action]
            self.deal = action
            self.ref = BluffReference(**self.config)
            self.ref.reset_from_deal(hands, pile, start)
            return
        player = self.ref.current_player()
        self.history_by_player[player].append((self.obs_string(), action))
        self.total_rewards += self.ref.step(action)

    def _action_to_string(self, player, action):
        if player == pyspiel.PlayerId.CHANCE:
            hands, pile, start, _ = self.deals[action]
            return f"deal {hands.tolist()} pile {pile.tolist()} start {start}"
        return f"a{action}"

    def is_terminal(self):
        return self.ref is not None and self.ref.done

    def returns(self):
        return [float(r) for r in self.total_rewards]

    def __str__(self):
        if self.ref is None:
            return "chance"
        return f"deal {self.deal} " + " | ".join(
            ",".join(str(a) for _, a in h) for h in self.history_by_player
        )


class TinyBluffObserver:
    """Strings only. Perfect recall: the player's own observations and
    actions so far, then the current observation on its turn. Otherwise: the
    current observation of the player to act (empty for the other player)."""

    def __init__(self, perfect_recall):
        self.perfect_recall = perfect_recall
        self.tensor = np.zeros(0, np.float32)
        self.dict = {}

    def set_from(self, state, player):
        pass

    def string_from(self, state, player):
        if state.ref is None:
            return f"p{player}"
        own_turn = not state.ref.done and state.ref.current_player() == player
        current = state.obs_string() if own_turn else ""
        if not self.perfect_recall:
            return current
        past = " ".join(f"{o}:{a}" for o, a in state.history_by_player[player])
        return f"p{player} {past} | {current}"


pyspiel.register_game(_GAME_TYPE, TinyBluffGame)


# -----------------------------------------------------------------------------
# The game tree, extracted once from the python game
# -----------------------------------------------------------------------------


def efg_infoset_name(player, index):
    return f"p{player}i{index}"


class Tree:
    """Explicit tree of the game: decision nodes, leaves and infosets.

    For every leaf: its chance probability, start player, the returns, and
    each player's sequence (index into that player's sequence list, 0 = the
    empty sequence). For every infoset of a player: its parent sequence and
    the sequence indices of its actions, plus one representative state.
    The tree is also written out as a Gambit .efg game (`efg`), which
    OpenSpiel loads as a native game, so that CFR+ runs at C++ speed."""

    def __init__(self, game):
        self.infosets = [{} for _ in range(NUM_PLAYERS)]  # key -> index
        self.infoset_parent = [[] for _ in range(NUM_PLAYERS)]
        self.infoset_actions = [[] for _ in range(NUM_PLAYERS)]
        self.infoset_seqs = [[] for _ in range(NUM_PLAYERS)]
        self.infoset_state = [[] for _ in range(NUM_PLAYERS)]
        self.num_seqs = [1] * NUM_PLAYERS
        self.leaves = []  # (chance prob, start, returns, seq0, seq1)
        self.num_nodes = 0
        root = game.new_initial_state()
        self.start_prob = np.zeros(NUM_PLAYERS)  # chance probability of each start player
        branches = " ".join(f'"d{o}" {prob!r}' for o, prob in root.chance_outcomes())
        self.efg_lines = [
            'EFG 2 R "tiny bluff" { "P0" "P1" }',
            f'c "" 1 "" {{ {branches} }} 0',
        ]
        for outcome, prob in root.chance_outcomes():
            child = root.child(outcome)
            start = game.deals[outcome][2]
            self.start_prob[start] += prob
            self._walk(child, prob, start, [0] * NUM_PLAYERS)
        self.leaf_prob = np.array([lf[0] for lf in self.leaves])
        self.leaf_start = np.array([lf[1] for lf in self.leaves])
        self.leaf_returns = np.array([lf[2] for lf in self.leaves])
        self.leaf_seq = np.array([lf[3:] for lf in self.leaves])  # (leaves, players)
        self.efg = "\n".join(self.efg_lines) + "\n"
        del self.efg_lines

    def _walk(self, state, prob, start, seqs):
        self.num_nodes += 1
        if state.is_terminal():
            r = state.returns()
            self.leaves.append((prob, start, r, *seqs))
            self.efg_lines.append(f't "" {len(self.leaves)} "" {{ {r[0]!r}, {r[1]!r} }}')
            return
        p = state.current_player()
        key = state.information_state_string(p)
        actions = state.legal_actions()
        index = self.infosets[p].get(key)
        if index is None:
            index = len(self.infoset_parent[p])
            self.infosets[p][key] = index
            self.infoset_parent[p].append(seqs[p])
            self.infoset_actions[p].append(actions)
            self.infoset_seqs[p].append(list(range(self.num_seqs[p], self.num_seqs[p] + len(actions))))
            self.infoset_state[p].append(state.clone())
            self.num_seqs[p] += len(actions)
        else:
            # perfect recall: the same infoset is always reached by the same own sequence
            assert self.infoset_parent[p][index] == seqs[p]
            assert self.infoset_actions[p][index] == actions
        labels = " ".join(f'"a{a}"' for a in actions)
        self.efg_lines.append(f'p "" {p + 1} {index + 1} "{efg_infoset_name(p, index)}" {{ {labels} }} 0')
        for a, seq in zip(actions, self.infoset_seqs[p][index]):
            nxt = list(seqs)
            nxt[p] = seq
            self._walk(state.child(a), prob, start, nxt)

    def num_infosets(self, p):
        return len(self.infoset_parent[p])

    def realization_plan(self, p, probs):
        """Sequence weights of player p from per-infoset action probabilities.

        Infosets are numbered in depth-first order, so a parent sequence's
        weight is set before its children's."""
        x = np.zeros(self.num_seqs[p])
        x[0] = 1.0
        for i, parent in enumerate(self.infoset_parent[p]):
            x[self.infoset_seqs[p][i]] = x[parent] * np.asarray(probs[p][i])
        return x

    def expected_returns(self, probs, start=None):
        """Expected returns of the profile, optionally given the start player."""
        x = [self.realization_plan(p, probs) for p in range(NUM_PLAYERS)]
        w = self.leaf_prob * x[0][self.leaf_seq[:, 0]] * x[1][self.leaf_seq[:, 1]]
        if start is not None:
            w = w * (self.leaf_start == start) / self.start_prob[start]
        return w @ self.leaf_returns

    def best_response_value(self, p, probs, start=None):
        """Exact value to player p of a best response to the others' probs."""
        o = 1 - p
        x_o = self.realization_plan(o, probs)
        w = self.leaf_prob * x_o[self.leaf_seq[:, o]]
        if start is not None:
            w = w * (self.leaf_start == start) / self.start_prob[start]
        # value of each of p's sequences: leaf payoffs below it, weighted by
        # chance and the opponent; then back up through p's infosets, deepest first
        seq_value = np.zeros(self.num_seqs[p])
        np.add.at(seq_value, self.leaf_seq[:, p], w * self.leaf_returns[:, p])
        for i in reversed(range(self.num_infosets(p))):
            seq_value[self.infoset_parent[p][i]] += seq_value[self.infoset_seqs[p][i]].max()
        return seq_value[0]

    def nash_conv(self, probs):
        return sum(
            self.best_response_value(p, probs) - self.expected_returns(probs)[p]
            for p in range(NUM_PLAYERS)
        )

    def solve_lp(self, start):
        """Value for player 0 of the subgame where `start` starts, by the
        sequence-form LP max_x min_y x'Ay (Koller, Megiddo and von Stengel,
        1996): max q_0 s.t. F'q <= A'x, Ex = e, x >= 0."""
        sel = self.leaf_start == start
        prob = self.leaf_prob[sel] / self.start_prob[start]
        n0, n1 = self.num_seqs
        A = scipy_sparse.coo_matrix(
            (prob * self.leaf_returns[sel, 0], (self.leaf_seq[sel, 0], self.leaf_seq[sel, 1])),
            shape=(n0, n1),
        ).tocsr()

        def constraints(p):
            rows, cols, vals = [0], [0], [1.0]
            for i, parent in enumerate(self.infoset_parent[p]):
                rows.append(i + 1)
                cols.append(parent)
                vals.append(-1.0)
                for s in self.infoset_seqs[p][i]:
                    rows.append(i + 1)
                    cols.append(s)
                    vals.append(1.0)
            return scipy_sparse.coo_matrix(
                (vals, (rows, cols)), shape=(self.num_infosets(p) + 1, self.num_seqs[p])
            ).tocsr()

        E, F = constraints(0), constraints(1)
        m1 = F.shape[0]
        # variables [x (n0), q (m1)]
        A_ub = scipy_sparse.hstack([-A.T, F.T]).tocsr()
        A_eq = scipy_sparse.hstack([E, scipy_sparse.csr_matrix((E.shape[0], m1))]).tocsr()
        b_eq = np.zeros(E.shape[0])
        b_eq[0] = 1.0
        c = np.zeros(n0 + m1)
        c[n0] = -1.0
        bounds = [(0, None)] * n0 + [(None, None)] * m1
        res = scipy_optimize.linprog(
            c, A_ub=A_ub, b_ub=np.zeros(n1), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        assert res.status == 0, res.message
        return -res.fun


def native_game(tree):
    """The tree as a native OpenSpiel game (loaded from its .efg), and for
    each of the tree's infosets its information-state string and action ids
    in that game."""
    efg = pyspiel.load_efg_game(tree.efg)
    keys = [[None] * tree.num_infosets(p) for p in range(NUM_PLAYERS)]
    ids = [[None] * tree.num_infosets(p) for p in range(NUM_PLAYERS)]
    stack = [efg.new_initial_state()]
    while stack:
        state = stack.pop()
        if state.is_terminal():
            continue
        if state.is_chance_node():
            stack.extend(state.child(a) for a, _ in state.chance_outcomes())
            continue
        p = state.current_player()
        key = state.information_state_string()
        index = int(key.split("-")[-1].split("i")[1])
        assert key.endswith(efg_infoset_name(p, index))
        legal = state.legal_actions()
        if keys[p][index] is None:
            keys[p][index] = key
            ids[p][index] = legal
            labels = [state.action_to_string(a) for a in legal]
            assert labels == [f"a{a}" for a in tree.infoset_actions[p][index]]
        assert ids[p][index] == legal
        stack.extend(state.child(a) for a in legal)
    return efg, keys, ids


def native_policy_probs(policy, keys, ids):
    """Per-infoset action probabilities of a policy of the native game."""
    out = []
    for p in range(NUM_PLAYERS):
        rows = []
        for key, legal in zip(keys[p], ids[p]):
            ap = dict(policy.get_state_policy(key))
            rows.append(np.array([ap.get(a, 0.0) for a in legal]))
        out.append(rows)
    return out


def python_game_policy(tree, probs):
    """The probabilities as a tabular policy of the python game."""
    table = {}
    for p in range(NUM_PLAYERS):
        for key, index in tree.infosets[p].items():
            table[key] = list(zip(tree.infoset_actions[p][index], map(float, probs[p][index])))
    return pyspiel.TabularPolicy(table)


def heuristic_probs(tree, game):
    """Per-infoset probabilities of the deterministic Bluff heuristic, which
    acts on the env observation and legal-action mask."""
    env = make("bluff", **game.config)
    policy = jax.jit(make_policy(env))
    key = jax.random.PRNGKey(0)
    out = []
    for p in range(NUM_PLAYERS):
        rows = []
        for state, actions in zip(tree.infoset_state[p], tree.infoset_actions[p]):
            a = int(policy(key, state.ref.observation(), state.ref.legal_actions()))
            assert a in actions
            rows.append(np.array([float(a == b) for b in actions]))
        out.append(rows)
    return out


def solve_cfr_plus(tree, iterations, report_every=None):
    """OpenSpiel's CFR+ on the native copy of the game. Returns the average
    policy's per-infoset probabilities, the NashConv curve
    [(iteration, nash_conv)] and OpenSpiel's own NashConv of the result."""
    efg, keys, ids = native_game(tree)
    solver = pyspiel.CFRPlusSolver(efg)
    curve = []
    for it in range(1, iterations + 1):
        solver.evaluate_and_update_policy()
        if report_every and it % report_every == 0:
            probs = native_policy_probs(solver.average_policy(), keys, ids)
            curve.append((it, tree.nash_conv(probs)))
    average = solver.average_policy()
    return native_policy_probs(average, keys, ids), curve, pyspiel.nash_conv(efg, average)


# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------

# The game of DEFAULT_PARAMS: ranks {A, B} with 2 cards each, so 2 cards per
# hand and an empty pile at the start; the game is cut off after 12 steps
# (both players then get 0). The value of moving first, exactly (the LP), is
# 5/9.
FIRST_MOVER_VALUE = 5 / 9
ITERATIONS = 1000
NASH_CONV_TOL = 2e-3


@pytest.fixture(scope="module")
def solved():
    game = pyspiel.load_game(GAME_NAME)
    tree = Tree(game)
    probs, curve, openspiel_nash_conv = solve_cfr_plus(tree, ITERATIONS, report_every=ITERATIONS // 5)
    lp = [tree.solve_lp(start) for start in range(NUM_PLAYERS)]
    return game, tree, probs, curve, openspiel_nash_conv, lp


def test_tree(solved):
    game, tree, *_ = solved
    print(
        f"{game.config}: {tree.num_nodes} nodes, {len(tree.leaves)} leaves, "
        f"infosets {[tree.num_infosets(p) for p in range(NUM_PLAYERS)]}, "
        f"sequences {tree.num_seqs}"
    )
    assert np.isclose(sum(d[3] for d in game.deals), 1.0)
    np.testing.assert_allclose(tree.start_prob, 0.5)
    np.testing.assert_allclose(tree.leaf_returns.sum(axis=1), 0.0, atol=1e-12)


def test_lp_value(solved):
    *_, lp = solved
    print(f"LP value for player 0: {lp[0]:+.9f} when it starts, {lp[1]:+.9f} when player 1 starts")
    assert abs(lp[0] - FIRST_MOVER_VALUE) < 1e-7
    assert abs(lp[1] + FIRST_MOVER_VALUE) < 1e-7  # seat symmetry


def test_cfr_plus_converges_to_the_lp_value(solved):
    game, tree, probs, curve, openspiel_nash_conv, lp = solved
    print("CFR+ NashConv by iteration:", ", ".join(f"{it}: {nc:.2e}" for it, nc in curve))
    nash_conv = tree.nash_conv(probs)
    assert nash_conv < NASH_CONV_TOL
    # OpenSpiel's NashConv, on the native copy and on the python game itself
    assert abs(openspiel_nash_conv - nash_conv) < 1e-9
    assert abs(pyspiel.nash_conv(game, python_game_policy(tree, probs)) - nash_conv) < 1e-9
    # an eps-equilibrium's value is within eps of the game value
    for start in range(NUM_PLAYERS):
        assert abs(tree.expected_returns(probs, start=start)[0] - lp[start]) <= nash_conv
    assert abs(tree.expected_returns(probs)[0]) <= nash_conv


def test_heuristic_is_exploitable(solved):
    game, tree, *_ = solved
    probs = heuristic_probs(tree, game)
    nash_conv = tree.nash_conv(probs)
    br = [
        [float(tree.best_response_value(p, probs, start=s)) for s in range(NUM_PLAYERS)]
        for p in range(NUM_PLAYERS)
    ]
    selfplay = [float(tree.expected_returns(probs, start=s)[s]) for s in range(NUM_PLAYERS)]
    print(
        f"heuristic: NashConv {nash_conv:.6f}, first mover's self-play value {selfplay}, "
        f"best-response value by [player][start player] {br}"
    )
    assert abs(pyspiel.nash_conv(game, python_game_policy(tree, probs)) - nash_conv) < 1e-9
    # In self-play the first mover gets -1/3 (the game value is +3/7). A best
    # response to the heuristic always goes out when moving first (+1 instead
    # of -1/3) and gets the self-play +1/3 when moving second: it gains 2/3
    # per seat on average.
    np.testing.assert_allclose(selfplay, [-1 / 3, -1 / 3], atol=1e-9)
    np.testing.assert_allclose(br, [[1, 1 / 3], [1 / 3, 1]], atol=1e-9)
    assert abs(nash_conv - 4 / 3) < 1e-9
