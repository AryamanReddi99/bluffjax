"""Exhaustive differential test: the JAX Werewolf env against the plain-Python
reference (references/werewolf_reference.py) on game trees of the smallest
configuration, 3 players with 1 werewolf (a doctor, a seer and a werewolf).

Roots: every role deal with every first speaker (and werewolf night order).
They are taken from `env.reset` itself, not crafted: the reset is run on a few
thousand keys, which must produce exactly the expected combinations, roughly
uniformly. From every root the tree is walked breadth first, the JAX env (one
vmapped step per tree level) and the reference in lockstep; at every node the
player to act, the legal actions and the observation must agree exactly, and
on every edge the rewards and the done / absorbing flags. As in
test_werewolf_reference.py, after the game has ended only the empty
legal-action mask is compared.

Tie-breaks. The reference takes them from a chooser and the JAX env from the
step's rng. Every edge is first stepped in the reference with a chooser that
records the tied options. An edge without a tie is stepped in the JAX env
with its own key (so an unexpected use of randomness shows up as a mismatch
against the deterministic reference). An edge with a tie becomes one child
per option in the reference, and is stepped in the JAX env with
TIE_KEYS keys; the distinct outcomes, told apart by who is alive, must be
exactly the reference's children (one per option, matched by who is alive:
when the doctor saved one of the tied attack targets, that option is the one
where nobody died), and every outcome is then walked further.

Branching. Night actions, votes and tie-breaks change the course of the game.
Claims and accusations only change what the players see, and with all of
them walked the 3-player tree has about 2e8 nodes, too many for a unit test.
So the 3-player test walks every deal, first speaker, night and vote
sequence and tie-break outcome, steps and checks every legal claim and
accusation at every node it reaches, and walks on from TALK_BRANCHES of
them, chosen at random per node. The 5-player test (2 werewolves: attack
ties and a werewolf night order) follows one random line of play from each
root, with every legal action along it stepped and checked and every
tie-break outcome walked.
"""

import collections
import copy
import itertools
import math

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.werewolf_reference import (
    PHASE_ACCUSE_1,
    PHASE_ACCUSE_2,
    PHASE_CLAIM,
    WerewolfReference,
)

TIE_KEYS = 64
TALK_PHASES = (PHASE_CLAIM, PHASE_ACCUSE_1, PHASE_ACCUSE_2)


def expected_roots(num_agents, num_werewolves):
    """Every (roles, first speaker, werewolf night order) the reset can draw."""
    n, k = num_agents, num_werewolves
    # roles as in the reference: 0 villager, 1 werewolf, 2 doctor, 3 seer
    out = set()
    for doctor, seer, *wolves in itertools.permutations(range(n), 2 + k):
        roles = [0] * n
        roles[doctor], roles[seer] = 2, 3
        for w in wolves:
            roles[w] = 1
        for first in range(n):
            out.add((tuple(roles), first, tuple(wolves)))
    return out


def root_states(env, num_keys):
    """One reset state per root, found by running the reset."""
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), num_keys))
    states = jax.tree.map(np.asarray, states)
    found = {}
    counts = collections.Counter()
    for i in range(num_keys):
        key = (
            tuple(int(r) for r in states.roles[i]),
            int(states.start_player_idx[i]),
            tuple(int(w) for w in states.night_order[i, 2:]),
        )
        counts[key] += 1
        found.setdefault(key, i)
    want = expected_roots(env.num_agents, env.num_werewolves)
    assert set(found) <= want
    if len(want) * 20 <= num_keys:  # every root drawn, at a uniform rate (5 sigma)
        assert set(found) == want
        p = 1 / len(want)
        sigma = math.sqrt(num_keys * p * (1 - p))
        assert all(abs(c - num_keys * p) < 5 * sigma for c in counts.values())
    return [(jax.tree.map(lambda x: x[i], states), key) for key, i in sorted(found.items())]


def clone(ref):
    """Copy of a reference env (much faster than copy.deepcopy): its state is
    numpy arrays and flat lists / dicts of immutable values."""
    c = copy.copy(ref)
    for name, value in vars(ref).items():
        if isinstance(value, np.ndarray):
            setattr(c, name, value.copy())
        elif isinstance(value, (list, dict)):
            items = value.values() if isinstance(value, dict) else value
            assert not any(isinstance(v, (list, dict, np.ndarray)) for v in items)
            setattr(c, name, copy.copy(value))
    return c


def assert_equal(actual, expected):
    if not np.array_equal(actual, expected):
        np.testing.assert_array_equal(actual, expected)


def _bucket(size):
    return 1 << max(size - 1, 0).bit_length()


def _pad(tree, size):
    """Pad the leading axis to size by repeating row 0 (fewer recompiles)."""
    return jax.tree.map(
        lambda x: np.concatenate([x, np.repeat(x[:1], size - len(x), axis=0)]), tree
    )


def _take(tree, idx):
    return jax.tree.map(lambda x: x[np.asarray(idx, np.int64)], tree)


def _concat(trees):
    return jax.tree.map(lambda *xs: np.concatenate(xs), *trees)


class Walker:
    """Lockstep breadth-first walk of the JAX env and the reference."""

    def __init__(self, num_agents, num_werewolves):
        self.n, self.k = num_agents, num_werewolves
        self.env = make("werewolf", num_agents=num_agents, num_werewolves=num_werewolves)
        probe = WerewolfReference(num_agents=num_agents, num_werewolves=num_werewolves)
        assert (self.env.obs_dim, self.env.num_actions, self.env.horizon) == (
            probe.obs_dim,
            probe.action_dim,
            probe.horizon,
        )
        self._step = jax.jit(jax.vmap(self.env.step_env))
        self._avail = jax.jit(jax.vmap(self.env.get_avail_actions))
        self._obs = jax.jit(jax.vmap(self.env.obs_from_state))
        self.tie_keys = np.asarray(jax.random.split(jax.random.PRNGKey(1), TIE_KEYS))
        self.stats = collections.Counter()

    def step(self, states, actions, keys):
        size = len(actions)
        padded = _bucket(size)
        out = self._step(
            _pad(keys, padded), _pad(states, padded), _pad(np.asarray(actions, np.int32), padded)
        )
        return jax.tree.map(lambda x: np.asarray(x)[:size], out)

    def avail(self, states):
        size = len(states.alive)
        return np.asarray(self._avail(_pad(states, _bucket(size))))[:size]

    def roots(self, num_keys):
        out = []
        for state, (roles, first, wolves) in root_states(self.env, num_keys):
            ref = WerewolfReference(num_agents=self.n, num_werewolves=self.k)
            ref.reset_from_deal(list(roles), {"first_speaker": first, "werewolf_order": list(wolves)})
            out.append((ref, state))
        return out

    def walk(self, roots, talk_branches, seed, act_branches=None, max_frontier=4096):
        """Walk the trees below roots [(ref, state)], depth first over chunks
        of at most max_frontier nodes. Every legal action of every node
        reached is stepped and checked; talk_branches (claims, accusations)
        and act_branches (night actions, votes) are how many of them, chosen
        at random, the walk goes on from (None: all). Tie-break outcomes are
        always all walked."""
        rng = np.random.default_rng(seed)
        refs = [r for r, _ in roots]
        states = jax.tree.map(lambda *xs: np.stack(xs), *[s for _, s in roots])
        obs = np.asarray(self._obs(_pad(states, _bucket(len(refs)))))[: len(refs)]
        self._walk(refs, states, obs, [True] * len(refs), (talk_branches, act_branches), rng, max_frontier)
        return self.stats

    def _walk(self, refs, states, obs, expand, branches, rng, max_frontier):
        while refs:
            if len(refs) > max_frontier:
                for lo in range(0, len(refs), max_frontier):
                    sl = slice(lo, lo + max_frontier)
                    self._walk(
                        refs[sl], jax.tree.map(lambda x: x[sl], states), obs[sl], expand[sl],
                        branches, rng, max_frontier,
                    )
                return
            refs, states, obs, expand = self._level(refs, states, obs, expand, branches, rng)

    def _level(self, refs, states, obs, expand, branches, rng):
        """Check the nodes of one level and step to the next. Nodes with
        expand False are checked but not walked on."""
        self.stats["nodes"] += len(refs)
        masks = self.avail(states)
        plain, ties = [], []  # (parent, action, ref child, reward, walk on), (parent, action, children)
        for i, ref in enumerate(refs):
            assert_equal(masks[i], ref.legal_actions())
            if ref.done:
                continue
            assert_equal(obs[i], ref.observation())
            assert int(states.current_player_idx[i]) == ref.current_player()
            if not expand[i]:
                continue
            legal = np.flatnonzero(masks[i])
            walk_on = np.ones(len(legal), bool)
            num = branches[0] if ref.phase in TALK_PHASES else branches[1]
            if num is not None and len(legal) > num:
                walk_on[:] = False
                walk_on[rng.choice(len(legal), num, replace=False)] = True
            for a, keep in zip(legal, walk_on):
                options = []

                def record(kind, opts):
                    options.append((kind, opts))
                    return opts[0]

                child = clone(ref)
                reward = child.step(a, chooser=record)
                if not options:
                    plain.append((i, a, child, reward, bool(keep)))
                    continue
                ((kind, opts),) = options
                self.stats[kind] += 1
                children = []
                for o in opts:
                    c = clone(ref)
                    r = c.step(a, chooser=lambda kind_, opts_, o=o: o)
                    children.append((c, r))
                ties.append((i, a, children))

        next_refs, next_states, next_obs, next_expand = [], [], [], []
        if plain:
            first = self.stats["edges"]
            keys = np.asarray(
                jax.vmap(lambda j: jax.random.fold_in(jax.random.PRNGKey(2), j))(
                    np.arange(first, first + len(plain))
                )
            )
            self.stats["edges"] += len(plain)
            nxt, nobs, rewards, absorbing, done, _ = self.step(
                _take(states, [e[0] for e in plain]), [e[1] for e in plain], keys
            )
            for j, (_, _, child, reward, keep) in enumerate(plain):
                self.check_edge(child, reward, rewards[j], absorbing[j], done[j])
                next_refs.append(child)
                next_expand.append(keep)
            next_states.append(nxt)
            next_obs.append(nobs)
        if ties:
            parents = [e[0] for e in ties for _ in range(TIE_KEYS)]
            actions = [e[1] for e in ties for _ in range(TIE_KEYS)]
            keys = np.tile(self.tie_keys, (len(ties), 1))
            self.stats["edges"] += len(ties)
            nxt, nobs, rewards, absorbing, done, _ = self.step(_take(states, parents), actions, keys)
            rows = []
            for t, (_, _, children) in enumerate(ties):
                outcome = {}
                for r in range(t * TIE_KEYS, (t + 1) * TIE_KEYS):
                    rep = outcome.setdefault(tuple(nxt.alive[r]), r)
                    # keys with the same outcome give the same observation and flags
                    assert_equal(nobs[r], nobs[rep])
                    assert (done[r], rewards[r].tolist()) == (done[rep], rewards[rep].tolist())
                want = {tuple(c.alive): (c, rw) for c, rw in children}
                assert len(want) == len(children)
                assert set(outcome) == set(want), (set(outcome), set(want))
                for alive, r in outcome.items():
                    child, reward = want[alive]
                    self.check_edge(child, reward, rewards[r], absorbing[r], done[r])
                    next_refs.append(child)
                    next_expand.append(True)
                    rows.append(r)
                    self.stats["tie_outcomes"] += 1
            next_states.append(_take(nxt, rows))
            next_obs.append(nobs[rows])
        if not next_refs:
            return [], None, None, []
        return next_refs, _concat(next_states), np.concatenate(next_obs), next_expand

    def check_edge(self, child, reward, jax_reward, jax_absorbing, jax_done):
        assert_equal(jax_reward, reward)  # +-10 and 0, exact in float32
        assert bool(jax_done) == child.done
        assert_equal(jax_absorbing, np.full(self.n, child.absorbing))
        if child.done:
            self.stats[f"winner_{child.winner_team}"] += 1


TALK_BRANCHES = 2


@pytest.mark.slow
def test_three_players_one_werewolf():
    walker = Walker(3, 1)
    roots = walker.roots(num_keys=2048)
    assert len(roots) == 18  # 3! role deals x 3 first speakers
    stats = walker.walk(roots, talk_branches=TALK_BRANCHES, seed=0)
    print(dict(stats))
    assert stats["vote_tiebreak"] > 0
    assert stats["winner_0"] > 0 and stats["winner_1"] > 0


@pytest.mark.slow
def test_five_players_two_werewolves_sampled():
    """The smallest configuration with two werewolves, so with attack ties
    and a werewolf night order: one random line of play from each of about
    600 roots, every legal action along it checked, every tie-break outcome
    walked."""
    walker = Walker(5, 2)
    roots = walker.roots(num_keys=4096)
    assert len(roots) > 500  # of the 5!/2! x 2 x 5 = 600 possible
    stats = walker.walk(roots, talk_branches=1, act_branches=1, seed=1)
    print(dict(stats))
    assert stats["attack_tiebreak"] > 0 and stats["vote_tiebreak"] > 0
    assert stats["winner_0"] > 0 and stats["winner_1"] > 0
