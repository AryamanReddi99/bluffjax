"""Exhaustive differential test: the JAX Werewolf env against the plain-Python
reference (references/werewolf_reference.py) on game trees.

Roots: every role deal with every seat drawn for the first speaker. They are
taken from `env.reset` itself, not crafted: the reset is run on a few
thousand keys, which must produce exactly the expected combinations. From
every root the tree is walked breadth first, the JAX env (one vmapped step
per tree level) and the reference in lockstep; at every node the player to
act, the legal actions and the observation must agree exactly, and on every
edge the rewards, the done / absorbing flags and who is alive. As in
test_werewolf_reference.py, after the game has ended only the empty
legal-action mask is compared.

Tie-breaks. The reference takes them from a chooser and the JAX env from the
step's rng. Every edge is first stepped in the reference with a chooser that
records the tied options. An edge without a tie is stepped in the JAX env
with two keys, which must give the same outcome (so an unexpected use of
randomness shows up). An edge with a tie becomes one child per option in the
reference, and is stepped in the JAX env with TIE_KEYS keys; the distinct
outcomes, told apart by who is alive, must be exactly the reference's
children, and every outcome is then walked further.

Branching. With 4 players (one werewolf, one day) the whole tree is walked,
with hidden and with visible votes: every deal, first seat, check, kill,
report, vote and tie-break outcome. The larger games (5 to 8 players, one and
two werewolves, hidden and visible votes, with and without revealed roles)
have trees that are too large; from
each root one random line of play is followed, with every legal action along
it stepped and checked and every tie-break outcome (of the werewolves' kill
and of the vote) checked.
"""

import copy
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.werewolf_reference import (
    SEER,
    VILLAGER,
    WEREWOLF,
    WerewolfReference,
)

TIE_KEYS = 64


def expected_roots(n: int, werewolves: int) -> set[tuple[tuple[int, ...], int]]:
    """Every (roles, first seat) the reset can draw."""
    out = set()
    for pack in itertools.combinations(range(n), werewolves):
        for seer in set(range(n)) - set(pack):
            roles = [VILLAGER] * n
            roles[seer] = SEER
            for werewolf in pack:
                roles[werewolf] = WEREWOLF
            for first in range(n):
                out.add((tuple(roles), first))
    return out


def root_states(env, num_keys: int):
    """One reset state per root, found by running the reset: the batched
    (numpy) states and the references."""
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), num_keys))
    states = jax.tree.map(np.asarray, states)
    found = {}
    for i in range(num_keys):
        found.setdefault(
            (tuple(states.roles[i].tolist()), int(states.start_player_idx[i])), i
        )
    assert set(found) == expected_roots(env.num_agents, env.num_werewolves)
    index = np.array(sorted(found.values()))
    refs = []
    for i in index:
        ref = WerewolfReference(
            num_agents=env.num_agents,
            num_werewolves=env.num_werewolves,
            visible_votes=env.visible_votes,
            reveal_roles=env.reveal_roles,
        )
        ref.reset_from_deal(states.roles[i].tolist(), int(states.start_player_idx[i]))
        refs.append(ref)
    return jax.tree.map(lambda x: x[index], states), refs


def walk(config: tuple[int, int, bool, bool], lines: bool, seed: int = 0) -> dict:
    """Walks the game trees of config = (num_agents, num_werewolves,
    visible_votes, reveal_roles) from every root (see the module docstring);
    lines: follow one random child per node instead of all of them."""
    n, werewolves, visible, reveal = config
    env = make(
        "werewolf",
        num_agents=n,
        num_werewolves=werewolves,
        visible_votes=visible,
        reveal_roles=reveal,
    )
    vobs = jax.jit(jax.vmap(env.obs_from_state))
    vavail = jax.jit(jax.vmap(env.get_avail_actions))
    vstep = jax.jit(jax.vmap(env.step_env))
    rng = np.random.default_rng(seed)
    states, refs = root_states(env, 40 * len(expected_roots(n, werewolves)))
    stats = dict(
        nodes=0, edges=0, ties=0, kill_ties=0, games=0, winners=set(), depth=0,
        roots=len(refs),
    )

    while refs:
        stats["nodes"] += len(refs)
        stats["depth"] += 1
        obs = np.asarray(vobs(states))
        avail = np.asarray(vavail(states))
        parents, actions = [], []
        for i, ref in enumerate(refs):
            np.testing.assert_array_equal(avail[i], ref.legal_actions())
            assert bool(states.done[i]) == ref.done
            if ref.done:
                stats["games"] += 1
                stats["winners"].add(ref.winner_team)
                continue
            np.testing.assert_array_equal(obs[i], ref.observation())
            assert int(states.current_player_idx[i]) == ref.current_player()
            for a in np.flatnonzero(avail[i]):
                parents.append(i)
                actions.append(int(a))
        if not parents:
            break
        stats["edges"] += len(parents)

        # The reference's children: [(tied option or None, child, rewards)]
        variants = []
        for i, a in zip(parents, actions):
            seen = []

            def recording(kind: str, options: list[int]) -> int:
                assert kind in ("kill_tiebreak", "vote_tiebreak")
                stats["kill_ties"] += kind == "kill_tiebreak"
                seen.append(list(options))
                return options[0]

            child = copy.deepcopy(refs[i])
            reward = child.step(a, chooser=recording)
            if not seen:
                variants.append([(None, child, reward)])
                continue
            (options,) = seen
            stats["ties"] += 1
            tied = []
            for option in options:
                child = copy.deepcopy(refs[i])
                reward = child.step(a, chooser=lambda kind, opts, o=option: o)
                tied.append((option, child, reward))
            variants.append(tied)

        # The JAX env: 2 keys for an edge without a tie, TIE_KEYS with one
        num_keys = np.array([2 if len(v) == 1 else TIE_KEYS for v in variants])
        edge = np.repeat(np.arange(len(parents)), num_keys)
        keys = jax.random.split(jax.random.PRNGKey(rng.integers(1 << 30)), len(edge))
        batch = jax.tree.map(lambda x: jnp.asarray(x[np.asarray(parents)[edge]]), states)
        out, _, reward, absorbing, done, _ = vstep(
            keys, batch, jnp.asarray(np.asarray(actions)[edge])
        )
        out = jax.tree.map(np.asarray, out)
        reward, absorbing, done = map(np.asarray, (reward, absorbing, done))
        start = np.concatenate([[0], np.cumsum(num_keys)])

        next_index, next_refs = [], []
        for e, tied in enumerate(variants):
            rows = np.arange(start[e], start[e + 1])
            alive = out.alive[rows]
            children = []
            for option, child, ref_reward in tied:
                match = rows[(alive == np.asarray(child.alive)).all(axis=1)]
                assert len(match) > 0, "an outcome of the reference never happened"
                np.testing.assert_allclose(
                    reward[match],
                    np.broadcast_to(ref_reward, reward[match].shape),
                    rtol=0,
                    atol=1e-6,
                )
                assert (done[match] == child.done).all()
                assert (absorbing[match] == child.absorbing).all()
                children.append((match[0], child))
            # every JAX outcome is one of the reference's
            matched = sum((alive == np.asarray(c.alive)).all(axis=1).sum() for _, c in children)
            assert matched == len(rows)
            if lines:
                continue
            for row, child in children:
                next_index.append(row)
                next_refs.append(child)
        if lines:
            # one random child (edge and tie-break outcome) per parent
            by_parent: dict[int, list[int]] = {}
            for e, i in enumerate(parents):
                by_parent.setdefault(i, []).append(e)
            for edges in by_parent.values():
                e = int(rng.choice(edges))
                rows = np.arange(start[e], start[e + 1])
                option, child, _ = variants[e][int(rng.integers(len(variants[e])))]
                match = rows[(out.alive[rows] == np.asarray(child.alive)).all(axis=1)]
                next_index.append(match[0])
                next_refs.append(child)
        states = jax.tree.map(lambda x: x[np.asarray(next_index)], out)
        refs = next_refs
    return stats


@pytest.mark.parametrize("visible", [False, True])
def test_four_players_whole_tree(visible):
    stats = walk((4, 1, visible, False), lines=False)
    # night (seer, werewolf), up to two claim turns, three votes, end
    assert stats["depth"] == make("werewolf", num_agents=4).horizon + 1
    assert stats["winners"] == {0, 1}
    assert stats["ties"] > 0 and stats["games"] > 10_000


@pytest.mark.parametrize(
    "config",
    [
        (5, 1, False, False),
        (6, 1, False, False),
        (7, 1, False, False),
        (6, 1, True, False),
        (6, 2, False, False),
        (7, 2, True, False),
        (8, 2, False, False),
        (8, 2, True, False),
        (6, 1, False, True),
        (8, 2, True, True),
    ],
    ids=str,
)
def test_random_lines_from_every_root(config):
    n, werewolves, _, _ = config
    stats = walk(config, lines=True, seed=n + werewolves)
    assert stats["games"] == stats["roots"] and stats["winners"] == {0, 1}
    assert stats["ties"] > 0 and stats["edges"] > 3 * stats["nodes"]
    assert (stats["kill_ties"] > 0) == (werewolves > 1)
