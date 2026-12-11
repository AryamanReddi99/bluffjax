"""Exhaustive differential test: the JAX Bluff env against the plain-Python
reference (references/bluff_reference.py) on every node of the game tree of
tiny configurations.

For each configuration the roots are every deal the shuffle can produce with
every start player. They are taken from `env.reset` itself, not crafted: the
reset is run on a few thousand keys, which must produce exactly the deals and
start players expected from the deck (and no other state), at frequencies
matching the number of shuffles behind each deal. From every root the full
tree of legal action sequences is walked breadth first, the JAX env (one
vmapped step per tree level) and the reference in lockstep. At every node the
player to act, the legal actions and the observation must agree exactly, and
on every edge the rewards and the done / absorbing / truncated flags. As in
test_bluff_reference.py, after an end with a winner only the empty
legal-action mask is compared.

Every tiny configuration has cycles (a player caught lying takes the pile and
the position can repeat), so no horizon makes truncation unreachable; the
horizons are chosen so that both ends, a winner and a truncation, occur deep
in the tree. The walk also counts rule events and requires every rule to be
exercised: free leads, forced next ranks, lies, caught lies, failed
challenges, multi-card claims, winning on an unchallenged or a truthfully
challenged last claim, being caught lying on the last cards, and truncation.
"""

import collections
import copy
import itertools
import math

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.bluff_reference import (
    CHALLENGE,
    PHASE_CHALLENGE,
    PHASE_NAME_RANK,
    PHASE_PLAY,
    BluffReference,
)

# (config, expected node count). The node counts pin the tree size: a change
# in the rules that adds or removes branches shows up here even if both
# implementations change together.
CONFIGS = [
    # 1 card each, 1 card left over in the pile
    (dict(num_agents=2, num_decks=1, num_ranks=3, num_suits=1, horizon=20), 51384),
    # 2 cards each, multi-card claims
    (dict(num_agents=2, num_decks=1, num_ranks=2, num_suits=2, horizon=16), 21154),
    # 3 players: challengers polled in turn, 1 card left over
    (dict(num_agents=3, num_decks=1, num_ranks=2, num_suits=2, horizon=16), 5526),
]

RULE_EVENTS = (
    "free_lead",
    "forced_next_rank",
    "lie_played",
    "multi_card_claim",
    "caught_lie",
    "failed_challenge",
    "win_unchallenged",
    "win_challenged_truthful",
    "caught_on_last_cards",
    "truncation",
)


def expected_deals(cfg):
    """{(hands, pile): number of deck orders producing it} for the env's deal."""
    n, R, C = cfg["num_agents"], cfg["num_ranks"], cfg["num_suits"] * cfg["num_decks"]
    D = R * C
    per = D // n
    cards = [r for r in range(R) for _ in range(C)]
    out = collections.Counter()
    for perm in itertools.permutations(range(D)):
        hands = np.zeros((n, R), np.int64)
        for p in range(n):
            for i in perm[p * per : (p + 1) * per]:
                hands[p, cards[i]] += 1
        pile = np.zeros(R, np.int64)
        for i in perm[n * per :]:
            pile[cards[i]] += 1
        out[(hands.tobytes(), pile.tobytes())] += 1
    return out


def root_states(env, cfg, num_keys=4096):
    """One reset state per (deal, start player), found by running the reset.

    Checks that the reset produces exactly the expected (deal, start player)
    combinations, at the expected frequencies (multinomial, 5 sigma)."""
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), num_keys))
    states = jax.tree.map(np.asarray, states)
    expected = expected_deals(cfg)
    total = sum(expected.values())
    n = cfg["num_agents"]
    first = {}
    seen = collections.Counter()
    for i in range(num_keys):
        key = (
            states.agent_hands[i].astype(np.int64).tobytes(),
            states.pile_hand[i].astype(np.int64).tobytes(),
            int(states.start_player_idx[i]),
        )
        seen[key] += 1
        first.setdefault(key, i)
    want = {(h, p, s): c / total / n for (h, p), c in expected.items() for s in range(n)}
    assert set(seen) == set(want)
    for key, prob in want.items():
        sigma = math.sqrt(num_keys * prob * (1 - prob))
        assert abs(seen[key] - num_keys * prob) < 5 * sigma + 1, key
    roots = []
    for (h, p, s), i in sorted(first.items()):
        hands = np.frombuffer(h, np.int64).reshape(n, cfg["num_ranks"])
        pile = np.frombuffer(p, np.int64)
        roots.append((jax.tree.map(lambda x: x[i], states), hands, pile, s))
    return roots


def _bucket(size):
    return 1 << max(size - 1, 0).bit_length()


def _pad(tree, size):
    """Pad the leading axis to size by repeating row 0 (fewer recompiles)."""
    return jax.tree.map(
        lambda x: np.concatenate([x, np.repeat(x[:1], size - len(x), axis=0)]), tree
    )


def count_events(ref, action, events):
    """Rule events of taking `action` in `ref` (before the step is applied)."""
    if ref.phase == PHASE_CHALLENGE:
        empty = ref.hands[ref.claimant].sum() == 0
        if action == CHALLENGE:
            lie = ref.claimed_cards.sum() != ref.claimed_cards[ref.current_rank]
            events["caught_lie" if lie else "failed_challenge"] += 1
            if empty:
                events["caught_on_last_cards" if lie else "win_challenged_truthful"] += 1
        elif (ref.player + 1) % ref.num_agents == ref.claimant:
            events["win_unchallenged" if empty else "forced_next_rank"] += 1
    elif ref.phase == PHASE_PLAY and ref.picked.sum() + 1 == ref.claim_size:
        picked = ref.picked.copy()
        picked[ref._offset_to_rank(action)] += 1
        if picked[ref.current_rank] != ref.claim_size:
            events["lie_played"] += 1
        if ref.claim_size > 1:
            events["multi_card_claim"] += 1
    elif ref.phase == PHASE_NAME_RANK:
        events["free_lead"] += 1


def walk(cfg):
    """Walk every tree of cfg in lockstep; returns (nodes, events)."""
    env = make("bluff", **cfg)
    probe = BluffReference(**cfg)
    assert (env.obs_dim, env.action_dim) == (probe.obs_dim, probe.action_dim)
    step = jax.jit(jax.vmap(env.step_env, in_axes=(None, 0, 0)))
    avail = jax.jit(jax.vmap(env.get_avail_actions))
    obs_fn = jax.jit(jax.vmap(env.obs_from_state))
    key = jax.random.PRNGKey(0)

    refs, states = [], []
    for state, hands, pile, start in root_states(env, cfg):
        ref = BluffReference(**cfg)
        ref.reset_from_deal(hands, pile, start)
        refs.append(ref)
        states.append(state)
    states = jax.tree.map(lambda *xs: np.stack(xs), *states)
    obs = np.asarray(obs_fn(states))

    events = collections.Counter()
    nodes = 0
    while refs:
        size = len(refs)
        nodes += size
        masks = np.asarray(avail(_pad(states, _bucket(size))))[:size]
        players = states.current_player_idx
        parents, actions, children, child_rewards = [], [], [], []
        for i, ref in enumerate(refs):
            np.testing.assert_array_equal(masks[i], ref.legal_actions())
            if not ref.absorbing:
                np.testing.assert_array_equal(obs[i], ref.observation())
                assert int(players[i]) == ref.current_player()
            if ref.done:
                continue
            for a in np.flatnonzero(masks[i]):
                count_events(ref, a, events)
                child = copy.deepcopy(ref)
                child_rewards.append(child.step(a))
                parents.append(i)
                actions.append(a)
                children.append(child)
        if not children:
            break
        m = len(children)
        parent_states = jax.tree.map(lambda x: x[np.asarray(parents)], states)
        padded = _bucket(m)
        out = step(key, _pad(parent_states, padded), _pad(np.asarray(actions, np.int32), padded))
        states, obs, rewards, absorbing, done, info = jax.tree.map(
            lambda x: np.asarray(x)[:m], out
        )
        for j, child in enumerate(children):
            np.testing.assert_allclose(rewards[j], child_rewards[j], rtol=0, atol=1e-6)
            assert bool(done[j]) == child.done
            np.testing.assert_array_equal(absorbing[j], np.full(env.num_agents, child.absorbing))
            assert bool(info["truncated"][j]) == child.truncated
            events["truncation"] += child.truncated
        refs = children
    return nodes, events


@pytest.mark.parametrize(
    "config,expected_nodes",
    CONFIGS,
    ids=[f"n{c['num_agents']}_r{c['num_ranks']}_s{c['num_suits']}_h{c['horizon']}" for c, _ in CONFIGS],
)
def test_exhaustive_tree_matches_reference(config, expected_nodes):
    nodes, events = walk(config)
    print(f"{config}: {nodes} nodes, events {dict(events)}")
    missing = [e for e in RULE_EVENTS if events[e] == 0]
    assert not missing, missing
    assert nodes == expected_nodes
