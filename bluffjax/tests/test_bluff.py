"""Checks for the Bluff environment and the Bluff training code.

- crafted claims: the zero-sum reward by cards held when a player goes out,
  the cut-off at the step limit, caught lies and truthful claims, free leads,
  claims built one card at a time, the observation while a claim is built,
  public information and what each player records of the other hands;
- random games against a step-by-step reference of the rules and of the
  documented observation layout, card conservation, legal-action masks and
  rewards;
- seat rotation: shifting every per-player field by k seats shifts the next
  state and the rewards by k and leaves the observation unchanged;
- the training targets (selfplay_common.per_player_gae and
  per_player_q_lambda_targets) against a brute-force per-player reference,
  strict checkpoint loading (run_utils.load_params) and the evaluation's
  win/loss/draw accounting (selfplay_common.bluff_game).
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bluffjax import make
from bluffjax.environments.bluff.bluff import (
    CHALLENGE,
    MAX_CLAIM,
    NAME_RANK,
    PLAY,
    PLAYED_SINCE_CAP,
    BluffState,
)

KEY = jax.random.PRNGKey(0)


@pytest.fixture(scope="module")
def env2():
    return make("bluff", num_agents=2, horizon=200)


@pytest.fixture(scope="module")
def env3():
    return make("bluff", num_agents=3, horizon=200)


_JIT = {}


def _jit(env, name):
    if (id(env), name) not in _JIT:
        _JIT[(id(env), name)] = jax.jit(getattr(env, name))
    return _JIT[(id(env), name)]


def step(env, state, action):
    return _jit(env, "step_env")(KEY, state, jnp.int32(action))


def obs_of(env, state):
    return np.asarray(_jit(env, "obs_from_state")(state))


def mask_of(env, state):
    return np.asarray(_jit(env, "get_avail_actions")(state))


def card(env, offset=0):
    """The action that puts down a card of rank offset `offset`."""
    return env.play_action_start + offset


def play(env, state, actions):
    """The state after `actions`, none of which ends the game."""
    for action in actions:
        assert mask_of(env, state)[action], action
        state, _, r, _, done, _ = step(env, state, action)
        assert np.all(np.asarray(r) == 0) and not done
    return state


def counts(d, num_ranks=13):
    c = np.zeros(num_ranks, np.float32)
    for rank, n in d.items():
        c[rank] = n
    return c


def state_with(env, hands, pile, **fields):
    """A reset state with the given hands and pile (all cards accounted for)."""
    state, _ = env.reset(KEY)
    hands = np.asarray(hands, np.float32)
    pile = np.asarray(pile, np.float32)
    assert (hands.sum(0) + pile == env.cards_per_rank).all()
    state = state.replace(
        agent_hands=jnp.asarray(hands),
        agent_hand_sizes=jnp.asarray(hands.sum(1), jnp.int32),
        pile_hand=jnp.asarray(pile),
        pile_size=jnp.int32(pile.sum()),
    )
    return state.replace(
        **{k: jnp.asarray(v, getattr(state, k).dtype) for k, v in fields.items()}
    )


def two_player_endgame(env, own, pile, current_rank=4, **fields):
    """Player 0 to claim (rank current_rank required) holding `own`; player 1
    holds the rest of the deck except `pile`."""
    own, pile = counts(own), counts(pile)
    other = env.cards_per_rank - own - pile
    return state_with(
        env,
        [own, other],
        pile,
        pile_claims=counts({(current_rank - 1) % 13: pile.sum()}),
        phase=PLAY,
        current_player_idx=0,
        start_player_idx=1,
        challenge_target_idx=0,
        has_current_rank=True,
        current_rank=current_rank,
        claim_rank=current_rank,
        free_lead=False,
        **fields,
    )


def obs_blocks(env):
    """Slices of the observation, from the layout in bluff.py's docstring."""
    n, R, C, d = env.num_agents, env.num_ranks, env.cards_per_rank, env.deck_size
    sizes = [
        ("hand", C * R),
        ("claim_cards", C * R),
        ("pile_claims", (C + 1) * R),
        ("own_pile", C * R),
        ("pile_size", d),
        ("hand_sizes", n * d),
        ("claim_size", MAX_CLAIM),
        ("claimant", n),
        ("phase", 3),
        ("free_lead", 1),
        ("revealed", C * R),
        ("challenger", n),
        ("challenged", n),
        ("challenge_lie", 1),
        ("known_cards", (n - 1) * C * R),
        ("played_since", (n - 1) * PLAYED_SINCE_CAP),
    ]
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    assert start == env.obs_dim and out == env.obs_blocks
    return out


def rank_thermo(c, levels=4):
    """Level-major thermometer of per-rank (offset-indexed) counts."""
    c = np.asarray(c)
    return (np.arange(levels)[:, None] < c[None, :]).astype(np.float32).reshape(-1)


def thermo(x, length):
    return (np.arange(length) < x).astype(np.float32)


def shares(hand_sizes):
    """The reward of every player at the end of a game."""
    hand_sizes = np.asarray(hand_sizes, np.float32)
    return 1.0 - len(hand_sizes) * hand_sizes / hand_sizes.sum()


# =============================================================================
# Crafted claims
# =============================================================================


def test_obs_size(env2, env3):
    assert env2.obs_dim == 504 and env3.obs_dim == 619
    assert env2.action_dim == env3.action_dim == 29
    assert (env2.play_action_start, env2.stop_action) == (13, 26)
    assert (env2.challenge_action, env2.pass_action) == (27, 28)
    for env in (env2, env3):
        _, obs = env.reset(KEY)
        assert obs.shape == (env.obs_dim,)
        obs_blocks(env)
    small = make("bluff", num_agents=3, num_ranks=5)
    assert (small.obs_dim, small.action_dim) == (259, 13)


def test_goes_out_when_last_claim_is_not_challenged(env2):
    """+1 / -1 is paid once, when the last claim is resolved, not while it waits."""
    state = two_player_endgame(env2, own={4: 1}, pile={2: 2})
    assert mask_of(env2, state).nonzero()[0].tolist() == [card(env2)]
    state, _, r, absorbing, done, info = step(env2, state, card(env2))  # the 4
    # the last card completes the claim without a stop
    assert int(state.phase) == CHALLENGE and int(state.current_player_idx) == 1
    assert int(state.agent_hand_sizes[0]) == 0 and int(state.claim_size) == 1
    # The hand is empty, but the claim can still be challenged.
    assert np.all(np.asarray(r) == 0) and not done and not np.asarray(absorbing).any()
    assert not np.asarray(info["game_winner"]).any()
    assert mask_of(env2, state).nonzero()[0].tolist() == [
        env2.challenge_action, env2.pass_action
    ]
    _, _, r, absorbing, done, info = step(env2, state, env2.pass_action)
    np.testing.assert_array_equal(np.asarray(r), [1.0, -1.0])
    assert done and np.asarray(absorbing).all() and not info["step_limit"]
    np.testing.assert_array_equal(np.asarray(info["game_winner"]), [True, False])


def test_goes_out_when_truthful_last_claim_is_challenged(env2):
    state = two_player_endgame(env2, own={4: 1}, pile={2: 2})
    state = play(env2, state, [card(env2)])
    state, _, r, absorbing, done, info = step(env2, state, env2.challenge_action)
    # the claim was true: the challenger picks up the pile (2 + 1 cards)
    np.testing.assert_array_equal(np.asarray(r), [1.0, -1.0])
    assert done and np.asarray(absorbing).all()
    np.testing.assert_array_equal(np.asarray(info["game_winner"]), [True, False])
    assert int(info["challenge_status"]) == 0


def test_caught_lie_on_last_card_pays_nothing(env2):
    """Caught lying with the last card: pick up the pile, no reward, play goes on."""
    state = two_player_endgame(env2, own={5: 1}, pile={2: 2})
    assert mask_of(env2, state).nonzero()[0].tolist() == [card(env2, 1)]
    state = play(env2, state, [card(env2, 1)])  # the 5 as a 4: a lie
    state, obs, r, absorbing, done, info = step(env2, state, env2.challenge_action)
    assert np.all(np.asarray(r) == 0)
    assert not done and not np.asarray(absorbing).any()
    assert not np.asarray(info["game_winner"]).any() and int(info["challenge_status"]) == 1
    np.testing.assert_array_equal(np.asarray(state.agent_hands[0]), counts({2: 2, 5: 1}))
    assert int(state.pile_size) == 0 and not np.asarray(state.pile_claims).any()
    assert not np.asarray(state.pile_own).any()
    # The challenger makes the next claim, a free lead.
    assert int(state.current_player_idx) == 1 and int(state.phase) == NAME_RANK
    assert bool(state.free_lead)
    assert mask_of(env2, state).nonzero()[0].tolist() == list(range(13))
    # Everyone sees the turned-over card, who challenged whom and that it was
    # a lie; the challenger (seat 0 of its own observation) has seen the 5
    # go back to the claimant's hand.
    obs = np.asarray(obs)
    b = obs_blocks(env2)
    np.testing.assert_array_equal(obs[b["revealed"]], rank_thermo(counts({1: 1})))
    np.testing.assert_array_equal(obs[b["challenger"]], [1.0, 0.0])
    np.testing.assert_array_equal(obs[b["challenged"]], [0.0, 1.0])
    assert obs[b["challenge_lie"]][0] == 1.0 and obs[b["free_lead"]][0] == 1.0
    np.testing.assert_array_equal(obs[b["known_cards"]], rank_thermo(counts({1: 1})))
    assert not obs[b["played_since"]].any()


def test_uncaught_lie_on_last_card_goes_out(env2):
    state = two_player_endgame(env2, own={5: 1}, pile={2: 2})
    state = play(env2, state, [card(env2, 1)])
    _, _, r, absorbing, done, info = step(env2, state, env2.pass_action)
    np.testing.assert_array_equal(np.asarray(r), [1.0, -1.0])
    assert done and np.asarray(absorbing).all()
    np.testing.assert_array_equal(np.asarray(info["game_winner"]), [True, False])


def test_the_others_are_paid_by_the_cards_they_hold(env3):
    """Player 1 goes out; players 0 and 2 hold 4 and 45 of the 49 cards left
    in hands (the pile's two count for nobody)."""
    hands = np.zeros((3, 13), np.float32)
    hands[1] = counts({7: 1})
    hands[0] = counts({3: 4})
    pile = counts({5: 2})
    hands[2] = env3.cards_per_rank - hands[0] - hands[1] - pile
    state = state_with(
        env3, hands, pile, phase=PLAY, current_player_idx=1, challenge_target_idx=1,
        has_current_rank=True, current_rank=7, claim_rank=7, free_lead=False,
    )
    state = play(env3, state, [card(env3), env3.pass_action])
    _, _, r, absorbing, done, info = step(env3, state, env3.pass_action)
    np.testing.assert_allclose(np.asarray(r), [1 - 3 * 4 / 49, 1.0, 1 - 3 * 45 / 49], atol=1e-6)
    np.testing.assert_allclose(np.asarray(r), shares([4, 0, 45]), atol=1e-6)
    assert abs(float(np.asarray(r).sum())) < 1e-6
    assert done and np.asarray(absorbing).all()
    np.testing.assert_array_equal(np.asarray(info["game_winner"]), [False, True, False])


def _three_player_claim(env3, played):
    """Player 1 claims 7s putting down `played`; returns the state after the claim."""
    hands = np.zeros((3, 13), np.float32)
    hands[1] = counts({7: 3, 2: 1, 9: 2})
    hands[0] = counts({7: 1, 3: 4})
    pile = counts({5: 2, 6: 1})
    hands[2] = env3.cards_per_rank - hands[0] - hands[1] - pile
    state = state_with(
        env3,
        hands,
        pile,
        pile_claims=counts({5: 2, 6: 1}),
        phase=PLAY,
        current_player_idx=1,
        challenge_target_idx=1,
        has_current_rank=True,
        current_rank=7,
        claim_rank=7,
        free_lead=False,
    )
    state = play(
        env3, state, [card(env3, (rank - 7) % 13) for rank in played] + [env3.stop_action]
    )
    assert int(state.phase) == CHALLENGE and int(state.current_player_idx) == 2
    assert int(state.pile_size) == 3 + len(played)
    assert float(state.pile_claims[7]) == len(played)
    assert int(state.claim_size) == len(played)
    return state


def played_counts(played):
    return counts({rank: played.count(rank) for rank in played})


@pytest.mark.parametrize("played,lie", [((7, 7, 2), True), ((7, 7, 7), False)])
def test_challenge_outcome(env3, played, lie):
    """The second challenger in turn order challenges a three-card claim."""
    state = _three_player_claim(env3, played)
    state = play(env3, state, [env3.pass_action])  # player 2 passes
    assert int(state.current_player_idx) == 0
    pile = np.asarray(state.pile_hand)
    hands_before = np.asarray(state.agent_hands)
    state, _, r, absorbing, done, info = step(env3, state, env3.challenge_action)
    loser, winner = (1, 0) if lie else (0, 1)
    assert np.all(np.asarray(r) == 0)  # only the end of the game pays
    assert not done and not np.asarray(info["game_winner"]).any()
    np.testing.assert_array_equal(
        np.asarray(state.agent_hands[loser]), hands_before[loser] + pile
    )
    assert int(state.current_player_idx) == winner and int(state.phase) == NAME_RANK
    assert int(state.challenger_idx) == 0 and int(state.challenged_idx) == 1
    assert bool(state.challenge_lie) == lie
    np.testing.assert_array_equal(np.asarray(state.challenge_hand), played_counts(played))
    # The other two players saw the three cards go to the loser: turned over
    # (and, for the claimant, its own cards in the pile). Nobody knows the
    # three cards the pile started with.
    known = np.zeros((3, 3, 13), np.float32)
    for observer in range(3):
        if observer != loser:
            known[observer, loser] = played_counts(played)
    np.testing.assert_array_equal(np.asarray(state.known_cards), known)
    assert not np.asarray(state.played_since).any()
    # cards stay in the deck
    total = np.asarray(state.agent_hands).sum(0) + np.asarray(state.pile_hand)
    np.testing.assert_array_equal(total, np.full(13, 4.0))


def test_nobody_challenges(env3):
    state = _three_player_claim(env3, (7, 2, 9))
    np.testing.assert_array_equal(
        np.asarray(state.pile_own), [counts({}), played_counts((7, 2, 9)), counts({})]
    )
    state, *_ = step(env3, state, env3.pass_action)
    state, _, r, _, done, info = step(env3, state, env3.pass_action)
    assert np.all(np.asarray(r) == 0)
    assert not done and int(info["challenge_status"]) == 2
    assert int(state.current_player_idx) == 2 and int(state.phase) == PLAY
    assert int(state.current_rank) == 8 and int(state.claim_rank) == 8
    assert not bool(state.free_lead)
    assert int(state.pile_size) == 6 and int(state.claim_size) == 0
    assert not np.asarray(state.claim_hand).any()
    # nobody has seen a card enter a hand
    assert not np.asarray(state.known_cards).any()
    assert not np.asarray(state.played_since).any()


def test_free_lead_can_claim_any_rank_and_lie_with_one_card(env2):
    """At a free lead the claimed rank is named first, independently of the cards."""
    own = counts({0: 2, 1: 1})
    state = state_with(
        env2,
        [own, 4.0 - own],
        np.zeros(13),
        phase=NAME_RANK,
        current_player_idx=0,
        challenge_target_idx=0,
        has_current_rank=False,
        free_lead=True,
    )
    assert mask_of(env2, state).nonzero()[0].tolist() == list(range(13))
    state, *_ = step(env2, state, 9)  # no reference rank yet: offset = rank
    assert int(state.phase) == PLAY and int(state.current_rank) == 9
    assert int(state.claim_rank) == 9
    # offsets are relative to the named rank: 4 -> rank 0, 5 -> rank 1; no
    # stop before the first card
    assert mask_of(env2, state).nonzero()[0].tolist() == [card(env2, 4), card(env2, 5)]
    state, *_ = step(env2, state, card(env2, 4))  # a 0, claimed as a 9
    assert int(state.phase) == PLAY and float(state.pile_claims[9]) == 0.0
    assert mask_of(env2, state).nonzero()[0].tolist() == [
        card(env2, 4), card(env2, 5), env2.stop_action
    ]
    state, *_ = step(env2, state, env2.stop_action)
    assert int(state.phase) == CHALLENGE and float(state.pile_claims[9]) == 1.0
    state, _, r, _, done, _ = step(env2, state, env2.challenge_action)
    assert np.all(np.asarray(r) == 0) and not done
    assert bool(state.challenge_lie)
    assert int(state.challenged_idx) == 0 and int(state.challenger_idx) == 1
    # the next free lead names its rank relative to the challenged one (9)
    assert int(state.current_player_idx) == 1 and int(state.phase) == NAME_RANK
    state, *_ = step(env2, state, 3)
    assert int(state.current_rank) == 12


def test_free_lead_truthful_claim(env2):
    own = counts({0: 2, 1: 1})
    state = state_with(
        env2,
        [own, 4.0 - own],
        np.zeros(13),
        phase=NAME_RANK,
        current_player_idx=0,
        challenge_target_idx=0,
        has_current_rank=False,
        free_lead=True,
    )
    state = play(env2, state, [0, card(env2), card(env2), env2.stop_action])
    state, _, r, _, done, _ = step(env2, state, env2.challenge_action)
    assert np.all(np.asarray(r) == 0)
    assert not bool(state.challenge_lie)
    # the challenger picked up the two 0s
    assert float(state.agent_hands[1, 0]) == 4.0
    np.testing.assert_array_equal(np.asarray(state.known_cards[0, 1]), counts({0: 2}))
    assert int(state.current_player_idx) == 0  # the claimant leads again


def test_fourth_card_completes_the_claim(env2):
    state = two_player_endgame(env2, own={4: 3, 7: 2, 11: 1}, pile={3: 2})
    state = play(env2, state, [card(env2), card(env2), card(env2)])
    assert int(state.phase) == PLAY and float(state.pile_claims[4]) == 0.0
    state = play(env2, state, [card(env2, 3)])  # a 7
    assert int(state.phase) == CHALLENGE and int(state.claim_size) == 4
    assert float(state.pile_claims[4]) == 4.0
    np.testing.assert_array_equal(np.asarray(state.claim_hand), counts({4: 3, 7: 1}))


def test_step_limit_cuts_the_game_off(env2):
    """A game still going at the step limit is done without being absorbing
    and pays nothing, whatever the hands are."""
    horizon = env2.horizon
    state = two_player_endgame(
        env2, own={4: 3, 7: 2, 11: 1}, pile={3: 2}, timestep=horizon - 1
    )
    _, obs, r, absorbing, done, info = step(env2, state, card(env2))
    assert done and info["step_limit"] and not np.asarray(absorbing).any()
    assert not np.asarray(info["game_winner"]).any()
    np.testing.assert_array_equal(np.asarray(r), [0.0, 0.0])
    # A claimant whose last card is on the pile has not gone out yet.
    state = two_player_endgame(env2, own={5: 1}, pile={2: 2}, timestep=horizon - 1)
    _, _, r, absorbing, done, info = step(env2, state, card(env2, 1))
    assert done and info["step_limit"] and not np.asarray(absorbing).any()
    assert not np.asarray(info["game_winner"]).any()
    np.testing.assert_array_equal(np.asarray(r), [0.0, 0.0])
    # A player who goes out on the last step has gone out.
    state = two_player_endgame(env2, own={4: 1}, pile={2: 2})
    state = play(env2, state, [card(env2)])
    state = state.replace(timestep=horizon - 1)
    _, _, r, absorbing, done, info = step(env2, state, env2.pass_action)
    assert done and not info["step_limit"] and np.asarray(absorbing).all()
    np.testing.assert_array_equal(np.asarray(r), [1.0, -1.0])
    np.testing.assert_array_equal(np.asarray(info["game_winner"]), [True, False])


def test_obs_does_not_depend_on_the_timestep(env2):
    state, _ = env2.reset(KEY)
    obs = obs_of(env2, state)
    for timestep in (1, 100, 199):
        np.testing.assert_array_equal(
            obs_of(env2, state.replace(timestep=timestep)), obs
        )


def test_obs_changes_while_the_claim_is_built(env2):
    own = counts({4: 3, 7: 2, 11: 1})
    pile = counts({3: 2})
    state = two_player_endgame(env2, own={4: 3, 7: 2, 11: 1}, pile={3: 2})
    b = obs_blocks(env2)
    seen = [obs_of(env2, state)]
    assert not seen[0][b["claim_size"]].any() and not seen[0][b["claim_cards"]].any()
    for offset in (0, 3):  # a 4, then a 7 (a lie)
        state, obs, *_ = step(env2, state, card(env2, offset))
        seen.append(np.asarray(obs))
    for a, c in zip(seen, seen[1:]):
        assert not np.array_equal(a, c)
    down = counts({0: 1, 3: 1})  # offsets from the claimed rank 4
    np.testing.assert_array_equal(seen[2][b["claim_cards"]], rank_thermo(down))
    np.testing.assert_array_equal(seen[2][b["own_pile"]], rank_thermo(down))
    np.testing.assert_array_equal(seen[2][b["hand"]], rank_thermo(np.roll(own, -4) - down))
    np.testing.assert_array_equal(seen[2][b["claim_size"]], [1, 1, 0, 0])
    # the cards go to the pile as they are put down
    np.testing.assert_array_equal(
        seen[2][b["hand_sizes"]][:52], thermo(own.sum() - 2, 52)
    )
    np.testing.assert_array_equal(
        seen[2][b["hand_sizes"]][52:], thermo(52 - own.sum() - pile.sum(), 52)
    )
    np.testing.assert_array_equal(seen[2][b["pile_size"]], thermo(4, 52))
    # the claim is not among the pile's claims until it is complete: only
    # the two 3s claimed before (offset 12 from the claimed rank 4)
    np.testing.assert_array_equal(
        seen[2][b["pile_claims"]], rank_thermo(counts({12: 2}), 5)
    )
    # after the stop the opponent sees the claim, not the cards
    state, obs, *_ = step(env2, state, env2.stop_action)
    obs = np.asarray(obs)
    assert int(state.phase) == CHALLENGE
    assert not obs[b["claim_cards"]].any() and not obs[b["own_pile"]].any()
    np.testing.assert_array_equal(obs[b["claim_size"]], [1, 1, 0, 0])
    np.testing.assert_array_equal(obs[b["claimant"]], [0, 1])
    np.testing.assert_array_equal(
        obs[b["pile_claims"]], rank_thermo(counts({0: 2, 12: 2}), 5)
    )
    np.testing.assert_array_equal(
        obs[b["hand_sizes"]][52:], thermo(own.sum() - 2, 52)
    )


def test_pile_claims_show_more_claims_than_cards_of_a_rank(env2):
    """The fifth level: more cards of a rank claimed than the deck has."""
    b = obs_blocks(env2)
    state = two_player_endgame(env2, own={4: 3, 7: 2}, pile={3: 2})
    for claimed, level in ((4, 4), (5, 5), (9, 5)):
        obs = obs_of(env2, state.replace(pile_claims=jnp.asarray(counts({6: claimed}))))
        block = obs[b["pile_claims"]].reshape(5, 13)
        np.testing.assert_array_equal(block[:, 2], thermo(level, 5))  # 6 is offset 2
        assert block.sum() == level


def test_known_cards_and_played_since(env3):
    """Five claims of three players, followed by hand (ranks are absolute):
        A  p1 claims three 7s with 7, 7, 2; p0 challenges: p1 picks up
        B  p0 leads two 3s (true); nobody challenges
        C  p1 claims a 4 with a 7; nobody challenges
        D  p2 claims a 5 (true); nobody challenges
        E  p0 claims a 6 with a 3; nobody challenges
        F  p1 claims two 7s (true); p2 challenges and picks up the pile."""
    state = _three_player_claim(env3, (7, 7, 2))
    challenge, passes, stop = env3.challenge_action, env3.pass_action, env3.stop_action
    state = play(env3, state, [passes, challenge])  # A
    known = np.zeros((3, 3, 13), np.float32)
    known[0, 1] = known[2, 1] = counts({7: 2, 2: 1})
    np.testing.assert_array_equal(np.asarray(state.known_cards), known)

    # B: p0's two 3s are not seen leaving its hand, and nobody had seen
    # cards enter it: nothing to count
    state = play(env3, state, [(3 - 7) % 13, card(env3), card(env3), stop, passes, passes])
    np.testing.assert_array_equal(np.asarray(state.known_cards), known)
    assert not np.asarray(state.played_since).any()

    # C: one card of p1's has left its hand unseen
    state = play(env3, state, [card(env3, 3), stop, passes, passes])
    since = np.zeros((3, 3), np.int32)
    since[0, 1] = since[2, 1] = 1
    np.testing.assert_array_equal(np.asarray(state.known_cards), known)
    np.testing.assert_array_equal(np.asarray(state.played_since), since)

    state = play(env3, state, [card(env3), stop, passes, passes])  # D
    state = play(env3, state, [card(env3, (3 - 6) % 13), stop, passes, passes])  # E
    np.testing.assert_array_equal(np.asarray(state.played_since), since)
    np.testing.assert_array_equal(
        np.asarray(state.pile_own), [counts({3: 3}), counts({7: 1}), counts({5: 1})]
    )

    # F: the two 7s turned over leave what p0 and p2 know of p1's hand, and
    # go with the pile to p2: p0 knows them and its own three 3s; p1 its
    # own three 7s (the two turned over among them)
    state = play(env3, state, [card(env3), card(env3), stop, challenge])
    known[0, 1] = known[2, 1] = counts({2: 1})
    known[0, 2] = counts({3: 3, 7: 2})
    known[1, 2] = counts({7: 3})
    np.testing.assert_array_equal(np.asarray(state.known_cards), known)
    np.testing.assert_array_equal(np.asarray(state.played_since), since)
    assert not np.asarray(state.pile_own).any()
    np.testing.assert_array_equal(
        np.asarray(state.agent_hands[2]),
        counts({0: 4, 1: 4, 2: 3, 3: 3, 4: 4, 5: 2, 6: 3, 7: 3, 8: 4, 9: 2, 10: 4, 11: 4, 12: 4}),
    )

    # p1 leads next (reference rank 7): seat 1 is p2, seat 2 is p0
    assert int(state.current_player_idx) == 1 and int(state.current_rank) == 7
    b = obs_blocks(env3)
    obs = obs_of(env3, state)
    np.testing.assert_array_equal(
        obs[b["known_cards"]],
        np.concatenate([rank_thermo(counts({0: 3})), rank_thermo(counts({}))]),
    )
    assert not obs[b["played_since"]].any()
    # p0's view: seat 1 is p1 (a 2, offset 8, and one card put down since),
    # seat 2 is p2 (three 3s, offset 9, and two 7s)
    obs = obs_of(env3, state.replace(current_player_idx=jnp.int32(0)))
    np.testing.assert_array_equal(
        obs[b["known_cards"]],
        np.concatenate(
            [rank_thermo(counts({8: 1})), rank_thermo(counts({9: 3, 0: 2}))]
        ),
    )
    np.testing.assert_array_equal(
        obs[b["played_since"]],
        np.concatenate([thermo(1, PLAYED_SINCE_CAP), thermo(0, PLAYED_SINCE_CAP)]),
    )


def test_known_cards_after_a_challenge(env2):
    """The cards turned over leave what was known of the claimant's hand
    (with the count of cards put down since, once nothing is known), and
    come back to it if the claim was a lie."""
    state = two_player_endgame(env2, own={4: 2, 7: 2}, pile={3: 2})
    known = np.zeros((2, 2, 13), np.float32)
    known[1, 0] = counts({4: 2})
    since = np.zeros((2, 2), np.int32)
    since[1, 0] = 3
    state = state.replace(
        known_cards=jnp.asarray(known), played_since=jnp.asarray(since)
    )
    stop, challenge = env2.stop_action, env2.challenge_action
    # p0's two 4s are turned over (a true claim): p1 knows no card of p0's
    after = play(env2, state, [card(env2), card(env2), stop, challenge])
    assert not np.asarray(after.known_cards[1, 0]).any()
    assert int(after.played_since[1, 0]) == 0
    np.testing.assert_array_equal(np.asarray(after.known_cards[0, 1]), counts({4: 2}))
    # a lie with the two 7s: they come back, with what p1 knew before
    lied = play(env2, state, [card(env2, 3), card(env2, 3), stop, challenge])
    np.testing.assert_array_equal(np.asarray(lied.known_cards[1, 0]), counts({4: 2, 7: 2}))
    assert int(lied.played_since[1, 0]) == 3


def test_known_cards_are_capped(env2):
    """An out-of-date record of three 7s, one of them turned over in a lie,
    and two 7s of the observer's own in the pile: 3 - 1 + 1 + 2 = 5 is cut
    to the four 7s of the deck."""
    state = two_player_endgame(env2, own={4: 2, 7: 2}, pile={7: 2})
    known = np.zeros((2, 2, 13), np.float32)
    known[1, 0] = counts({7: 3})
    state = state.replace(
        known_cards=jnp.asarray(known),
        pile_own=jnp.asarray(np.stack([counts({}), counts({7: 2})])),
    )
    lied = play(
        env2, state, [card(env2, 3), env2.stop_action, env2.challenge_action]
    )
    np.testing.assert_array_equal(np.asarray(lied.known_cards[1, 0]), counts({7: 4}))


# =============================================================================
# Random games
# =============================================================================


def random_games(env, num_games, num_steps, seed):
    """Random legal play from reset with step_env; finished games stay frozen."""

    @jax.jit
    def run(key):
        key_reset, key_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(key_reset, num_games))

        def one(carry, k):
            s, finished = carry
            mask = jax.vmap(env.get_avail_actions)(s)
            k_action, k_step = jax.random.split(k)
            action = jax.random.categorical(
                k_action, jnp.where(mask, 0.0, -jnp.inf), axis=-1
            )
            ns, _, reward, absorbing, done, info = jax.vmap(env.step_env)(
                jax.random.split(k_step, num_games), s, action
            )

            def keep(new, old):
                return jnp.where(finished.reshape((-1,) + (1,) * (new.ndim - 1)), old, new)

            ns = jax.tree_util.tree_map(keep, ns, s)
            rec = dict(
                state=s,
                mask=mask,
                action=action,
                reward=reward,
                absorbing=absorbing,
                done=done,
                info=info,
                next_state=ns,
                live=~finished,
            )
            return (ns, finished | done), rec

        _, rec = jax.lax.scan(
            one,
            (state, jnp.zeros(num_games, bool)),
            jax.random.split(key_play, num_steps),
        )
        return rec

    return jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))


@pytest.fixture(scope="module")
def games():
    """Random games: 2 and 3 players with a long step limit (most games end
    with a player going out), and 3 players with a short one."""
    out = {}
    for name, n, horizon, num_games, num_steps in (
        ("2p", 2, 2500, 16, 2500),
        ("3p", 3, 3000, 12, 3000),
        ("3p_cut", 3, 150, 24, 150),
    ):
        env = make("bluff", num_agents=n, horizon=horizon)
        out[name] = (env, random_games(env, num_games, num_steps, seed=n * 7 + horizon))
    return out


def _at(tree, t, g):
    return jax.tree_util.tree_map(lambda x: x[t, g], tree)


def ref_step(env, s, a):
    """The rules of bluff.py's docstring, one step at a time, on numpy values."""
    n, num_ranks, C = env.num_agents, env.num_ranks, env.cards_per_rank
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    r = np.zeros(n, np.float32)
    p = int(s["current_player_idx"])
    ref = int(s["current_rank"]) if s["has_current_rank"] else 0
    phase = int(s["phase"])
    resolved = False
    if phase == NAME_RANK:
        assert 0 <= a < num_ranks
        rank = (ref + a) % num_ranks
        s["current_rank"], s["claim_rank"] = rank, rank
        s["has_current_rank"], s["phase"] = True, PLAY
    elif phase == PLAY:
        s["challenge_target_idx"], s["challenge_status"] = p, 3
        if a == env.stop_action:
            assert s["claim_size"] >= 1
            complete = True
        else:
            assert env.play_action_start <= a < env.stop_action
            rank = (ref + a - env.play_action_start) % num_ranks
            assert s["agent_hands"][p, rank] > 0
            s["agent_hands"][p, rank] -= 1
            for name in ("pile_hand", "claim_hand"):
                s[name][rank] += 1
            s["pile_own"][p, rank] += 1
            s["claim_size"] += 1
            complete = s["claim_size"] == MAX_CLAIM or s["agent_hands"][p].sum() == 0
        if complete:
            s["pile_claims"][s["claim_rank"]] += s["claim_size"]
            s["phase"], s["current_player_idx"] = CHALLENGE, (p + 1) % n
    else:
        target = int(s["challenge_target_idx"])
        if a == env.challenge_action:
            revealed = s["claim_hand"].copy()
            truthful = revealed[s["claim_rank"]] == s["claim_size"]
            loser, winner = (p, target) if truthful else (target, p)
            known = s["known_cards"]
            for i in range(n):
                if i != target:  # seen leaving the claimant's hand
                    known[i, target] = np.maximum(known[i, target] - revealed, 0)
            for i in range(n):
                if i != loser:  # seen entering the loser's hand
                    seen = s["pile_own"][i] + (revealed if i != target else 0)
                    known[i, loser] = np.minimum(known[i, loser] + seen, C)
            s["played_since"][known.sum(-1) == 0] = 0
            s["agent_hands"][loser] += s["pile_hand"]
            for name in ("pile_hand", "pile_own", "pile_claims"):
                s[name][:] = 0
            s["challenge_hand"] = revealed
            s["challenger_idx"], s["challenged_idx"] = p, target
            s["challenge_lie"] = not truthful
            s["challenge_status"] = 0 if truthful else 1
            s["current_rank"], s["free_lead"] = s["claim_rank"], True
            s["phase"], s["current_player_idx"], s["challenge_target_idx"] = NAME_RANK, winner, winner
            resolved = True
        elif (p + 1) % n == target:
            assert a == env.pass_action
            for i in range(n):
                if s["known_cards"][i, target].sum() > 0:
                    s["played_since"][i, target] += s["claim_size"]
            nxt = (target + 1) % n
            s["current_rank"] = (s["claim_rank"] + 1) % num_ranks
            s["claim_rank"] = s["current_rank"]
            s["free_lead"], s["challenge_status"] = False, 2
            s["phase"], s["current_player_idx"], s["challenge_target_idx"] = PLAY, nxt, nxt
            resolved = True
        else:
            assert a == env.pass_action
            s["current_player_idx"] = (p + 1) % n
        if resolved:
            s["claim_hand"][:] = 0
            s["claim_size"] = 0
    s["agent_hand_sizes"] = s["agent_hands"].sum(1).astype(np.int32)
    s["pile_size"] = int(s["pile_hand"].sum())
    out = resolved and bool((s["agent_hand_sizes"] == 0).any())
    s["timestep"] = int(s["timestep"]) + 1
    step_limit = (not out) and s["timestep"] >= env.horizon
    if out:
        r += shares(s["agent_hand_sizes"])
    s["game_winner"] = (s["agent_hand_sizes"] == 0) & out
    s["absorbing"] = np.full(n, out)
    s["done"] = out or step_limit
    return s, r, step_limit


def ref_obs(env, s):
    """The observation as documented in bluff.py, from numpy state values."""
    n, num_ranks, d = env.num_agents, env.num_ranks, env.deck_size
    p = int(s["current_player_idx"])
    ref = int(s["current_rank"]) if s["has_current_rank"] else 0
    phase = int(s["phase"])

    def ranks(c, levels=4):  # offset o -> rank (ref + o) % num_ranks
        return rank_thermo(np.asarray(c)[(ref + np.arange(num_ranks)) % num_ranks], levels)

    def seat(idx):
        out = np.zeros(n)
        if idx >= 0:
            out[(int(idx) - p) % n] = 1
        return out

    claim_cards = s["claim_hand"] if phase == PLAY else np.zeros(num_ranks)
    in_claim = phase in (PLAY, CHALLENGE)
    others = [(p + k) % n for k in range(1, n)]
    return np.concatenate(
        [
            ranks(s["agent_hands"][p]),
            ranks(claim_cards),
            ranks(s["pile_claims"], 5),
            ranks(s["pile_own"][p]),
            thermo(s["pile_size"], d),
            *[thermo(s["agent_hand_sizes"][(p + k) % n], d) for k in range(n)],
            thermo(s["claim_size"] if in_claim else 0, MAX_CLAIM),
            seat(s["challenge_target_idx"] if phase == CHALLENGE else -1),
            np.eye(3)[phase],
            [float(s["free_lead"])],
            ranks(s["challenge_hand"]),
            seat(s["challenger_idx"]),
            seat(s["challenged_idx"]),
            [float(s["challenge_lie"])],
            *[ranks(s["known_cards"][p, j]) for j in others],
            *[thermo(s["played_since"][p, j], PLAYED_SINCE_CAP) for j in others],
        ]
    ).astype(np.float32)


def _state_dict(state):
    return {k: getattr(state, k) for k in BluffState.__dataclass_fields__}


@pytest.mark.parametrize("name", ["2p", "3p", "3p_cut"])
def test_random_games_match_reference(games, name):
    """Every transition and reward of random games equals the reference rules."""
    env, rec = games[name]
    steps = 0
    for t, g in zip(*np.nonzero(rec["live"])):
        s = _state_dict(_at(rec["state"], t, g))
        expected, r, step_limit = ref_step(env, s, int(rec["action"][t, g]))
        got = _state_dict(_at(rec["next_state"], t, g))
        for k in expected:
            np.testing.assert_array_equal(got[k], expected[k], err_msg=f"{k} at {t}, {g}")
        np.testing.assert_allclose(rec["reward"][t, g], r, rtol=0, atol=1e-6)
        assert bool(rec["info"]["step_limit"][t, g]) == step_limit
        np.testing.assert_array_equal(rec["info"]["game_winner"][t, g], expected["game_winner"])
        steps += 1
    assert steps > 3000


@pytest.mark.parametrize("name", ["2p", "3p"])
def test_random_games_observation_layout(games, name):
    env, rec = games[name]
    live = np.argwhere(rec["live"])
    rows = live[np.random.default_rng(0).choice(len(live), 1500, replace=False)]
    states = jax.tree_util.tree_map(lambda x: x[rows[:, 0], rows[:, 1]], rec["state"])
    obs = np.asarray(jax.jit(jax.vmap(env.obs_from_state))(states))
    for i in range(len(rows)):
        s = _state_dict(jax.tree_util.tree_map(lambda x: x[i], states))
        np.testing.assert_array_equal(obs[i], ref_obs(env, s))
    phases = np.asarray(states.phase)
    assert set(phases.tolist()) == {NAME_RANK, PLAY, CHALLENGE}
    # the sample has what the players record of the other hands
    b = obs_blocks(env)
    assert obs[:, b["known_cards"]].any(1).mean() > 0.2
    assert obs[:, b["played_since"]].any(1).mean() > 0.05
    assert obs[:, b["own_pile"]].any(1).mean() > 0.2


@pytest.mark.parametrize("name", ["2p", "3p", "3p_cut"])
def test_random_games_invariants(games, name):
    """Cards are conserved, the player to act has a legal action, and the
    zero-sum reward is paid exactly once per game, at its end."""
    env, rec = games[name]
    live = rec["live"]
    n = env.num_agents
    nxt = rec["next_state"]
    total = nxt.agent_hands.sum(2) + nxt.pile_hand  # (T, G, R)
    assert (total[live] == env.cards_per_rank).all()
    assert (nxt.agent_hand_sizes[live] == nxt.agent_hands[live].sum(-1)).all()
    assert (nxt.pile_size[live] == nxt.pile_hand[live].sum(-1)).all()
    assert rec["mask"][live].any(-1).all()
    first = rec["state"]
    assert (first.agent_hand_sizes[0] == env.deck_size // n).all()
    assert (first.pile_size[0] == env.deck_size % n).all()

    # each player's own cards in the pile are in the pile; what it has seen
    # enter another hand: none of its own, at most the cards of a rank, and
    # no count of cards put down since without it
    assert (nxt.pile_own.sum(2)[live] <= nxt.pile_hand[live]).all()
    known, since = nxt.known_cards[live], nxt.played_since[live]
    assert (known[:, np.arange(n), np.arange(n)] == 0).all()
    assert (known >= 0).all() and (known <= env.cards_per_rank).all()
    assert (since[known.sum(-1) == 0] == 0).all() and (since >= 0).all()

    done = rec["done"] & live
    step_limit = rec["info"]["step_limit"] & live
    out = done & ~step_limit
    assert not (step_limit & ~done).any()
    assert (rec["absorbing"] == out[..., None])[live].all()
    winners = rec["info"]["game_winner"] & live[..., None]
    assert (winners.sum(-1) == out).all()  # one player goes out, or none
    assert (nxt.agent_hand_sizes[winners] == 0).all()
    reward = np.where(live[..., None], rec["reward"], 0.0)
    # Only the step a player goes out on pays, by the cards held: +1 to that
    # player, and every reward vector sums to 0. A cut-off game pays nothing.
    np.testing.assert_allclose(reward.sum(-1), 0.0, atol=1e-5)
    assert (reward[winners] == 1.0).all()
    assert (reward[~out] == 0.0).all()
    sizes = nxt.agent_hand_sizes[out].astype(np.float32)
    np.testing.assert_allclose(
        reward[out], 1.0 - n * sizes / sizes.sum(-1, keepdims=True), atol=1e-6
    )
    assert (reward[out].max(-1) == 1.0).all() and (reward[out].min(-1) >= 1.0 - n).all()
    assert rec["done"].any(0).all()  # the step limit is the number of recorded steps
    if name == "3p_cut":
        assert step_limit.sum() > 10
    else:
        assert out.sum() >= 0.8 * live.shape[1]


def test_start_player_is_uniform():
    env = make("bluff", num_agents=3)
    states, _ = jax.vmap(env.reset)(jax.random.split(KEY, 6000))
    start = np.asarray(states.current_player_idx)
    assert (start == np.asarray(states.start_player_idx)).all()
    freq = np.bincount(start, minlength=3) / len(start)
    assert np.abs(freq - 1 / 3).max() < 5 * np.sqrt(2 / 9 / len(start))


# =============================================================================
# Seat rotation
# =============================================================================

SEATLESS = {
    "pile_hand", "pile_claims", "pile_size", "phase", "claim_size", "claim_rank",
    "claim_hand", "has_current_rank", "current_rank", "free_lead",
    "challenge_status", "challenge_hand", "challenge_lie", "done", "timestep",
}
# field -> its player axes
PER_PLAYER = {
    "agent_hands": (-2,),
    "pile_own": (-2,),
    "agent_hand_sizes": (-1,),
    "absorbing": (-1,),
    "game_winner": (-1,),
    "known_cards": (-3, -2),
    "played_since": (-2, -1),
}
PLAYER_INDEX = {
    "current_player_idx", "start_player_idx", "challenge_target_idx",
    "challenger_idx", "challenged_idx",
}


def rotate(state, k, n):
    """Every player moves k seats on: player i's data becomes player (i + k)'s."""
    fields = {
        f: jnp.roll(getattr(state, f), (k,) * len(axes), axis=axes)
        for f, axes in PER_PLAYER.items()
    }
    for f in PLAYER_INDEX:
        idx = getattr(state, f)
        fields[f] = jnp.where(idx >= 0, (idx + k) % n, idx)
    return state.replace(**fields)


@pytest.mark.parametrize("name", ["2p", "3p"])
def test_seat_rotation_equivariance(games, name):
    """step(rotate(s), a) == rotate(step(s, a)); the observation and the legal
    actions don't depend on the absolute seats."""
    assert set(BluffState.__dataclass_fields__) == SEATLESS | set(PER_PLAYER) | PLAYER_INDEX
    env, rec = games[name]
    n = env.num_agents
    live = np.argwhere(rec["live"])
    rows = live[np.random.default_rng(1).choice(len(live), 3000, replace=False)]
    states = jax.tree_util.tree_map(lambda x: x[rows[:, 0], rows[:, 1]], rec["state"])
    actions = rec["action"][rows[:, 0], rows[:, 1]]

    @jax.jit
    def check(state, action, key):
        out = []
        s1, o1, r1, a1, d1, _ = env.step_env(key, state, action)
        for k in range(1, n):
            rs = rotate(state, k, n)
            s2, o2, r2, a2, d2, _ = env.step_env(key, rs, action)
            same_state = jnp.stack(
                jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(jnp.array_equal, rotate(s1, k, n), s2)
                )
            ).all()
            out.append(
                jnp.stack(
                    [
                        same_state,
                        s2.current_player_idx == (s1.current_player_idx + k) % n,
                        jnp.array_equal(r2, jnp.roll(r1, k)),
                        d1 == d2,
                        jnp.array_equal(env.obs_from_state(rs), env.obs_from_state(state)),
                        jnp.array_equal(o1, o2),
                        jnp.array_equal(
                            env.get_avail_actions(rs), env.get_avail_actions(state)
                        ),
                    ]
                )
            )
        return jnp.stack(out)

    ok = np.asarray(
        jax.vmap(check)(states, jnp.asarray(actions), jax.random.split(KEY, len(rows)))
    )
    assert ok.all(), ok.reshape(-1, ok.shape[-1]).mean(0)


# =============================================================================
# Training code
# =============================================================================


@pytest.fixture(scope="module")
def sc():
    """The training code needs the `baselines` extra (distrax, optax, hydra)."""
    for module in ("distrax", "optax", "hydra"):
        pytest.importorskip(module)
    from bluffjax.examples import selfplay_common

    return selfplay_common


def training_rollout(env, num_envs, num_steps, seed):
    """Random play with env.step (auto-reset), as in the training scripts.
    The games cut off at the step limit are the truncated ones."""

    @jax.jit
    def run(key):
        key_reset, key_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(key_reset, num_envs))

        def one(s, k):
            mask = jax.vmap(env.get_avail_actions)(s)
            k_action, k_step = jax.random.split(k)
            action = jax.random.categorical(
                k_action, jnp.where(mask, 0.0, -jnp.inf), axis=-1
            )
            ns, _, reward, _, done, info = jax.vmap(env.step)(
                jax.random.split(k_step, num_envs), s, action
            )
            return ns, (reward, done, info["step_limit"], s.current_player_idx)

        last, (reward, done, truncated, player) = jax.lax.scan(
            one, state, jax.random.split(key_play, num_steps)
        )
        return reward, done, truncated, player, last.current_player_idx

    return [np.asarray(x) for x in run(jax.random.PRNGKey(seed))]


def per_seat(truncated, num_agents):
    """(T, N) game cut-offs as the (T, N, P) truncation flags of every player."""
    truncated = np.asarray(truncated)
    return jnp.asarray(np.broadcast_to(truncated[..., None], truncated.shape + (num_agents,)))


def _decision_end(dones, truncated, players, last_player, t, n):
    """End step u of player players[t, n]'s decision at t and how it ends."""
    T = dones.shape[0]
    p = players[t, n]
    u = t
    while True:
        if dones[u, n]:
            return u, "truncated" if truncated[u, n] else "terminal"
        if u + 1 == T:
            return u, "cutoff" if last_player[n] == p else "unknown"
        if players[u + 1, n] == p:
            return u, "next"
        u += 1


def brute_force_gae(values, rewards, dones, truncated, players, last_value, last_player, gamma, lam):
    T, N, _ = rewards.shape
    adv = np.zeros((T, N), np.float32)
    valid = np.zeros((T, N), bool)
    g, gl = np.float32(gamma), np.float32(gamma * lam)
    for n in range(N):
        for t in reversed(range(T)):
            p = players[t, n]
            u, end = _decision_end(dones, truncated, players, last_player, t, n)
            if end in ("truncated", "unknown"):
                continue
            ret = np.float32(0.0)
            for w in range(u, t - 1, -1):
                ret = np.float32(ret + rewards[w, n, p])
            if end == "terminal":
                v_next, a_next, nt = np.float32(0), np.float32(0), np.float32(0)
            elif end == "cutoff":
                v_next, a_next, nt = last_value[n], np.float32(0), np.float32(1)
            else:
                v_next, a_next, nt = values[u + 1, n], adv[u + 1, n], np.float32(1)
            delta = np.float32(np.float32(ret + np.float32(g * nt) * v_next) - values[t, n])
            adv[t, n] = np.float32(delta + np.float32(gl * nt) * a_next)
            valid[t, n] = True
    return adv, valid


def brute_force_q_lambda(q_max, rewards, dones, truncated, players, traces, last_q, last_player, gamma):
    T, N, _ = rewards.shape
    target = np.zeros((T, N), np.float32)
    valid = np.zeros((T, N), bool)
    g = np.float32(gamma)
    one = np.float32(1.0)
    for n in range(N):
        for t in reversed(range(T)):
            p = players[t, n]
            u, end = _decision_end(dones, truncated, players, last_player, t, n)
            if end in ("truncated", "unknown"):
                continue
            ret = np.float32(0.0)
            for w in range(u, t - 1, -1):
                ret = np.float32(ret + rewards[w, n, p])
            if end == "terminal":
                target[t, n] = ret
            else:
                if end == "cutoff":
                    c, q_next, g_next = np.float32(0), last_q[n], last_q[n]
                else:
                    c, q_next = traces[u + 1, n], q_max[u + 1, n]
                    g_next = target[u + 1, n] if valid[u + 1, n] else q_next
                boot = np.float32(np.float32((one - c) * q_next) + np.float32(c * g_next))
                target[t, n] = np.float32(ret + np.float32(g * one) * boot)
            valid[t, n] = True
    return target, valid


@pytest.fixture(scope="module")
def rollouts():
    """Training-style rollouts (auto-reset, cut off mid-game) with many
    games cut off at the step limit; the last
    one uses a 4-rank deck so that many games end with a player going out."""
    out = []
    for n, ranks, horizon, seed in ((2, 13, 60, 0), (3, 13, 45, 1), (2, 4, 5000, 2)):
        env = make("bluff", num_agents=n, num_ranks=ranks, horizon=horizon)
        out.append(training_rollout(env, 12, 160, seed))
    return out


def test_per_player_gae_matches_brute_force(sc, rollouts):
    per_player_gae = sc.per_player_gae
    rng = np.random.default_rng(0)
    checked = 0
    for reward, done, truncated, player, last_player in rollouts:
        T, N = done.shape
        # Halves with gamma 1 and lambda 0.5 keep float32 arithmetic exact, so
        # the targets must be identical; with random floats they can differ by
        # rounding (XLA may fuse multiply-adds).
        for values, gamma, lam, atol in (
            (rng.integers(-8, 9, (T, N)).astype(np.float32) / 2, 1.0, 0.5, 0.0),
            (rng.normal(size=(T, N)).astype(np.float32), 0.99, 0.95, 1e-5),
        ):
            last_value = rng.normal(size=N).astype(np.float32)
            adv, targets, valid = per_player_gae(
                jnp.asarray(values), jnp.asarray(reward), jnp.asarray(done),
                per_seat(truncated, reward.shape[-1]), jnp.asarray(player), jnp.asarray(last_value),
                jnp.asarray(last_player), gamma, lam,
            )
            ref_adv, ref_valid = brute_force_gae(
                values, reward, done, truncated, player, last_value, last_player, gamma, lam
            )
            np.testing.assert_array_equal(np.asarray(valid), ref_valid)
            np.testing.assert_allclose(np.asarray(adv), ref_adv, rtol=0, atol=atol)
            np.testing.assert_allclose(
                np.asarray(targets)[ref_valid], (ref_adv + values)[ref_valid], rtol=0, atol=atol
            )
            checked += ref_valid.sum()
    # rewards paid to players who aren't acting are a large part of all rewards
    reward, done, truncated, player, _ = rollouts[-1]
    acting = np.take_along_axis(reward, player[..., None], -1)[..., 0]
    assert np.abs(reward).sum() - np.abs(acting).sum() > 0.3 * np.abs(reward).sum()
    assert checked > 5000


def test_per_player_gae_crafted(sc):
    """Two players, one env: a caught lie and a truncation.

    Steps (player: action, reward vector):
        0 p0 name rank, 1 p0 size, 2 p0 card, 3 p1 challenges -> [-5, +1],
        4 p1 name rank (truncated here: done), 5 p0 (new game), 6 p0, cut-off.
    """
    rewards = np.zeros((7, 1, 2), np.float32)
    rewards[3, 0] = [-5.0, 1.0]
    dones = np.array([[0], [0], [0], [0], [1], [0], [0]], bool)
    truncated = dones.copy()
    players = np.array([[0], [0], [0], [1], [1], [0], [0]])
    values = np.arange(1, 8, dtype=np.float32)[:, None]
    per_player_gae = sc.per_player_gae
    adv, targets, valid = per_player_gae(
        values, rewards, dones, per_seat(truncated, 2), players, jnp.array([10.0]), jnp.array([0]),
        1.0, 1.0,
    )
    adv, targets, valid = map(np.asarray, (adv, targets, valid))
    # p0's card at step 2 is its last decision of the truncated game: its
    # outcome (the -5 on p1's step 3 and whatever follows) is unknown.
    np.testing.assert_array_equal(valid[:, 0], [1, 1, 0, 1, 0, 1, 1])
    # step 3 (p1) bootstraps from p1's value at step 4 (its last, invalid, decision)
    assert targets[3, 0] == 1.0 + values[4, 0]
    # steps 0, 1 of p0 chain to step 2 (trace cut there)
    assert targets[1, 0] == 0.0 + values[2, 0]
    assert targets[0, 0] == values[2, 0]
    # new game: step 6 bootstraps from the cut-off value, step 5 from step 6
    assert targets[6, 0] == 10.0 and targets[5, 0] == 10.0
    # The same game ending (not truncated) with p1's win bonus at step 4:
    rewards[4, 0] = [0.0, 11.0]
    adv, targets, valid = per_player_gae(
        values, rewards, dones, per_seat(np.zeros_like(dones), 2), players, jnp.array([10.0]),
        jnp.array([0]), 1.0, 1.0,
    )
    np.testing.assert_array_equal(np.asarray(valid)[:, 0], [1, 1, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(np.asarray(targets)[:5, 0], [-5.0, -5.0, -5.0, 12.0, 11.0])


def test_per_player_q_lambda_matches_brute_force(sc, rollouts):
    per_player_q_lambda_targets = sc.per_player_q_lambda_targets
    rng = np.random.default_rng(1)
    for reward, done, truncated, player, last_player in rollouts:
        T, N = done.shape
        for q_max, gamma, lam, atol in (  # exact, then rounding (see the GAE test)
            (rng.integers(-8, 9, (T, N)).astype(np.float32) / 2, 1.0, 0.5, 0.0),
            (rng.normal(size=(T, N)).astype(np.float32), 0.99, 0.9, 1e-5),
        ):
            traces = np.where(rng.random((T, N)) < 0.5, np.float32(lam), np.float32(0))
            last_q = rng.normal(size=N).astype(np.float32)
            targets, valid = per_player_q_lambda_targets(
                jnp.asarray(q_max), jnp.asarray(reward), jnp.asarray(done),
                per_seat(truncated, reward.shape[-1]), jnp.asarray(player), jnp.asarray(traces),
                jnp.asarray(last_q), jnp.asarray(last_player), gamma,
            )
            ref_t, ref_v = brute_force_q_lambda(
                q_max, reward, done, truncated, player, traces, last_q, last_player, gamma
            )
            np.testing.assert_array_equal(np.asarray(valid), ref_v)
            np.testing.assert_allclose(np.asarray(targets), ref_t, rtol=0, atol=atol)


def test_per_player_q_lambda_crafted(sc):
    """p0 acts three times in a row (rank, size, card) and is caught lying."""
    per_player_q_lambda_targets = sc.per_player_q_lambda_targets
    rewards = np.zeros((4, 1, 2), np.float32)
    rewards[3, 0] = [-5.0, 1.0]
    dones = np.array([[0], [0], [0], [0]], bool)
    players = np.array([[0], [0], [0], [1]])
    q_max = np.array([[1.0], [2.0], [3.0], [4.0]], np.float32)
    traces = np.full((4, 1), 0.5, np.float32)
    # after step 3 p1 (the challenge winner) leads: cut-off value 7 for p1
    targets, valid = per_player_q_lambda_targets(
        q_max, rewards, dones, per_seat(dones, 2), players, traces, jnp.array([7.0]), jnp.array([1]),
        1.0,
    )
    targets, valid = np.asarray(targets), np.asarray(valid)
    # p0's last decision (step 2) is unknown at the cut-off: p0 doesn't act
    # before it; its -5 arrives but its next value doesn't, so it is invalid.
    np.testing.assert_array_equal(valid[:, 0], [1, 1, 0, 1])
    # the same player acts next: bootstrap from its own next Q, not -Q
    assert targets[1, 0] == q_max[2, 0]
    assert targets[0, 0] == 0.5 * q_max[1, 0] + 0.5 * targets[1, 0]
    assert targets[3, 0] == 1.0 + 7.0


def test_load_params_is_strict(sc, tmp_path):
    from flax import serialization

    from bluffjax.examples.run_utils import load_params
    from bluffjax.networks.mlp import ActorDiscreteMLP, QNetworkDiscreteMLP

    obs = jnp.zeros((378,))
    actor = ActorDiscreteMLP(action_dim=13, hidden_dim=16).init(KEY, obs)
    qnet = QNetworkDiscreteMLP(action_dim=13, hidden_dim=16).init(KEY, obs)
    path = tmp_path / "actor.msgpack"
    path.write_bytes(serialization.to_bytes(actor))
    loaded = load_params(str(path), ActorDiscreteMLP(13, 16).init(jax.random.PRNGKey(1), obs))
    jax.tree_util.tree_map(np.testing.assert_array_equal, loaded, actor)
    qpath = tmp_path / "q.msgpack"
    qpath.write_bytes(serialization.to_bytes(qnet))
    with pytest.raises(ValueError):  # extra LayerNorm parameters
        load_params(str(qpath), actor)
    with pytest.raises(ValueError):  # hidden size
        load_params(str(path), ActorDiscreteMLP(13, 32).init(KEY, obs))
    with pytest.raises(FileNotFoundError):
        load_params(str(tmp_path / "missing.msgpack"), actor)


@pytest.mark.parametrize("num_agents, horizon", [(2, 30), (2, 4000), (3, 4000)])
def test_evaluation_counts_wins_losses_and_draws(sc, num_agents, horizon):
    """bluff_game's evaluation: one learner seat rotating over all
    num_agents seats; the return is 1 - num_agents x the share of the cards
    left in hands that the seat holds when a player goes out and 0 in a game
    cut off at the step limit, a win a positive return."""
    game = sc.bluff_game({"env_kwargs": {"num_agents": num_agents, "horizon": horizon}})
    env, n = game.env, 96

    def sides(rng, states):
        return sc.rotating_seats(rng, states.current_player_idx.shape[0], num_agents)

    games = jax.jit(
        lambda key: sc.play_seat_games(
            env, sc._act_random, None, sc._act_random, None, sides, n, key
        )
    )(KEY)
    result = games.result()
    win, loss, draw = map(np.asarray, (result.win, result.loss, result.draw))
    np.testing.assert_array_equal(win + loss + draw, np.ones(n))
    assert (np.asarray(result.length) <= horizon).all()
    seat = np.asarray(games.seats).argmax(-1)
    np.testing.assert_array_equal(seat, (seat[0] + np.arange(n)) % num_agents)
    returns = np.asarray(games.returns)
    np.testing.assert_allclose(np.asarray(result.ret), returns[np.arange(n), seat])
    sizes = np.asarray(games.states.agent_hand_sizes, np.float32)
    went_out = np.asarray(games.states.game_winner)
    shares = 1.0 - num_agents * sizes / sizes.sum(-1, keepdims=True)
    np.testing.assert_allclose(
        returns, np.where(went_out.any(-1, keepdims=True), shares, 0.0), atol=1e-6
    )
    np.testing.assert_allclose(returns.sum(-1), 0.0, atol=1e-5)
    if horizon == 30:  # no random game ends this fast: every game is cut off
        assert not went_out.any() and (np.asarray(result.length) == horizon).all()
        np.testing.assert_array_equal(returns, 0.0)
        np.testing.assert_array_equal(draw, 1.0)
    else:
        # one player goes out (+1) in nearly every game, the learner in
        # about its share of them
        assert went_out.any(-1).sum() >= n - 2
        np.testing.assert_array_equal(returns[went_out], 1.0)
        learner_out = went_out[np.arange(n), seat].sum()
        assert n / num_agents / 3 < learner_out < 2 * n / num_agents
        assert win.sum() >= learner_out
    metrics = jax.jit(lambda key: game.vs_random(sc._act_random, None, 64, key))(KEY)
    assert float(metrics["win_rate_vs_random"]) + float(metrics["loss_rate_vs_random"]) + float(
        metrics["draw_rate_vs_random"]
    ) == pytest.approx(1.0)
