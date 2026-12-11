"""Limit Hold'em against rules.md, for 2 to 6 players: the deal and blinds,
and every step of random hands (legal actions, bet sizes, raise cap, end of
the hand and payoffs, with hands scored by the plain-Python reference)."""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.validation.helpers import expected_payoffs, random_transitions

CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3
PLAYER_COUNTS = [2, 3, 6]


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_deal_and_blinds(n):
    """Hole cards and the whole board come from one deck; the small blind is
    drawn uniformly, posts 1 and the next seat 2; preflop the player after
    the big blind acts first."""
    env = make("texas_limit_holdem", num_agents=n)
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(n), 4000))
    cards = np.concatenate(
        [
            np.asarray(states.agent_cards).reshape(4000, -1),
            np.asarray(states.flop_cards),
            np.asarray(states.turn_card)[:, None],
            np.asarray(states.river_card)[:, None],
        ],
        axis=1,
    )
    assert ((cards >= 0) & (cards < 52)).all()
    assert all(len(set(row)) == 2 * n + 5 for row in cards.tolist())
    sb = np.asarray(states.small_blind_idx)
    np.testing.assert_allclose(np.bincount(sb, minlength=n) / 4000, 1 / n, atol=0.03)
    seats = np.arange(n)
    blinds = np.where(seats == sb[:, None], 1, np.where(seats == (sb[:, None] + 1) % n, 2, 0))
    np.testing.assert_array_equal(states.chips_in, blinds)
    np.testing.assert_array_equal(states.current_player_idx, (sb + 2) % n)
    np.testing.assert_array_equal(states.stage, 0)
    np.testing.assert_array_equal(states.raise_nums, 0)


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_random_hands_follow_the_rules(n):
    env = make("texas_limit_holdem", num_agents=n)
    showdowns = capped = 0
    for pre, mask, action, post, reward, done in random_transitions(
        env, num_envs=64, num_steps=60, seed=n, passive=(CALL, CHECK)
    ):
        p = int(pre.current_player_idx)
        assert not pre.folded[p]
        behind = pre.chips_in[p] < pre.chips_in.max()
        can_raise = pre.raise_nums[pre.stage] < 4
        capped += not can_raise
        np.testing.assert_array_equal(mask, [behind, can_raise, True, not behind])
        # Bets: max - own to call, plus 2 (preflop, flop) or 4 (turn, river) to raise.
        put_in = post.chips_in - pre.chips_in
        to_call = pre.chips_in.max() - pre.chips_in[p]
        bet = 2 if pre.stage < 2 else 4
        expected = {CALL: to_call, RAISE: to_call + bet, FOLD: 0, CHECK: 0}[int(action)]
        assert put_in[p] == expected and not np.delete(put_in, p).any()
        assert post.folded[p] == (action == FOLD)
        raised = np.zeros(4, dtype=int)
        raised[pre.stage] = action == RAISE
        np.testing.assert_array_equal(post.raise_nums, pre.raise_nums + raised)
        # The cards never change.
        for field in ("agent_cards", "flop_cards", "turn_card", "river_card"):
            np.testing.assert_array_equal(getattr(post, field), getattr(pre, field))
        assert post.stage - pre.stage in (0, 1)
        live = ~post.folded
        assert bool(done) == (live.sum() == 1 or post.stage == 4)
        if not done:
            assert not post.folded[int(post.current_player_idx)]
            np.testing.assert_array_equal(reward, 0.0)
            continue
        board = [*post.flop_cards, post.turn_card, post.river_card]
        hands = [list(h) + board for h in post.agent_cards]
        np.testing.assert_allclose(reward, expected_payoffs(hands, post.folded, post.chips_in), atol=1e-4)
        showdowns += live.sum() > 1
    assert showdowns > 20 and capped > 0
