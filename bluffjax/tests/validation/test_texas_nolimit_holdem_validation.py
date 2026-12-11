"""No-Limit Hold'em against rules.md, for 2 to 6 players: the deal, blinds
and stacks, and every step of random hands (legal actions and bet sizes of
the menu, all-ins, end of the hand and payoffs, with hands scored by the
plain-Python reference)."""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.validation.helpers import check_pot_menu_bet, expected_payoffs, random_transitions

CALL, ALL_IN = 0, 3
PLAYER_COUNTS = [2, 3, 6]


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_deal_blinds_and_stacks(n):
    """Hole cards and the whole board come from one deck; the small blind is
    drawn uniformly, posts 1 and the next seat 2 out of equal stacks;
    preflop the player after the big blind acts first."""
    env = make("texas_nolimit_holdem", num_agents=n)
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
    np.testing.assert_array_equal(states.round_raised, blinds)
    np.testing.assert_array_equal(states.remaining_chips, env.init_chips - blinds)
    np.testing.assert_array_equal(states.current_player_idx, (sb + 2) % n)
    np.testing.assert_array_equal(states.stage, 0)


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_random_hands_follow_the_rules(n):
    env = make("texas_nolimit_holdem", num_agents=n)
    showdowns = all_in_showdowns = 0
    for pre, mask, action, post, reward, done in random_transitions(
        env, num_envs=64, num_steps=40, seed=n, passive=(CALL,)
    ):
        check_pot_menu_bet(pre, post, mask, int(action))
        for field in ("agent_cards", "flop_cards", "turn_card", "river_card"):
            np.testing.assert_array_equal(getattr(post, field), getattr(pre, field))
        assert post.stage - pre.stage in (0, 1)
        live = ~post.folded
        can_bet = live & ~post.all_in
        # The hand ends when one player is left, nobody can bet, or after the river.
        assert bool(done) == (live.sum() == 1 or not can_bet.any() or post.stage == 4)
        if not done:
            assert can_bet[int(post.current_player_idx)]
            np.testing.assert_array_equal(reward, 0.0)
            continue
        board = [*post.flop_cards, post.turn_card, post.river_card]
        hands = [list(h) + board for h in post.agent_cards]
        np.testing.assert_allclose(reward, expected_payoffs(hands, post.folded, post.chips_in), atol=1e-4)
        showdowns += live.sum() > 1
        all_in_showdowns += live.sum() > 1 and post.stage < 4
    assert showdowns > 20 and all_in_showdowns > 0
