"""5-Card Draw against rules.md, for 2 to 10 players: the deal, blinds and
stacks, and every step of random hands (legal actions and bet sizes of the
menu, the keep/discard pattern of the draw and where replacements come from,
end of the hand and payoffs, with hands scored by the plain-Python
reference)."""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.validation.helpers import check_pot_menu_bet, expected_payoffs, random_transitions

CALL, DRAW = 0, 5
PLAYER_COUNTS = [2, 3, 6, 10]


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_deal_blinds_and_stacks(n):
    """Five cards each from one deck, the rest is the stock; the small blind
    is drawn uniformly, posts 1 and the next seat 2 out of equal stacks;
    pre-draw betting starts with the player after the big blind."""
    env = make("five_card_draw", num_agents=n)
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(n), 4000))
    hands = np.asarray(states.agent_cards).reshape(4000, -1)
    deck = np.asarray(states.shuffled_deck)
    np.testing.assert_array_equal(np.sort(deck, axis=1), np.broadcast_to(np.arange(52), deck.shape))
    np.testing.assert_array_equal(states.deck_idx, 5 * n)
    np.testing.assert_array_equal(np.sort(hands, axis=1), np.sort(deck[:, : 5 * n], axis=1))
    np.testing.assert_array_equal(states.discards, False)
    sb = np.asarray(states.small_blind_idx)
    np.testing.assert_allclose(np.bincount(sb, minlength=n) / 4000, 1 / n, atol=0.03)
    seats = np.arange(n)
    blinds = np.where(seats == sb[:, None], 1, np.where(seats == (sb[:, None] + 1) % n, 2, 0))
    np.testing.assert_array_equal(states.chips_in, blinds)
    np.testing.assert_array_equal(states.round_raised, blinds)
    np.testing.assert_array_equal(states.remaining_chips, env.init_chips - blinds)
    np.testing.assert_array_equal(states.current_player_idx, (sb + 2) % n)
    np.testing.assert_array_equal(states.stage, 0)


def check_draw(pre, post, action):
    """Bit j of action - 5 keeps the j-th lowest card; the discards are
    replaced from the top of the stock. When the stock runs out, the rest
    comes from the discards of earlier drawers, and from the player's own
    discards only if those are too few."""
    p = int(pre.current_player_idx)
    hand = np.sort(pre.agent_cards[p])
    keep = ((action - DRAW) >> np.arange(5)) & 1 == 1
    new_hand = set(post.agent_cards[p].tolist())
    assert set(hand[keep].tolist()) <= new_hand and len(new_hand) == 5
    drawn = new_hand - set(hand[keep].tolist())
    assert len(drawn) == 5 - keep.sum() == post.num_drawn[p]
    stock = pre.shuffled_deck[pre.deck_idx :].tolist()
    if len(drawn) <= len(stock):
        assert drawn == set(stock[: len(drawn)])
        assert post.deck_idx == pre.deck_idx + len(drawn)
        return False
    # The discard pile: every card in no hand (folded hands included) and not in the stock.
    earlier = set(range(52)) - set(pre.agent_cards.ravel().tolist()) - set(stock)
    rest = drawn - set(stock)
    assert set(stock) <= drawn and len(rest) == len(drawn) - len(stock)
    if len(rest) <= len(earlier):
        assert rest <= earlier
    else:
        assert rest <= earlier | set(hand[~keep].tolist())
    return True


@pytest.mark.parametrize("n", PLAYER_COUNTS)
def test_random_hands_follow_the_rules(n):
    env = make("five_card_draw", num_agents=n)
    showdowns = draws = reshuffles = 0
    for pre, mask, action, post, reward, done in random_transitions(
        env, num_envs=64, num_steps=40, seed=n, passive=(CALL,)
    ):
        p = int(pre.current_player_idx)
        others = np.arange(n) != p
        if pre.stage == 1:
            assert not pre.folded[p]
            assert not mask[:DRAW].any() and mask[DRAW:].all()
            reshuffles += check_draw(pre, post, int(action))
            draws += 1
            np.testing.assert_array_equal(post.chips_in, pre.chips_in)
        else:
            assert not mask[DRAW:].any()
            check_pot_menu_bet(pre, post, mask, int(action))
            np.testing.assert_array_equal(post.agent_cards[p], pre.agent_cards[p])
        np.testing.assert_array_equal(post.agent_cards[others], pre.agent_cards[others])
        live = ~post.folded
        if not done:
            np.testing.assert_array_equal(reward, 0.0)
            continue
        np.testing.assert_allclose(reward, expected_payoffs(post.agent_cards, post.folded, post.chips_in), atol=1e-4)
        if live.sum() > 1:
            assert post.stage != 0  # showdowns come after the draw
            showdowns += 1
    assert showdowns > 10 and draws > 100
    if n == 10:
        assert reshuffles > 0
