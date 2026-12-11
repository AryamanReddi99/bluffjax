"""Leduc Hold'em against rules.md: the deal and antes. Play from a given deal
is checked node by node against the exact game model in test_leduc.py."""

import jax
import numpy as np

from bluffjax import make


def test_deal_and_antes():
    """A 6-card deck (2 suits of 3 ranks) is shuffled, each player gets one
    private card, the public card is not dealt yet, and both players have
    put in their 1-chip ante before the first round."""
    env = make("leduc_holdem")
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 3000))
    deck = np.asarray(states.shuffled_deck)
    np.testing.assert_array_equal(np.sort(deck, axis=1), np.broadcast_to(np.arange(6), deck.shape))
    np.testing.assert_array_equal(states.agent_cards, deck[:, :2])
    assert len({tuple(c) for c in np.asarray(states.agent_cards)}) == 30  # every ordered deal occurs
    np.testing.assert_array_equal(states.public_card, -1)
    np.testing.assert_array_equal(states.ante, 1.0)
    np.testing.assert_array_equal(states.stage, 1)
    np.testing.assert_array_equal(states.folded, False)
