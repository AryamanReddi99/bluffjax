"""Kuhn Poker against rules.md: the deal and antes, and every line of play
of every deal for both start players against the payoff table."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax import make

PASS, BET = 0, 1
# The payoff table of rules.md: line of play (first to act, second, first)
# -> (showdown, or else the position that wins by a fold; net payoff).
PAYOFF_TABLE = {
    (PASS, PASS): ("showdown", 1),
    (PASS, BET, PASS): (1, 1),
    (PASS, BET, BET): ("showdown", 2),
    (BET, PASS): (0, 1),
    (BET, BET): ("showdown", 2),
}


def test_deal_and_antes():
    env = make("kuhn_poker")
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 3000))
    hands = np.asarray(states.agent_hands)
    assert ((hands >= 0) & (hands <= 2)).all() and (hands[:, 0] != hands[:, 1]).all()
    assert len({tuple(h) for h in hands}) == 6  # every ordered deal occurs
    np.testing.assert_array_equal(states.pot, 1)  # both antes are in
    np.testing.assert_array_equal(states.timestep, 0)
    np.testing.assert_array_equal(states.current_player_idx, states.start_player_idx)
    assert 0.45 < float(states.start_player_idx.mean()) < 0.55


def test_every_line_follows_the_payoff_table():
    """Both actions are legal at every decision, players alternate, the cards
    never change, each pot entry is the ante plus 1 per bet or call, nothing
    is paid before the end, and the hand ends exactly after the five lines of
    the table with their zero-sum payoffs."""
    env = make("kuhn_poker")
    step = jax.jit(env.step_env)
    avail = jax.jit(env.get_avail_actions)
    base, _ = env.reset(jax.random.PRNGKey(0))
    ended = 0
    for hands in itertools.permutations(range(3), 2):
        for start in (0, 1):
            first = base.replace(
                agent_hands=jnp.array(hands, jnp.int32),
                start_player_idx=jnp.int32(start),
                current_player_idx=jnp.int32(start),
            )
            frontier = [(first, ())]
            while frontier:
                state, line = frontier.pop()
                player = (start + len(line)) % 2
                assert int(state.current_player_idx) == player
                np.testing.assert_array_equal(avail(state), [True, True])
                for action in (PASS, BET):
                    nxt, _, reward, absorbing, done, _ = step(jax.random.PRNGKey(1), state, action)
                    new_line = line + (action,)
                    reward = np.asarray(reward)
                    np.testing.assert_array_equal(nxt.agent_hands, hands)
                    bets = [sum(new_line[0::2]), sum(new_line[1::2])]  # by position
                    np.testing.assert_array_equal(np.asarray(nxt.pot)[[start, 1 - start]], np.add(1, bets))
                    if new_line not in PAYOFF_TABLE:
                        assert not bool(done) and not np.asarray(absorbing).any()
                        np.testing.assert_array_equal(reward, 0.0)
                        frontier.append((nxt, new_line))
                        continue
                    assert bool(done) and np.asarray(absorbing).all()
                    np.testing.assert_array_equal(avail(nxt), [False, False])
                    winner, payoff = PAYOFF_TABLE[new_line]
                    if winner == "showdown":
                        winner_seat = int(np.argmax(hands))
                    else:
                        winner_seat = (start + winner) % 2
                    expected = np.full(2, -payoff, dtype=np.float32)
                    expected[winner_seat] = payoff
                    np.testing.assert_array_equal(reward, expected)
                    ended += 1
    assert ended == 6 * 2 * len(PAYOFF_TABLE)
