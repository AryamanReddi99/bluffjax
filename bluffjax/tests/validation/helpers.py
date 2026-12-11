"""Shared machinery of the rule-conformance tests: random rollouts of an AEC
env recorded step by step, the payoffs a poker hand should pay (from the
plain-Python hand scorer of test_poker_utils), and the bet-size menu that
No-Limit Hold'em and 5-Card Draw share."""

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.tests.test_poker_utils import ref_score


def random_transitions(env, num_envs, num_steps, seed, passive=()):
    """Every step of `num_envs` auto-resetting games, played for `num_steps`
    steps. Half the games pick uniformly among the legal actions; the other
    half pick uniformly among the legal actions in `passive` when there are
    any (to reach showdowns), else among all legal ones.

    Returns a list of (state, mask, action, next_state, reward, done), one per
    step, as numpy, with `state` the state the action was taken in (a fresh
    reset after a game ended)."""
    passive_mask = jnp.zeros(env.num_actions, dtype=bool).at[jnp.asarray(passive, jnp.int32)].set(True)

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def body(state, k):
            k_act, k_step, k_reset = jax.random.split(k, 3)
            mask = jax.vmap(env.get_avail_actions)(state)
            calm = mask & passive_mask
            calm = jnp.where(calm.any(-1, keepdims=True), calm, mask)
            choice = jnp.where((jnp.arange(num_envs) % 2 == 1)[:, None], calm, mask)
            action = jax.random.categorical(k_act, jnp.where(choice, 0.0, -jnp.inf), axis=-1)
            nxt, _, reward, _, done, _ = jax.vmap(env.step_env)(
                jax.random.split(k_step, num_envs), state, action
            )
            fresh, _ = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))
            record = (state, mask, action, nxt, reward, done)
            nxt = jax.tree_util.tree_map(
                lambda f, s: jnp.where(done.reshape((-1,) + (1,) * (s.ndim - 1)), f, s), fresh, nxt
            )
            return nxt, record

        _, records = jax.lax.scan(body, state, jax.random.split(k_play, num_steps))
        return records

    records = jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))
    flat = jax.tree_util.tree_map(lambda x: x.reshape((num_steps * num_envs,) + x.shape[2:]), records)
    return [jax.tree_util.tree_map(lambda x: x[i], flat) for i in range(num_steps * num_envs)]


def expected_payoffs(hands, folded, chips_in):
    """Chips won minus chips put in: the pot is split evenly among the best
    hands (by ref_score) of the players still in, or goes to the last one."""
    live = [p for p in range(len(folded)) if not folded[p]]
    if len(live) == 1:
        winners = live
    else:
        scores = {p: ref_score([int(c) for c in hands[p]]) for p in live}
        best = max(scores.values())
        winners = [p for p in live if scores[p] == best]
    payoffs = -np.asarray(chips_in, dtype=np.float64)
    payoffs[winners] += float(np.sum(chips_in)) / len(winners)
    return payoffs


def check_pot_menu_bet(pre, post, mask, action):
    """The bet-size menu of No-Limit Hold'em and 5-Card Draw (actions 0 call,
    1 half pot, 2 pot, 3 all-in, 4 fold), from rules.md: with
    pot = sum(chips_in), diff = the chips to call this round and remain the
    player's stack, a call puts in diff, a half-pot raise floor(pot / 2), a
    pot raise pot and an all-in remain, each on top of the player's chips;
    a raise size is legal exactly when the player has the chips and it raises
    the highest bet of the round. Call and fold are always legal."""
    p = int(pre.current_player_idx)
    assert not pre.folded[p] and not pre.all_in[p] and pre.remaining_chips[p] > 0
    diff = float(pre.round_raised.max() - pre.round_raised[p])
    remain = float(pre.remaining_chips[p])
    pot = float(pre.chips_in.sum())
    half = float(np.floor(pot / 2))
    raises = diff < remain
    legal = [
        True,
        raises and half <= remain and half + pre.round_raised[p] > pre.round_raised.max(),
        raises and pot <= remain,
        raises,
        True,
    ]
    np.testing.assert_array_equal(mask[:5], legal)
    put_in = np.asarray(post.chips_in - pre.chips_in, dtype=np.float64)
    others = np.arange(len(put_in)) != p
    assert not put_in[others].any() and not (post.remaining_chips - pre.remaining_chips)[others].any()
    if action == 4:
        assert post.folded[p] and put_in[p] == 0
        return
    assert not post.folded[p]
    assert put_in[p] == {0: diff, 1: half, 2: pot, 3: remain}[action], (action, put_in[p])
    assert post.remaining_chips[p] == remain - put_in[p]
    assert post.all_in[p] == (post.remaining_chips[p] == 0)
