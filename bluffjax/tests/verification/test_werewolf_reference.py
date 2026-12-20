"""Differential test: the JAX Werewolf env against an independent plain-Python
reference (references/werewolf_reference.py), written only from rules.md by an
author who was not shown the JAX source.

Random legal play of a few thousand games per configuration (players,
werewolves, hidden or visible votes) is run in the JAX env and then replayed
in the reference: the same deal (roles, seat drawn for the first speaker) and
the same actions. The reference takes its random tie-breaks (the night kill
and the vote) from a chooser; the harness answers with the JAX env's outcome,
the player who died at that step, which must be one of the tied players. At every step the player to act, legal actions, observation,
rewards and done / absorbing flags must agree exactly; after a game has
ended only the empty legal-action mask is compared (nothing reads the
observation of an absorbing state).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.tests.verification.references.werewolf_reference import (
    PHASE_NIGHT,
    PHASE_VOTE,
    SEER,
    WerewolfReference,
)

# (num_agents, num_werewolves, visible_votes, reveal_roles)
CONFIGS = [(n, 1, False, False) for n in (4, 5, 6, 7, 8, 9, 10)] + [
    (6, 1, True, False),
    (7, 1, True, False),
    (8, 1, True, False),
    (6, 2, False, False),
    (7, 2, True, False),
    (8, 2, False, False),
    (8, 2, True, False),
    (9, 2, False, False),
    (10, 3, True, False),
    (6, 1, False, True),
    (7, 2, False, True),
    (8, 2, True, True),
    (10, 3, True, True),
]
NUM_GAMES = 1500


def random_games(env, num_games: int, seed: int) -> dict:
    """Random legal play with step_env, frozen once a game is over: numpy
    records (T, B, ...) of each step, and the reset states."""
    B = num_games
    reset_state, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(seed), B))

    def one(carry, key):
        s, over = carry
        avail = jax.vmap(env.get_avail_actions)(s)
        obs = jax.vmap(env.obs_from_state)(s)
        k_act, k_step = jax.random.split(key)
        action = jax.random.categorical(k_act, jnp.where(avail, 0.0, -jnp.inf), axis=-1)
        ns, _, reward, absorbing, done, _ = jax.vmap(env.step_env)(
            jax.random.split(k_step, B), s, action
        )
        ns = jax.tree_util.tree_map(
            lambda new, old: jnp.where(
                over.reshape((B,) + (1,) * (new.ndim - 1)), old, new
            ),
            ns,
            s,
        )
        rec = dict(
            player=s.current_player_idx,
            avail=avail,
            obs=obs,
            action=action,
            reward=reward,
            absorbing=absorbing,
            done=done,
            alive_before=s.alive,
            alive_after=ns.alive,
            live=~over,
        )
        return (ns, over | done), rec

    # one step more than the horizon: the last record of every game is of its
    # final (absorbing) state
    keys = jax.random.split(jax.random.PRNGKey(seed + 1), env.horizon + 1)
    (final, over), rec = jax.jit(
        lambda s: jax.lax.scan(one, (s, jnp.zeros(B, bool)), keys)
    )(reset_state)
    assert np.asarray(over).all()
    rec = jax.tree_util.tree_map(np.asarray, rec)
    rec["roles"] = np.asarray(reset_state.roles)
    rec["first_seat"] = np.asarray(reset_state.start_player_idx)
    return rec


@pytest.mark.parametrize("config", CONFIGS, ids=str)
def test_matches_reference(config):
    n, werewolves, visible, reveal = config
    settings = {
        "num_agents": n,
        "num_werewolves": werewolves,
        "visible_votes": visible,
        "reveal_roles": reveal,
    }
    env = make("werewolf", **settings)
    ref = WerewolfReference(**settings)
    assert (env.obs_dim, env.num_actions, env.horizon) == (
        ref.obs_dim,
        ref.action_dim,
        ref.horizon,
    )
    assert (env.num_days, env.num_nights) == (ref.num_days, ref.num_nights)
    rec = random_games(env, NUM_GAMES, seed=n + 10 * werewolves + visible + 2 * reveal)
    steps = 0
    winners = []
    ties = {"kill_tiebreak": 0, "vote_tiebreak": 0}
    werewolf_only_nights = set()
    for b in range(NUM_GAMES):
        ref.reset_from_deal(rec["roles"][b].tolist(), int(rec["first_seat"][b]))
        seer = rec["roles"][b].tolist().index(SEER)
        seer_night = -1  # the last night on which the seer checked somebody
        t = 0
        while True:
            if ref.done:
                assert not rec["live"][t, b]
                assert not rec["avail"][t, b].any() and not ref.legal_actions().any()
                break
            assert rec["live"][t, b]
            np.testing.assert_array_equal(rec["avail"][t, b], ref.legal_actions())
            np.testing.assert_array_equal(rec["obs"][t, b], ref.observation())
            player = int(rec["player"][t, b])
            assert player == ref.current_player()
            if ref.phase == PHASE_NIGHT and player == seer:
                seer_night = ref.day
            elif ref.phase == PHASE_NIGHT and ref.alive[seer] and seer_night != ref.day:
                werewolf_only_nights.add((b, ref.day))
            died = set(
                np.flatnonzero(rec["alive_before"][t, b] & ~rec["alive_after"][t, b]).tolist()
            )

            phase = ref.phase

            def chooser(kind: str, options: list[int]) -> int:
                assert kind == {
                    PHASE_NIGHT: "kill_tiebreak", PHASE_VOTE: "vote_tiebreak"
                }[phase]
                ties[kind] += 1
                (choice,) = died & set(options)
                return choice

            reward = ref.step(int(rec["action"][t, b]), chooser=chooser)
            np.testing.assert_allclose(rec["reward"][t, b], reward, rtol=0, atol=1e-6)
            assert bool(rec["done"][t, b]) == ref.done
            np.testing.assert_array_equal(
                rec["absorbing"][t, b], np.full(n, ref.absorbing)
            )
            np.testing.assert_array_equal(rec["alive_after"][t, b], ref.alive)
            steps += 1
            t += 1
        winners.append(ref.winner_team)
    assert steps > 5 * NUM_GAMES and set(winners) == {0, 1}
    assert ties["vote_tiebreak"] > 0
    # several werewolves split over the kill, one never does
    assert (ties["kill_tiebreak"] > 0) == (werewolves > 1)
    if werewolves > 1:
        return
    # A living seer with nobody left to check gets no night turn. Before
    # night k it has made k checks and has n - 2k - 1 other living players, so
    # this needs k >= n - 2k - 1: never up to 6 players or with 8, on the last
    # night with 7 or 9.
    possible = any(k >= n - 2 * k - 1 for k in range(env.num_nights))
    assert possible == (n in (7, 9, 10))
    if not possible:
        assert not werewolf_only_nights
    if n in (7, 9):
        assert werewolf_only_nights
