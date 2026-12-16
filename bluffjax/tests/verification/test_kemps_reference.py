"""Differential test: the JAX Kemps env against an independent plain-Python
reference (references/kemps_reference.py), written only from rules.md by an
author who was not shown the JAX source.

Both play the same deal and the same random legal joint actions. The step's
random events are the JAX env's, passed to the reference through its chooser:
the player order (Kemps.step_order of the step's key) and, at a sweep, the
four cards the env dealt to the centre. At every step the legal actions,
observations, rewards and done / absorbing flags must agree exactly, and the
reference must sweep exactly when the env does; after a hand has ended only
the empty legal-action masks are compared (nothing reads the observation of a
finished hand).
"""

import jax
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.kemps.kemps import GAME
from bluffjax.tests.verification.references.kemps_reference import KempsReference

CONFIGS = [
    dict(),
    dict(num_teams=1),
    dict(num_teams=1, call_about="self"),
    dict(comm_dim=0),
    dict(num_teams=1, num_ranks=6, num_pregame_steps=0, step_limit=7),
    dict(num_ranks=13, num_pregame_steps=2, pregame_vocab=8, comm_dim=2, sweep_after=2),
]


def ranks_of(counts: np.ndarray) -> list[int]:
    """The cards, as ranks, of a hand or a centre given by its count of each rank."""
    return np.repeat(np.arange(len(counts)), np.asarray(counts)).tolist()


def play(config: dict, num_hands: int, seed: int, p_declare: float) -> dict[str, int]:
    """Plays num_hands hands in both and returns how many steps, sweeps,
    hands ended by a declaration and hands ended at the step limit there were."""
    env = make("kemps", **config)
    ref = KempsReference(**config)
    assert (env.obs_dim, env.num_actions, env.horizon) == (ref.obs_dim, ref.num_actions, ref.horizon)
    n = env.num_agents
    assert n == ref.num_agents
    reset = jax.jit(env.reset)
    step = jax.jit(env.step_env)
    avail = jax.jit(env.get_avail_actions)
    order_of = jax.jit(env.step_order)
    declarations = [env.action_kemps, env.action_stop]
    rng = np.random.default_rng(seed)
    seen = {"steps": 0, "sweeps": 0, "declared": 0, "limit": 0}
    for h in range(num_hands):
        state, obs = reset(jax.random.PRNGKey(seed * 100_000 + h))
        ref.reset_from_deal(
            {
                "hands": [ranks_of(counts) for counts in np.asarray(state.hand_counts)],
                "centre": ranks_of(state.center_counts),
                "stock": np.asarray(state.stock).tolist(),
            }
        )
        while True:
            mask = np.asarray(avail(state))
            np.testing.assert_array_equal(mask, ref.legal_actions())
            if ref.done:
                break
            np.testing.assert_array_equal(np.asarray(obs), ref.observation())
            step_type = int(env.step_type(state.timestep))
            assert step_type == ref.step_type
            actions = []
            for p in range(n):
                legal = np.flatnonzero(mask[p])
                declare = np.intersect1d(legal, declarations)
                if declare.size and rng.random() < p_declare:
                    actions.append(int(rng.choice(declare)))
                else:
                    actions.append(int(rng.choice(np.setdiff1d(legal, declare))))
            # env.step(key, ...) plays step_env with the first half of its key
            key = jax.random.PRNGKey(seed * 1_000_003 + seen["steps"])
            order = np.asarray(order_of(key)).tolist()
            before = state
            state, obs, reward, absorbing, done, _ = step(jax.random.split(key)[0], state, np.asarray(actions))
            declared = bool(done) and bool(np.any(np.asarray(reward) != 0))
            # a game step that goes on leaves the centre's clock at zero only after a sweep
            swept = step_type == GAME and not declared and int(state.center_age) == 0
            asked = []

            def chooser(kind: str, options: list[int]) -> list[int]:
                asked.append(kind)
                if kind == "player_order":
                    assert sorted(options) == list(range(n))
                    return order
                assert kind == "sweep_draw" and swept
                assert sorted(options) == sorted(np.asarray(before.stock).tolist())
                return ranks_of(state.center_counts)

            ref_reward = ref.step(actions, chooser)
            # (nothing shows whether the centre of a hand's last step is swept)
            assert asked == ["player_order"] + ["sweep_draw"] * swept or (done and asked == ["player_order"])
            np.testing.assert_array_equal(np.asarray(reward), ref_reward)
            assert bool(done) == ref.done
            np.testing.assert_array_equal(np.asarray(absorbing), np.full(n, ref.done))
            seen["steps"] += 1
            seen["sweeps"] += swept
        seen["declared" if declared else "limit"] += 1
    return seen


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: "-".join(f"{k}{v}" for k, v in c.items()) or "default")
def test_matches_reference(config: dict) -> None:
    # a short limit, so that some hands end at it
    seen = play({"step_limit": 10, **config}, num_hands=30, seed=len(config) + 1, p_declare=0.03)
    assert seen["steps"] > 200 and seen["sweeps"] > 30
    assert seen["declared"] > 0 and seen["limit"] > 0


@pytest.mark.parametrize("config", [dict(), dict(num_teams=1)], ids=["two_teams", "one_team"])
def test_simultaneous_declarations(config: dict) -> None:
    """Half of the players declare at every game step: the first declaration
    in the player order decides the hand."""
    seen = play(config, num_hands=60, seed=7, p_declare=0.5)
    assert seen["declared"] > 55


def test_hands_without_declarations() -> None:
    """Nobody declares, so every hand runs to the step limit through swaps,
    sweeps and signal steps and ends there without a score."""
    env = make("kemps")
    seen = play(dict(), num_hands=10, seed=5, p_declare=0.0)
    assert seen["declared"] == 0 and seen["limit"] == 10 and seen["steps"] == 10 * env.horizon
