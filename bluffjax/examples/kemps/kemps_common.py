"""The measurement of any Kemps players by play (kemps_curriculum_eval.py).

A policy here is act(rng, obs, avail) -> actions of every env and seat at
once (obs (num_envs, num_agents, obs_dim) -> actions (num_envs, num_agents)).
play_rates(env, act, num_envs, num_steps, rng, team) plays num_envs hands side
by side for num_steps steps and returns the metrics a training run logs under
game/, of every seat (team=None) or of one team's seats (jittable; vmap it
over the parameters of several policies). play_metrics is the same as Python
floats. scripted(env, keyed, eavesdrop) is the scripted players' act,
by_team(env, acts) seats one act per team, and deaf(env, act) is act with
each player's view of its partner's symbol replaced by that of another hand
being played, so that it has the same distribution but says nothing about the
partner. keyless(env, act) does the same to its view of its partner's
pre-game tokens: players whose symbols are keyed on the tokens stop
understanding each other, players with a public convention lose nothing.
"""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from bluffjax.agents.kemps_heuristic import ObsLayout, make_kemps_heuristic
from bluffjax.environments.kemps import Kemps
from bluffjax.metrics.kemps import Metrics
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

Act = Callable[[PRNGKeyArray, FloatArray, BoolArray], IntArray]


def scripted(env: Kemps, keyed: bool, eavesdrop: bool) -> Act:
    policy = jax.vmap(jax.vmap(make_kemps_heuristic(env, keyed, eavesdrop)))

    def act(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        return policy(jax.random.split(rng, obs.shape[:2]), obs, avail)

    return act


def by_team(env: Kemps, acts: Sequence[Act]) -> Act:
    """Team t's seats play acts[t]."""

    def act(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        keys = jax.random.split(rng, env.num_teams)
        actions = jnp.stack([one(key, obs, avail) for one, key in zip(acts, keys)])
        return jnp.take_along_axis(actions, env.team[None, None, :], axis=0)[0]

    return act


def deaf(env: Kemps, act: Act) -> Act:
    partner_symbol = ObsLayout(env).partner_symbol

    def deaf_act(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        other_hand = jnp.roll(obs[..., partner_symbol], 1, axis=0)
        return act(rng, obs.at[..., partner_symbol].set(other_hand), avail)

    return deaf_act


def keyless(env: Kemps, act: Act) -> Act:
    partner_tokens = ObsLayout(env).partner_tokens

    def keyless_act(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
        other_hand = jnp.roll(obs[..., partner_tokens], 1, axis=0)
        return act(rng, obs.at[..., partner_tokens].set(other_hand), avail)

    return keyless_act


def play_rates(
    env: Kemps, act: Act, num_envs: int, num_steps: int, rng: PRNGKeyArray, team: int | None
) -> dict[str, FloatArray]:
    gm = Metrics(env)
    key_reset, key_play = jax.random.split(rng)
    state, obs = jax.vmap(env.reset)(jax.random.split(key_reset, num_envs))
    carry = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), gm.init_carry()
    )

    def step(c: tuple, k: PRNGKeyArray) -> tuple[tuple, dict[str, FloatArray]]:
        state, obs, carry = c
        key_act, key_step = jax.random.split(k)
        step_keys = jax.random.split(key_step, num_envs)
        avail = jax.vmap(env.get_avail_actions)(state)
        action = act(key_act, obs, avail)
        next_state, next_obs, reward, _, done, info = jax.vmap(env.step)(step_keys, state, action)
        info = {**info, "order": jax.vmap(env.step_order)(step_keys)}
        carry, counts = jax.vmap(gm.step)(carry, state, action, next_state, reward, done, info)
        return (next_state, next_obs, carry), {
            name: value.sum(axis=0) for name, value in counts.items()
        }

    counts = jax.lax.scan(step, (state, obs, carry), jax.random.split(key_play, num_steps))[1]
    seat_team = np.arange(env.num_agents) % env.num_teams
    seats = np.flatnonzero((seat_team == team) | (team is None))
    return gm.summarize(
        {name: value.sum(axis=0)[seats].sum(axis=0) for name, value in counts.items()}
    )


def play_metrics(
    env: Kemps, act: Act, num_envs: int, num_steps: int, rng: PRNGKeyArray, team: int | None
) -> dict[str, float]:
    rates = jax.jit(lambda key: play_rates(env, act, num_envs, num_steps, key, team))(rng)
    return {name: float(value) for name, value in rates.items()}
