"""
Evaluation and logging shared by the training scripts in bluffjax/examples:
the sampling helpers of the policies (sample_logits, sample_random_legal,
epsilon_greedy_probs), complete games of a learner against a baseline in a
simultaneous-move game (play_games, with the seat or team rotation of
evaluate_goofspiel and evaluate_kemps), the evaluation metrics of every game
(EvalResult, eval_metrics; selfplay_common.py and kuhn_leduc_eval.py build
on them), and the host-side logging and summaries of the Goofspiel research
scripts (log_update, print_final_evals, print_final_exact; print_final_evals
also for selfplay_common.py, print_final_exact for rnad_common.py).

In a ParallelEnv every agent acts at every step: observations, action masks,
actions, rewards and absorbing flags carry a num_agents axis after the env
axis, `done` is one flag per env, and env.step auto-resets a game that is
done.
"""

from typing import Any, Callable, NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from bluffjax.environments.env import ParallelEnv
from bluffjax.examples.run_utils import ResultsLog, env_steps_after
from bluffjax.metrics import rate
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray


# =============================================================================
# Policies: act(params, obs, action_mask, rng) -> action, for any batch shape
# =============================================================================


def sample_logits(logits: FloatArray, action_mask: BoolArray, rng: PRNGKeyArray):
    return jax.random.categorical(rng, jnp.where(action_mask, logits, -jnp.inf))


def sample_random_legal(action_mask: BoolArray, rng: PRNGKeyArray) -> IntArray:
    return jax.random.categorical(rng, jnp.where(action_mask, 0.0, -jnp.inf))


def epsilon_greedy_probs(
    greedy_action: IntArray, action_mask: BoolArray, eps: FloatArray
) -> FloatArray:
    """Action distribution of PQN's epsilon-greedy policy (pqn_common.PQN):
    a uniformly random legal action with probability eps, greedy_action
    otherwise.
    greedy_action (...,), action_mask (..., num_actions) -> (..., num_actions)."""
    uniform = action_mask / action_mask.sum(axis=-1, keepdims=True)
    greedy = jax.nn.one_hot(greedy_action, action_mask.shape[-1], dtype=jnp.float32)
    return eps * uniform + (1.0 - eps) * greedy


# =============================================================================
# Evaluation
# =============================================================================

# act(params, obs, action_mask, rng) -> action, for any batch shape
Policy = Callable[[Any, FloatArray, BoolArray, PRNGKeyArray], IntArray]


class GameRecord(NamedTuple):
    returns: FloatArray  # (num_games, num_agents) total env reward of every seat
    length: FloatArray  # (num_games,) env steps
    info: Any  # env info of each game's last step


class EvalResult(NamedTuple):
    """Per game, from the learner's point of view."""

    win: FloatArray
    loss: FloatArray
    draw: FloatArray
    ret: FloatArray  # the learner's total env reward over the game
    length: FloatArray  # env steps


def rotating_seats(rng: PRNGKeyArray, num_games: int, num_agents: int) -> BoolArray:
    """(num_games, num_agents): the learner plays seat (offset + g) % num_agents
    of game g, from a random offset, and the baseline every other seat."""
    offset = jax.random.randint(rng, (), 0, num_agents)
    seats = (offset + jnp.arange(num_games)) % num_agents
    return jax.nn.one_hot(seats, num_agents, dtype=jnp.bool_)


def rotating_teams(
    rng: PRNGKeyArray, num_games: int, team_of_seat: IntArray, num_teams: int
) -> BoolArray:
    """(num_games, num_agents): the learner plays every seat of team
    (offset + g) % num_teams in game g, from a random offset, and the baseline
    every seat of the other teams. team_of_seat: (num_agents,) team ids."""
    offset = jax.random.randint(rng, (), 0, num_teams)
    teams = (offset + jnp.arange(num_games)) % num_teams
    return team_of_seat[None, :] == teams[:, None]


def play_games(
    env: ParallelEnv,
    learner: Policy,
    learner_params: Any,
    baseline: Policy,
    baseline_params: Any,
    learner_seats: BoolArray,
    rng: PRNGKeyArray,
) -> GameRecord:
    """Plays one game per row of learner_seats (num_games, num_agents), all in
    parallel: in game g, seat p follows the learner if learner_seats[g, p] and
    the baseline otherwise. Every game is played with env.step_env (no
    auto-reset) until it is done, i.e. ends or reaches the env horizon.
    """
    num_games = learner_seats.shape[0]
    rng_reset, rng_play = jax.random.split(rng)
    states, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, num_games))
    step = jax.vmap(env.step_env)
    info = jax.tree_util.tree_map(  # zeros shaped like the env's info
        lambda x: jnp.zeros(x.shape, x.dtype),
        jax.eval_shape(
            step,
            jax.random.split(rng_play, num_games),
            states,
            jnp.zeros(learner_seats.shape, dtype=jnp.int32),
        )[-1],
    )

    def where_games(games, new, old):
        return jnp.where(games.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

    def cond(carry):
        return ~carry[2].all()

    def body(carry):
        states, obs, finished, returns, length, info, rng = carry
        rng, rng_learner, rng_baseline, rng_step = jax.random.split(rng, 4)
        mask = jax.vmap(env.get_avail_actions)(states)
        action = jnp.where(
            learner_seats,
            learner(learner_params, obs, mask, rng_learner),
            baseline(baseline_params, obs, mask, rng_baseline),
        )
        next_states, next_obs, reward, _, done, step_info = step(
            jax.random.split(rng_step, num_games), states, action
        )
        live = ~finished
        ends = live & done
        returns = returns + jnp.where(live[:, None], reward, 0.0)
        length = length + live
        info = jax.tree_util.tree_map(
            lambda new, old: where_games(ends, new, old), step_info, info
        )
        states = jax.tree_util.tree_map(
            lambda new, old: where_games(live, new, old), next_states, states
        )
        obs = where_games(live, next_obs, obs)
        return states, obs, finished | done, returns, length, info, rng

    init = (
        states,
        obs,
        jnp.zeros((num_games,), dtype=bool),
        jnp.zeros(learner_seats.shape, dtype=jnp.float32),
        jnp.zeros((num_games,), dtype=jnp.float32),
        info,
        rng_play,
    )
    _, _, _, returns, length, info, _ = lax.while_loop(cond, body, init)
    return GameRecord(returns=returns, length=length, info=info)


def evaluate_goofspiel(
    env: ParallelEnv,
    learner: Policy,
    learner_params: Any,
    baseline: Policy,
    baseline_params: Any,
    num_games: int,
    rng: PRNGKeyArray,
) -> EvalResult:
    """Goofspiel: the learner plays one seat, rotating over the games (with two
    players it alternates seats), the baseline every other seat. Win: the
    learner is the unique top scorer (info["game_winner"]); loss: another
    player scored more than the learner (with three or more players, possibly
    several tied above it); draw: the learner tied for the top score. The
    return is the learner's total reward, i.e. its points minus the opponents'
    mean points."""
    rng_seats, rng_play = jax.random.split(rng)
    seats = rotating_seats(rng_seats, num_games, env.num_agents)
    record = play_games(
        env, learner, learner_params, baseline, baseline_params, seats, rng_play
    )
    points = record.info["points"]
    win = (record.info["game_winner"] & seats).any(axis=-1)
    loss = (points * seats).sum(axis=-1) < points.max(axis=-1)
    return EvalResult(
        win=win.astype(jnp.float32),
        loss=loss.astype(jnp.float32),
        draw=(~win & ~loss).astype(jnp.float32),
        ret=(record.returns * seats).sum(axis=-1),
        length=record.length,
    )


def evaluate_kemps(
    env: ParallelEnv,
    learner: Policy,
    learner_params: Any,
    baseline: Policy,
    baseline_params: Any,
    num_games: int,
    rng: PRNGKeyArray,
) -> EvalResult:
    """Kemps: the learner plays both partners of one team, rotating over the
    teams (and so the seats) from game to game, the baseline every other team.
    The env pays both partners their team's reward, so the learner's return is
    its team's: win if positive (the other team took the letter), loss if
    negative, draw if zero (a real deal or a hand cut off at the horizon)."""
    rng_seats, rng_play = jax.random.split(rng)
    team_of_seat = env._team_id(jnp.arange(env.num_agents))
    seats = rotating_teams(rng_seats, num_games, team_of_seat, env.num_teams)
    record = play_games(
        env, learner, learner_params, baseline, baseline_params, seats, rng_play
    )
    ret = (record.returns * seats).sum(axis=-1) / seats.sum(axis=-1)
    return EvalResult(
        win=(ret > 0).astype(jnp.float32),
        loss=(ret < 0).astype(jnp.float32),
        draw=(ret == 0).astype(jnp.float32),
        ret=ret,
        length=record.length,
    )


def eval_metrics(name: str, result: EvalResult) -> dict[str, FloatArray]:
    """Means over the evaluation games, as {stat}_{name}; win_rate_decided
    excludes draws and is NaN if every game was a draw (bluffjax.metrics.rate).
    name is vs_{opponent} for the output policy (NFSP's average policy) and
    br_vs_{opponent} for NFSP's best response."""
    decided = result.win.sum() + result.loss.sum()
    return {
        f"win_rate_{name}": result.win.mean(),
        f"loss_rate_{name}": result.loss.mean(),
        f"draw_rate_{name}": result.draw.mean(),
        f"win_rate_decided_{name}": rate(result.win.sum(), decided),
        f"avg_return_{name}": result.ret.mean(),
        f"avg_episode_length_{name}": result.length.mean(),
    }


# =============================================================================
# Host-side logging (called through jax.experimental.io_callback)
# =============================================================================


def log_update(
    results_log: ResultsLog,
    evals_by_seed: dict,
    seed_val,
    metric_dict: dict,
    config: dict,
    exact_by_seed: dict | None = None,
    exact_keys: tuple[str, ...] = (),
) -> None:
    """Logs the metrics of one update of one seed to wandb and results.jsonl.

    metric_dict["evaluated"] says whether the evaluation metrics (keys with
    "_vs_") were computed in this update; they are logged, printed and kept in
    evals_by_seed[seed] = [(env_steps, {metric: value}), ...] only then.

    Exact metrics (exact_keys, e.g. Goofspiel's exploitability, see
    goofspiel_exploitability.EXACT_KEYS) are logged and printed only when
    metric_dict["exact_evaluated"], and kept in exact_by_seed the same way.
    """
    seed = int(seed_val)
    metrics = {k: np.asarray(v) for k, v in metric_dict.items()}
    # On the host: the device counter is int32 and wraps past 2**31 steps.
    env_steps = env_steps_after(metrics["update_step"], config)
    metrics["env_steps"] = env_steps
    exact_present = [k for k in exact_keys if k in metrics]
    if bool(metrics.pop("exact_evaluated", False)):
        exact = {k: float(metrics[k]) for k in exact_present}
        if exact_by_seed is not None:
            exact_by_seed.setdefault(seed, []).append((env_steps, exact))
        print(
            f"seed {seed} update {int(metrics['update_step'])} "
            f"({env_steps} env steps): exact "
            + ", ".join(f"{k} {v:+.4f}" for k, v in exact.items()),
            flush=True,
        )
    else:
        for k in exact_present:
            del metrics[k]
    evaluated = bool(metrics.pop("evaluated"))
    eval_keys = [k for k in metrics if "_vs_" in k and k not in exact_keys]
    if evaluated:
        evals = {k: float(metrics[k]) for k in eval_keys}
        evals_by_seed.setdefault(seed, []).append((env_steps, evals))
        print(
            f"seed {seed} update {int(metrics['update_step'])} "
            f"({env_steps} env steps): {format_eval(evals)}",
            flush=True,
        )
    else:
        for k in eval_keys:
            del metrics[k]
    results_log.log(metrics, seed)


def format_eval(evals: dict[str, float]) -> str:
    names = sorted(
        k[len("win_rate_"):]
        for k in evals
        if k.startswith("win_rate_") and not k.startswith("win_rate_decided_")
    )
    return "; ".join(
        f"{name} W/L/D {evals[f'win_rate_{name}']:.3f}/"
        f"{evals[f'loss_rate_{name}']:.3f}/{evals[f'draw_rate_{name}']:.3f} "
        f"(win rate of decided games {evals[f'win_rate_decided_{name}']:.3f}), "
        f"return {evals[f'avg_return_{name}']:.2f}, "
        f"length {evals[f'avg_episode_length_{name}']:.1f}"
        for name in names
    )


def print_final_exact(exact_by_seed: dict) -> None:
    """The last exact evaluation of every seed and the mean and std over
    seeds."""
    if not exact_by_seed:
        return
    finals = [exact_by_seed[s][-1][1] for s in sorted(exact_by_seed)]
    for key in finals[0]:
        values = [f[key] for f in finals]
        print(
            f"final {key}: mean {np.mean(values):.4f} std {np.std(values):.4f} "
            f"over {len(values)} seed(s): " + " ".join(f"{v:.4f}" for v in values)
        )


def print_final_evals(evals_by_seed: dict) -> None:
    """The last evaluation of every seed and the mean over seeds."""
    finals = {seed: evals[-1][1] for seed, evals in sorted(evals_by_seed.items())}
    for seed, evals in finals.items():
        print(f"final evaluation seed {seed}: {format_eval(evals)}")
    if finals:
        keys = next(iter(finals.values())).keys()
        mean = {k: float(np.mean([e[k] for e in finals.values()])) for k in keys}
        print(f"final evaluation, mean of {len(finals)} seed(s): {format_eval(mean)}")
