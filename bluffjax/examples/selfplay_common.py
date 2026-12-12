"""
Self-play training shared by the single-network self-play algorithms of
bluffjax/examples: PPO (ppo_common.py), PQN (pqn_common.py) and magnetic
mirror descent (mmd_common.py). An algorithm module defines the network, how
it acts and how it learns from a rollout; this module does everything else,
for any game:

- One network plays every seat. In a turn-based game (AECEnv) the player to
  act decides at every step; in a simultaneous-move game (ParallelEnv) every
  player decides at every step. Each player's decisions are credited with its
  own rewards (per_player_gae / per_player_q_lambda_targets for AECEnv,
  parallel_nfsp_common.per_agent_gae / per_agent_q_lambda_targets for
  ParallelEnv), so the same code runs any number of players; partners in a
  team game are paid their team's reward by the env and need nothing more. A
  game the env cuts off at its horizon (done without absorbing) has no known
  outcome: every player's last decision in it is left out of the loss.
- Sweeps: `sweep` maps scalar hyperparameters (the algorithm's SWEEPABLE) to
  lists of values; the run trains every point of their grid
  (itertools.product, in the order the keys are given) for num_seeds seeds,
  all vmapped in one program. Instance i is grid point i // num_seeds, seed
  i % num_seeds (grid points share seeds); it is logged as seed_index i with
  its hyperparameters as hp/<name>, its grid point and seed as hp/grid_index
  and hp/seed. Swept hyperparameters are traced per instance, the others stay
  Python constants. At most max_vmap_instances run in one program (GPU
  memory); more run as consecutive chunks.
- Evaluation, per game (Game; one constructor per game, kuhn_game to
  werewolf_game): the exact evaluation of the policy every
  exact_eval_interval updates and after the last one (0: never), when the
  game has one (Kuhn Poker, Leduc Hold'em, small two-player Goofspiel:
  exploitability, value_vs_random, and for Kuhn Poker and Leduc Hold'em the
  game/ metrics of the policy table); the evaluation against uniformly
  random legal play (compare: compare_episodes complete games every
  compare_interval updates and after the last one, *_vs_random); the
  step-based game metrics of every update's self-play rollout (game/, for
  the games of bluffjax.metrics.make_metrics). The evaluation uses its own
  random stream (kuhn_leduc_eval.eval_key): training doesn't depend on it.

Run directory {save_dir}/{job_type}_{timestamp}/ (run_utils.make_run_dir):
    config.yaml              resolved config, with num_update_steps and
                             half_update_steps
    sweep.json               the hp/ values of every instance
    results.jsonl            one record per update and instance (seed_index =
                             instance, wall_time, update_step, env_steps and
                             every metric sent to wandb)
    half/{name}_{i}.msgpack  if save_checkpoints: the algorithm's networks
    full/{name}_{i}.msgpack  (Algorithm.checkpoints) of instance i after
                             half_update_steps(num_update_steps) and after all
                             num_update_steps updates of the same run (the
                             schedules span the whole run)
Each file holds flax params without an instance axis; load one with
run_utils.load_params(path, network.init(rng, obs)), obs one player's
observation (env.obs_from_state). Mask illegal actions
(env.get_avail_actions) before the softmax or argmax.
"""

import datetime
import itertools
import json
import os
import time
from typing import Any, Callable, NamedTuple

from flax.training.train_state import TrainState
import jax
from jax import lax
from jax.experimental import io_callback
import jax.numpy as jnp
import numpy as np
import wandb

from bluffjax import make
from bluffjax.environments.env import AECEnv, ParallelEnv
from bluffjax.environments.leduc_holdem.leduc_holdem import MAX_ACTIONS_PER_ROUND
from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples.kuhn_leduc_eval import eval_key, vs_random_metrics
from bluffjax.examples.parallel_nfsp_common import (
    EvalResult,
    eval_metrics,
    evaluate_goofspiel,
    evaluate_kemps,
    per_agent_gae,
    per_agent_q_lambda_targets,
    print_final_evals,
    rotating_seats,
    sample_random_legal,
)
from bluffjax.examples.run_utils import (
    ResultsLog,
    env_steps_after,
    half_update_steps,
    make_run_dir,
    save_seed_params,
)
from bluffjax.metrics import GameMetrics, make_metrics, masked_totals, prefixed, rate
from bluffjax.metrics import kuhn_poker as kuhn_metrics
from bluffjax.metrics import leduc_holdem as leduc_metrics
from bluffjax.metrics.kemps import step_order
from bluffjax.utils.game_utils import goofspiel_exploitability as GE
from bluffjax.utils.game_utils import kuhn_exploitability as KE
from bluffjax.utils.game_utils import leduc_exploitability as LE
from bluffjax.utils.paths import REPO_ROOT
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

# act(params, obs, action_mask, rng) -> action, for any batch shape
Policy = Callable[[Any, FloatArray, BoolArray, PRNGKeyArray], IntArray]


# =============================================================================
# Games: the env and its evaluation
# =============================================================================


class ExactEval(NamedTuple):
    """The exact evaluation of a policy table over every decision state.

    tables: device pytree passed to train as an argument (not a closure: it
        can be large), e.g. goofspiel_exploitability.DeviceTables.
    inputs(tables) -> (obs (S, obs_dim), legal (S, num_actions)) of the S
        decision states (information states).
    device_metrics(tables, probs) -> {name: scalar}, computed on device when
        due; host_metrics(probs as float64 numpy) -> {name: float}, computed
        in the logging callback when due. A game has one of them.
    Both return exploitability and value_vs_random among their metrics.
    """

    tables: Any
    inputs: Callable[[Any], tuple[FloatArray, BoolArray]]
    device_metrics: Callable[[Any, FloatArray], dict] | None
    host_metrics: Callable[[np.ndarray], dict] | None


class Game(NamedTuple):
    """A game as a trainer sees it, built from the run's config by the game's
    constructor (kuhn_game, ..., werewolf_game) from config["env_kwargs"]
    (and, for the exact evaluation, config["exact_eval_interval"]).

    env: the environment (make(env_id, **config["env_kwargs"])).
    vs_random(policy, params, num_games, rng) -> {stat}_vs_random: num_games
        complete games of the policy against uniformly random legal play
        (eval_metrics' stats, and any of the game's own), jittable.
    step_metrics: the game/ metrics of self-play rollouts
        (bluffjax.metrics.make_metrics), or None.
    exact: the exact evaluation, or None.
    metrics_info(key, info) -> info, of one env: what step_metrics.step
        needs besides env.step's info, from the key given to env.step (Kemps:
        the step's player order); None if nothing.
    """

    env: AECEnv | ParallelEnv
    vs_random: Callable[[Policy, Any, int, PRNGKeyArray], dict]
    step_metrics: GameMetrics | None
    exact: ExactEval | None
    metrics_info: Callable[[PRNGKeyArray, dict], dict] | None = None


def kuhn_game(config: dict) -> Game:
    """Kuhn Poker: exploitability, value against random and the policy
    metrics (bluffjax.metrics.kuhn_poker) of the table at the 12 infosets,
    computed on the host. Chips per hand."""
    env = make("kuhn_poker", **config["env_kwargs"])

    def host_metrics(probs: np.ndarray) -> dict:
        return {
            "exploitability": KE.exploitability_from_policy_array(probs),
            "value_vs_random": KE.value_vs_random_from_policy_array(probs),
            **prefixed("game", kuhn_metrics.policy_metrics(probs)),
        }

    tables = (
        jnp.asarray(KE.INFOSET_OBS),
        jnp.ones((len(KE.INFOSETS), env.num_actions), dtype=jnp.bool_),
    )
    return Game(
        env=env,
        vs_random=_aec_vs_random(env),
        step_metrics=None,
        exact=_exact_if(config, ExactEval(tables, lambda t: t, None, host_metrics)),
    )


def leduc_game(config: dict) -> Game:
    """Leduc Hold'em: exploitability, value against random and the behaviour
    metrics (bluffjax.metrics.leduc_holdem) of the table at every infoset,
    computed on the host. Chips per hand."""
    env = make("leduc_holdem", **config["env_kwargs"])
    if env.horizon < 2 * MAX_ACTIONS_PER_ROUND:
        # A truncated hand pays 0, but exploitability is for the full game.
        raise ValueError(
            f"horizon={env.horizon} truncates Leduc hands (up to "
            f"{2 * MAX_ACTIONS_PER_ROUND} actions)"
        )

    def host_metrics(probs: np.ndarray) -> dict:
        return {
            "exploitability": LE.exploitability_from_policy_array(
                probs, LE._KEY_TO_IDX
            ),
            "value_vs_random": LE.value_vs_random_from_policy_array(
                probs, LE._KEY_TO_IDX
            ),
            **leduc_metrics.log_metrics("game", probs),
        }

    obs, legal = LE._infoset_inputs(LE._INFOSET_LIST)
    tables = (jnp.asarray(obs), jnp.asarray(legal))
    return Game(
        env=env,
        vs_random=_aec_vs_random(env),
        step_metrics=None,
        exact=_exact_if(config, ExactEval(tables, lambda t: t, None, host_metrics)),
    )


def goofspiel_game(config: dict) -> Game:
    """Goofspiel: with two players and at most GE.MAX_CARDS cards, the exact
    exploitability (NashConv / 2) and value against random over every
    decision state, on device; the bid metrics of bluffjax/metrics/goofspiel.py
    of every rollout. Points of the point difference."""
    env = make("goofspiel", **config["env_kwargs"])
    tables = GE.tables_for_training(config, env)

    def vs_random(act, params, num_games, rng):
        result = evaluate_goofspiel(
            env, act, params, _act_random, None, num_games, rng
        )
        return eval_metrics("vs_random", result)

    def device_metrics(tables, probs):
        return {
            "exploitability": GE.exploitability(tables, probs),
            "value_vs_random": GE.value_vs_random(tables, probs),
        }

    exact = None
    if tables is not None:
        exact = ExactEval(tables, lambda t: (t.obs, t.legal), device_metrics, None)
    return Game(
        env=env,
        vs_random=vs_random,
        step_metrics=make_metrics("goofspiel", env),
        exact=exact,
    )


def hul_game(config: dict) -> Game:
    """Heads-up Limit Texas Hold'em: the learner in one seat against random
    (one_seat_vs_random); the bluffjax/metrics/texas_limit_holdem.py metrics
    of every rollout. Chips per hand (blinds 1/2)."""
    return _step_metrics_game("texas_limit_holdem", config, one_seat_vs_random)


def hunl_game(config: dict) -> Game:
    """Heads-up No-Limit Texas Hold'em: the learner in one seat against
    random (one_seat_vs_random); the bluffjax/metrics/texas_nolimit_holdem.py
    metrics of every rollout. Chips per hand (blinds 1/2, stacks
    init_chips). The observation holds two raw chip counts (up to
    init_chips), fed to the networks unscaled."""
    return _step_metrics_game("texas_nolimit_holdem", config, one_seat_vs_random)


def five_card_draw_game(config: dict) -> Game:
    """5-Card Draw: the learner in one seat against random in every other
    (one_seat_vs_random); the bluffjax/metrics/five_card_draw.py metrics of
    every rollout. Chips per hand (blinds 1/2, stacks init_chips). The
    observation holds two raw chip counts (up to init_chips), fed to the
    networks unscaled."""
    return _step_metrics_game("five_card_draw", config, one_seat_vs_random)


def seven_card_stud_game(config: dict) -> Game:
    """7-Card Stud: the learner in one seat against random in every other
    (one_seat_vs_random); the bluffjax/metrics/seven_card_stud.py metrics of
    every rollout. Chips per hand (ante and bring-in 0.5, bets 1/2)."""
    return _step_metrics_game("seven_card_stud", config, one_seat_vs_random)


def bluff_game(config: dict) -> Game:
    """Bluff: the learner in one seat against random in every other
    (one_seat_vs_random: a win is emptying its hand first, +1, a loss
    another player doing so, -1 / (num_agents - 1), a draw a game cut off
    at the horizon, 0); the bluffjax/metrics/bluff.py metrics of every
    rollout. Random play rarely finishes a game: set the horizon in
    env_kwargs (the env default, 100, cuts off most games)."""
    return _step_metrics_game("bluff", config, one_seat_vs_random)


def kemps_game(config: dict) -> Game:
    """Kemps (simultaneous moves): the learner plays both partners of one
    team against random in the other team(s), the team rotating over the
    games (parallel_nfsp_common.evaluate_kemps; the env pays both partners
    their team's reward, and that is the learner's return); the
    bluffjax/metrics/kemps.py metrics of every rollout, which need the
    step's player order (metrics_info: metrics.kemps.step_order)."""
    env = make("kemps", **config["env_kwargs"])

    def vs_random(act, params, num_games, rng):
        result = evaluate_kemps(env, act, params, _act_random, None, num_games, rng)
        return eval_metrics("vs_random", result)

    def metrics_info(key, info):
        return {**info, "order": step_order(env, key)}

    return Game(
        env=env,
        vs_random=vs_random,
        step_metrics=make_metrics("kemps", env),
        exact=None,
        metrics_info=metrics_info,
    )


def werewolf_game(config: dict) -> Game:
    """Werewolf: the learner plays every player of one team (the werewolves
    or the village: villagers, doctor and seer) against random in the
    other, the team alternating over the games (werewolf_vs_random; the env
    pays every player its team's +10 / -10); the bluffjax/metrics/werewolf.py
    metrics of every rollout."""
    return _step_metrics_game("werewolf", config, werewolf_vs_random)


def _step_metrics_game(env_id: str, config: dict, vs_random: Callable) -> Game:
    """A turn-based game with step-based metrics and no exact evaluation;
    vs_random(env) -> Game.vs_random."""
    env = make(env_id, **config["env_kwargs"])
    return Game(
        env=env,
        vs_random=vs_random(env),
        step_metrics=make_metrics(env_id, env),
        exact=None,
    )


# =============================================================================
# Turn-based games against a baseline
# =============================================================================


class SeatGames(NamedTuple):
    """Complete turn-based games, the learner in seats `seats`."""

    returns: FloatArray  # (num_games, num_agents) total env reward of every seat
    length: FloatArray  # (num_games,) env steps
    seats: BoolArray  # (num_games, num_agents) the seats the learner played
    states: Any  # each game's final state

    def result(self) -> EvalResult:
        """Per game, the learner's return (the mean over its seats, which a
        team's env reward pays alike): a win if positive, a loss if
        negative, a draw if 0 (e.g. a split pot, or a game cut off at the
        horizon)."""
        seats = self.seats.astype(jnp.float32)
        ret = (self.returns * seats).sum(-1) / seats.sum(-1)
        return EvalResult(
            win=(ret > 0).astype(jnp.float32),
            loss=(ret < 0).astype(jnp.float32),
            draw=(ret == 0).astype(jnp.float32),
            ret=ret,
            length=self.length,
        )


def play_seat_games(
    env: AECEnv,
    learner: Policy,
    learner_params: Any,
    baseline: Policy,
    baseline_params: Any,
    sides: Callable[[PRNGKeyArray, Any], BoolArray],
    num_games: int,
    rng: PRNGKeyArray,
) -> SeatGames:
    """Plays num_games games of a turn-based game in parallel: in game g the
    learner decides for the seats sides(rng, reset states)[g] ((num_games,
    num_agents) bool) and the baseline for the others. Every game is played
    with env.step_env (no auto-reset) until it is done: over, or cut off at
    the env horizon."""
    rng_sides, rng_reset, rng_play = jax.random.split(rng, 3)
    states, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, num_games))
    seats = sides(rng_sides, states)
    step = jax.vmap(env.step_env)

    def where_games(games, new, old):
        return jnp.where(games.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

    def cond(carry):
        return ~carry[2].all()

    def body(carry):
        states, obs, finished, returns, length, rng = carry
        rng, rng_learner, rng_baseline, rng_step = jax.random.split(rng, 4)
        mask = jax.vmap(env.get_avail_actions)(states)
        learner_acts = _pick(seats, states.current_player_idx)
        action = jnp.where(
            learner_acts,
            learner(learner_params, obs, mask, rng_learner),
            baseline(baseline_params, obs, mask, rng_baseline),
        )
        next_states, next_obs, reward, _, done, _ = step(
            jax.random.split(rng_step, num_games), states, action
        )
        live = ~finished
        returns = returns + jnp.where(live[:, None], reward, 0.0)
        length = length + live
        states = jax.tree_util.tree_map(
            lambda new, old: where_games(live, new, old), next_states, states
        )
        obs = where_games(live, next_obs, obs)
        return states, obs, finished | done, returns, length, rng

    init = (
        states,
        obs,
        jnp.zeros((num_games,), dtype=bool),
        jnp.zeros(seats.shape, dtype=jnp.float32),
        jnp.zeros((num_games,), dtype=jnp.float32),
        rng_play,
    )
    states, _, _, returns, length, _ = lax.while_loop(cond, body, init)
    return SeatGames(returns=returns, length=length, seats=seats, states=states)


def one_seat_vs_random(env: AECEnv):
    """Game.vs_random: the learner in one seat, rotating over the games from a
    random seat (parallel_nfsp_common.rotating_seats; the env draws the
    first player of every game at random), random legal play in the others;
    eval_metrics of SeatGames.result."""

    def sides(rng, states):
        return rotating_seats(rng, states.current_player_idx.shape[0], env.num_agents)

    def vs_random(act, params, num_games, rng):
        games = play_seat_games(
            env, act, params, _act_random, None, sides, num_games, rng
        )
        return eval_metrics("vs_random", games.result())

    return vs_random


def werewolf_vs_random(env: AECEnv):
    """Game.vs_random of Werewolf: the learner plays every werewolf in game g
    if (offset + g) % 2 == 0 (random offset) and every village member
    otherwise, random legal play every other player; eval_metrics of
    SeatGames.result (every game has a winner: no draws), and the win rates
    by the learner's team, werewolf_win_rate_vs_random and
    human_win_rate_vs_random (NaN without a game on that team; the NFSP
    scripts' win_rate_as_werewolf_vs_random and win_rate_as_human_vs_random,
    renamed so that only eval_metrics' stats start with win_rate_), with
    learner_werewolf_frac_vs_random, the share of games it played the
    werewolves."""

    def sides(rng, states):
        num_games = states.roles.shape[0]
        offset = jax.random.randint(rng, (), 0, 2)
        werewolves = (offset + jnp.arange(num_games)) % 2 == 0
        return (states.roles == WEREWOLF) == werewolves[:, None]

    def vs_random(act, params, num_games, rng):
        games = play_seat_games(
            env, act, params, _act_random, None, sides, num_games, rng
        )
        result = games.result()
        werewolf = (games.seats & (games.states.roles == WEREWOLF)).any(-1)
        werewolf = werewolf.astype(jnp.float32)
        human = 1.0 - werewolf
        return {
            **eval_metrics("vs_random", result),
            "werewolf_win_rate_vs_random": rate(
                (result.win * werewolf).sum(), werewolf.sum()
            ),
            "human_win_rate_vs_random": rate((result.win * human).sum(), human.sum()),
            "learner_werewolf_frac_vs_random": werewolf.mean(),
        }

    return vs_random


def _act_random(params, obs, mask, rng):
    return sample_random_legal(mask, rng)


def _aec_vs_random(env: AECEnv):
    """kuhn_leduc_eval: the learner's position alternating over the hands."""

    def vs_random(act, params, num_games, rng):
        return vs_random_metrics(env, {"vs_random": (act, params)}, num_games, rng)

    return vs_random


def _exact_if(config: dict, exact: ExactEval) -> ExactEval | None:
    return exact if config["exact_eval_interval"] else None


# =============================================================================
# Hyperparameters and sweeps
# =============================================================================


def instances(config: dict, sweepable: tuple[str, ...]) -> list[dict]:
    """hp/<name> of every instance: the sweep grid times the seeds."""
    sweep = dict(config.get("sweep") or {})
    unknown = set(sweep) - set(sweepable)
    if unknown:
        raise ValueError(f"cannot sweep {sorted(unknown)}; sweepable: {sweepable}")
    keys = list(sweep)
    out = []
    for g, values in enumerate(itertools.product(*(sweep[k] for k in keys))):
        point = {k: float(config[k]) for k in sweepable}
        point.update({k: float(v) for k, v in zip(keys, values)})
        for s in range(config["num_seeds"]):
            out.append(
                {
                    **{f"hp/{k}": v for k, v in point.items()},
                    "hp/grid_index": g,
                    "hp/seed": s,
                }
            )
    return out


def swept_hparams(config: dict, insts: list[dict]) -> dict[str, FloatArray]:
    """{name: (num_instances,) values} of the swept hyperparameters only."""
    return {
        k: jnp.asarray([i[f"hp/{k}"] for i in insts], jnp.float32)
        for k in dict(config.get("sweep") or {})
    }


class HParams:
    """h[name]: the instance's value (traced) of a swept hyperparameter, the
    config's (a Python constant) otherwise."""

    def __init__(self, config: dict, swept: dict[str, FloatArray]) -> None:
        self.config = config
        self.swept = swept

    def __getitem__(self, name: str):
        return self.swept[name] if name in self.swept else self.config[name]


def linear_schedule(start, final_frac, num_steps: int) -> Callable:
    """count -> start, decaying linearly to start * final_frac after
    num_steps (1.0: constant)."""
    if not isinstance(final_frac, jax.Array) and final_frac == 1.0:
        return lambda count: start  # a constant, not swept: no arithmetic

    def schedule(count):
        frac_left = 1.0 - count / num_steps
        return start * (final_frac + (1.0 - final_frac) * frac_left)

    return schedule


# =============================================================================
# Training targets of a turn-based rollout
# =============================================================================


def _pick(arr: FloatArray, player: IntArray) -> FloatArray:
    """arr[n, player[n]] for an (N, num_agents) array."""
    return jnp.take_along_axis(arr, player[:, None], axis=-1).squeeze(-1)


def per_player_gae(
    values: FloatArray,
    rewards: FloatArray,
    dones: BoolArray,
    truncated: BoolArray,
    players: IntArray,
    last_value: FloatArray,
    last_player: IntArray,
    gamma: float,
    gae_lambda: float,
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """GAE along each player's own decisions in a turn-based rollout.

    Shapes: T steps, N envs, P players.
        values: (T, N) critic value of obs_t for the player acting at step t.
        rewards: (T, N, P) reward vector returned by env.step at step t.
        dones: (T, N) the game ended or was cut off at step t (the env then
            auto-resets).
        truncated: (T, N, P) the game was cut off at step t without being
            over for the player (done without absorbing).
        players: (T, N) player acting at step t.
        last_value: (N,) critic value of the observation after the last step.
        last_player: (N,) player to act after the last step.

    The reward of player p's decision at step t is the sum of p's rewards from
    step t up to p's next decision t' (so rewards paid on other players' steps
    are included), and the decision bootstraps from values[t']. If the game
    ends first the decision is terminal. At the rollout cut-off only the player
    to act has a next decision (bootstrap from last_value). The other players'
    trailing decisions in an unfinished game have no known outcome yet: they
    are marked invalid, and those players' earlier decisions truncate their
    lambda trace there (as GAE does at a cut-off). A game cut off at the
    horizon is handled the same way for every player it was cut off for.

    Returns:
        advantages (T, N), value targets (T, N), valid (T, N).
    """
    num_agents = rewards.shape[-1]
    last_onehot = jax.nn.one_hot(last_player, num_agents, dtype=jnp.bool_)
    zeros = jnp.zeros(last_onehot.shape, dtype=jnp.float32)
    # Per player, about its next decision (going backwards): value, advantage
    # (0 if the trace stops there), whether its outcome is known, whether the
    # game ends before it, and the reward collected since the decision being
    # processed.
    init = (
        jnp.where(last_onehot, last_value[:, None], 0.0),
        zeros,
        last_onehot,
        jnp.zeros_like(last_onehot),
        zeros,
    )

    def body(carry, x):
        next_value, next_adv, known, terminal, reward_acc = carry
        value, reward, done, trunc, player = x
        # Steps after a game-ending step belong to the next game. A game that
        # ended is terminal; a cut-off one has unknown outcomes.
        game_over = done[:, None]
        cut = game_over & trunc
        next_value = jnp.where(game_over, 0.0, next_value)
        next_adv = jnp.where(game_over, 0.0, next_adv)
        known = jnp.where(cut, False, known | game_over)
        terminal = jnp.where(cut, False, terminal | game_over)
        reward_acc = jnp.where(game_over, 0.0, reward_acc) + reward

        not_terminal = 1.0 - _pick(terminal, player).astype(jnp.float32)
        delta = (
            _pick(reward_acc, player)
            + gamma * not_terminal * _pick(next_value, player)
            - value
        )
        adv = delta + gamma * gae_lambda * not_terminal * _pick(next_adv, player)
        valid = _pick(known, player)
        adv = jnp.where(valid, adv, 0.0)

        acting = jax.nn.one_hot(player, num_agents, dtype=jnp.bool_)
        next_value = jnp.where(acting, value[:, None], next_value)
        next_adv = jnp.where(acting, adv[:, None], next_adv)
        known = known | acting
        terminal = terminal & ~acting
        reward_acc = jnp.where(acting, 0.0, reward_acc)
        return (next_value, next_adv, known, terminal, reward_acc), (adv, valid)

    _, (advantages, valid) = lax.scan(
        body, init, (values, rewards, dones, truncated, players), reverse=True
    )
    return advantages, advantages + values, valid


def per_player_q_lambda_targets(
    q_max: FloatArray,
    rewards: FloatArray,
    dones: BoolArray,
    truncated: BoolArray,
    players: IntArray,
    traces: FloatArray,
    last_q_max: FloatArray,
    last_player: IntArray,
    gamma: float,
) -> tuple[FloatArray, BoolArray]:
    """Peng's Q(lambda) targets along each player's own decisions in a
    turn-based rollout.

    Shapes: T steps, N envs, P players.
        q_max: (T, N) max over legal actions of Q(obs_t) (player acting at t).
        rewards, dones, truncated, players, last_player: as in per_player_gae.
        traces: (T, N) trace coefficient of the decision at t (lambda; 0 cuts
            the trace there).
        last_q_max: (N,) max over legal actions of Q at the observation after
            the last step.

    For player p's decision at step t with next own decision t' in the same
    game, R = p's rewards from step t up to t' (rewards paid on other players'
    steps included) and
        G_t = R + gamma * ((1 - c) * q_max[t'] + c * G_t'),  c = traces[t'],
    i.e. Peng's Q(lambda) as in PQN. If the game ends first, G_t = R. At the
    rollout cut-off only the player to act has a next decision (G_t = R +
    gamma * last_q_max). The other players' trailing decisions in an
    unfinished game have no known outcome yet: they are marked invalid, and
    those players' earlier decisions bootstrap from q_max there without the
    trace. A game cut off at the horizon is handled the same way for every
    player it was cut off for.

    Returns:
        targets (T, N), valid (T, N).
    """
    num_agents = rewards.shape[-1]
    last_onehot = jax.nn.one_hot(last_player, num_agents, dtype=jnp.bool_)
    zeros = jnp.zeros(last_onehot.shape, dtype=jnp.float32)
    last_q = jnp.where(last_onehot, last_q_max[:, None], 0.0)
    # Per player, about its next decision (going backwards): q_max, return
    # (= q_max if the trace stops there), trace coefficient, whether its
    # outcome is known, whether the game ends before it, and the reward
    # collected since the decision being processed.
    init = (last_q, last_q, zeros, last_onehot, jnp.zeros_like(last_onehot), zeros)

    def body(carry, x):
        next_q, next_return, next_trace, known, terminal, reward_acc = carry
        q_max_t, reward, done, trunc, player, trace = x
        game_over = done[:, None]
        cut = game_over & trunc
        known = jnp.where(cut, False, known | game_over)
        terminal = jnp.where(cut, False, terminal | game_over)
        reward_acc = jnp.where(game_over, 0.0, reward_acc) + reward

        not_terminal = 1.0 - _pick(terminal, player).astype(jnp.float32)
        c = _pick(next_trace, player)
        bootstrap = (1.0 - c) * _pick(next_q, player) + c * _pick(next_return, player)
        ret = _pick(reward_acc, player) + gamma * not_terminal * bootstrap
        valid = _pick(known, player)

        acting = jax.nn.one_hot(player, num_agents, dtype=jnp.bool_)
        next_q = jnp.where(acting, q_max_t[:, None], next_q)
        next_return = jnp.where(
            acting, jnp.where(valid, ret, q_max_t)[:, None], next_return
        )
        next_trace = jnp.where(acting, trace[:, None], next_trace)
        known = known | acting
        terminal = terminal & ~acting
        reward_acc = jnp.where(acting, 0.0, reward_acc)
        carry = (next_q, next_return, next_trace, known, terminal, reward_acc)
        return carry, (jnp.where(valid, ret, 0.0), valid)

    _, (targets, valid) = lax.scan(
        body, init, (q_max, rewards, dones, truncated, players, traces), reverse=True
    )
    return targets, valid


# =============================================================================
# Rollouts
# =============================================================================


class Transition(NamedTuple):
    """One env step of every env. Decision fields have the decision shape:
    (num_envs,) in a turn-based game (the player to act), (num_envs,
    num_agents) in a simultaneous-move game (every player)."""

    obs: FloatArray
    action_mask: BoolArray
    action: IntArray
    aux: dict  # the algorithm's per-decision values (Algorithm.act)
    reward: FloatArray  # (num_envs, num_agents) env reward of every player
    done: BoolArray  # (num_envs,) the game ended or was cut off
    truncated: BoolArray  # (num_envs, num_agents) cut off without being over
    player: IntArray | None  # (num_envs,) player to act (turn-based games)
    game_return: FloatArray  # (num_envs, num_agents) rewards of the game so far
    game_length: IntArray  # (num_envs,) steps of the game so far, this one included
    game_counts: dict  # step-based game metrics of the step, credited per player


class Rollout(NamedTuple):
    """What an algorithm's update sees: the transitions (T leading axis) and
    the state after the last step."""

    tr: Transition
    last_obs: FloatArray
    last_mask: BoolArray
    last_player: IntArray | None  # (num_envs,) turn-based games
    # Decisions the trained network took, of the decision shape; None: all
    # of them. A frozen-opponent exploiter (exploiter_common.py) shares its
    # games with a frozen policy, whose decisions stay out of the loss.
    learner: BoolArray | None = None


def is_parallel(env) -> bool:
    if isinstance(env, ParallelEnv):
        return True
    if isinstance(env, AECEnv):
        return False
    raise TypeError(f"{type(env).__name__} is neither an AECEnv nor a ParallelEnv")


def gae(
    parallel: bool,
    rollout: Rollout,
    values: FloatArray,
    last_value: FloatArray,
    gamma,
    gae_lambda,
):
    """Per-player (AECEnv) or per-agent (ParallelEnv) GAE of a rollout:
    advantages, value targets and valid, of the decision shape (valid only at
    rollout.learner's decisions when it is set)."""
    tr = rollout.tr
    if parallel:
        advantages, targets, valid = per_agent_gae(
            values,
            tr.reward,
            jnp.broadcast_to(tr.done[..., None], tr.reward.shape),
            tr.truncated,
            last_value,
            gamma,
            gae_lambda,
        )
    else:
        advantages, targets, valid = per_player_gae(
            values,
            tr.reward,
            tr.done,
            tr.truncated,
            tr.player,
            last_value,
            rollout.last_player,
            gamma,
            gae_lambda,
        )
    return advantages, targets, _learner_only(rollout, valid)


def _learner_only(rollout: Rollout, valid: BoolArray) -> BoolArray:
    return valid if rollout.learner is None else valid & rollout.learner


def q_lambda_targets(
    parallel: bool,
    rollout: Rollout,
    q_max: FloatArray,
    traces: FloatArray,
    last_q_max: FloatArray,
    gamma,
):
    """Per-player (AECEnv) or per-agent (ParallelEnv) Peng's Q(lambda)
    targets of a rollout and valid, of the decision shape (valid only at
    rollout.learner's decisions when it is set)."""
    tr = rollout.tr
    if parallel:
        targets, valid = per_agent_q_lambda_targets(
            q_max,
            tr.reward,
            jnp.broadcast_to(tr.done[..., None], tr.reward.shape),
            tr.truncated,
            traces,
            last_q_max,
            gamma,
        )
    else:
        targets, valid = per_player_q_lambda_targets(
            q_max,
            tr.reward,
            tr.done,
            tr.truncated,
            tr.player,
            traces,
            last_q_max,
            rollout.last_player,
            gamma,
        )
    return targets, _learner_only(rollout, valid)


def minibatch_epochs(
    train_state: TrainState,
    data: Any,
    decision_dims: int,
    num_epochs: int,
    num_minibatches: int,
    rng: PRNGKeyArray,
    minibatch_step: Callable,
):
    """num_epochs passes over the decisions of a rollout, each over a new
    permutation in num_minibatches minibatches: minibatch_step(train_state,
    minibatch) -> (train_state, stats) on every one. data: pytree whose leaves
    have the decision_dims leading decision axes (T, num_envs[, num_agents]).
    Returns the train state and the stats averaged over every minibatch."""
    flat = jax.tree_util.tree_map(
        lambda x: x.reshape((-1,) + x.shape[decision_dims:]), data
    )
    num_decisions = jax.tree_util.tree_leaves(flat)[0].shape[0]
    if num_decisions % num_minibatches:
        raise ValueError(
            f"num_minibatches ({num_minibatches}) must divide the "
            f"{num_decisions} decisions of an update"
        )

    def epoch(carry, unused):
        train_state, rng = carry
        rng, rng_permute = jax.random.split(rng)
        permutation = jax.random.permutation(rng_permute, num_decisions)
        minibatches = jax.tree_util.tree_map(
            lambda x: jnp.take(x, permutation, axis=0).reshape(
                (num_minibatches, -1) + x.shape[1:]
            ),
            flat,
        )
        train_state, stats = lax.scan(minibatch_step, train_state, minibatches)
        return (train_state, rng), stats

    (train_state, _), stats = lax.scan(epoch, (train_state, rng), None, num_epochs)
    return train_state, jax.tree_util.tree_map(jnp.mean, stats)


def masked_mean(x: FloatArray, mask: FloatArray) -> FloatArray:
    return (x * mask).sum() / jnp.maximum(mask.sum(), 1.0)


# =============================================================================
# Algorithms
# =============================================================================


class Algorithm:
    """Interface of a self-play algorithm (ppo_common.PPO, pqn_common.PQN,
    mmd_common.MMD). Methods run inside the jitted train function; h is the
    instance's HParams.

    SWEEPABLE: scalar hyperparameters a sweep may vary.
    num_act_keys: random keys act() takes.
    network: the flax module one player's observation goes through.
    """

    SWEEPABLE: tuple[str, ...] = ()
    num_act_keys: int = 1

    def __init__(self, config: dict, env) -> None:
        self.config = config
        self.env = env
        self.parallel = is_parallel(env)
        self.decision_dims = 3 if self.parallel else 2  # (T, num_envs[, agents])
        self.num_gradient_steps = (
            config["num_update_steps"]
            * config["num_epochs"]
            * config["num_minibatches"]
        )

    def optimizer(self, h: HParams):
        """(optax transformation, learning-rate schedule of the step count)."""
        raise NotImplementedError

    def init_extra(self, params: Any) -> Any:
        """State the algorithm carries besides the train state (e.g. MMD's
        magnet); () if none."""
        return ()

    def act(self, params, obs, action_mask, keys, update_step, h: HParams):
        """-> (action, aux, probs): the actions of every decision, the
        per-decision values the update needs (dict) and the action
        probabilities of the distribution the actions were drawn from (for
        the step-based game metrics)."""
        raise NotImplementedError

    def update(self, train_state, extra, rollout: Rollout, rng, update_step, h):
        """-> (train_state, extra, metrics) after learning from one rollout."""
        raise NotImplementedError

    def eval_act(self, params, obs, action_mask, rng) -> IntArray:
        """The output policy, as it plays the evaluation against random."""
        raise NotImplementedError

    def eval_probs(self, params, obs, legal) -> FloatArray:
        """The output policy's action probabilities (exact evaluation)."""
        raise NotImplementedError

    def exact_extra(self, extra) -> dict[str, Any]:
        """{prefix: params} of further networks whose exploitability is
        logged as {prefix}exploitability with the exact evaluation."""
        return {}

    def checkpoints(self, params, extra) -> dict[str, Any]:
        """{file name: params} saved at half and full budget."""
        raise NotImplementedError


# =============================================================================
# Training
# =============================================================================


class RunnerState(NamedTuple):
    train_state: TrainState
    extra: Any  # Algorithm.init_extra
    state: Any  # env states
    obs: FloatArray
    game_return: FloatArray  # (num_envs, num_agents) rewards so far this game
    game_length: IntArray  # (num_envs,) steps so far this game
    metric_carry: Any  # per-env carry of the step-based game metrics
    half: Any  # Algorithm.checkpoints after half_update_steps updates
    update_step: IntArray
    rng: PRNGKeyArray


class Logs:
    """Host-side records filled by the logging callback."""

    def __init__(self) -> None:
        self.results: ResultsLog | None = None
        self.instances: list[dict] = []
        self.evals: dict[int, list] = {}  # instance -> [(env_steps, {metric: value})]
        self.exact: dict[int, list] = {}  # instance -> [(env_steps, {metric: value})]


def exact_due(update, config: dict):
    """Exact evaluation after update `update` (counted from 0)."""
    last = config["num_update_steps"] - 1
    return (update % config["exact_eval_interval"] == 0) | (update == last)


def compare_due(update, config: dict):
    last = config["num_update_steps"] - 1
    return (update % config["compare_interval"] == 0) | (update == last)


def probs_in_chunks(fn, obs: FloatArray, legal: BoolArray, chunk: int = 32768):
    """fn(obs, legal) row-wise in chunks of `chunk` rows (lax.map), so a
    network never holds the activations of every decision state at once
    (632,420 in Goofspiel with 6 cards)."""
    num = obs.shape[0]
    if num <= chunk:
        return fn(obs, legal)
    pad = -num % chunk

    def chunks(x):
        x = jnp.concatenate([x, jnp.zeros((pad,) + x.shape[1:], x.dtype)])
        return x.reshape((-1, chunk) + x.shape[1:])

    out = lax.map(lambda ol: fn(*ol), (chunks(obs), chunks(legal)))
    return out.reshape((-1,) + out.shape[2:])[:num]


def _zeros_like_shapes(fn):
    shapes = jax.eval_shape(fn)
    return lambda: jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)


def make_train(config: dict, game: Game, algo: Algorithm, logs: Logs) -> Callable:
    """train(rng, instance, swept, tables, num_updates=None) -> RunnerState of
    one instance: swept holds its swept hyperparameters (swept_hparams),
    tables the exact evaluation's (game.exact.tables, or None). num_updates
    (default all num_update_steps) stops the same run early."""
    env = game.env
    parallel = algo.parallel
    num_envs = config["num_envs"]
    num_steps = config["num_steps_per_env_per_update"]
    num_updates_total = config["num_update_steps"]
    num_half = half_update_steps(num_updates_total)
    gm = game.step_metrics
    exact = game.exact

    def logging_callback(instance, metrics, exact_tables) -> None:
        log_update(logs, config, exact, int(instance), metrics, exact_tables)

    def train(rng, instance, swept, tables, num_updates: int | None = None):
        h = HParams(config, swept)
        rng, rng_reset, rng_init = jax.random.split(rng, 3)
        state, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, num_envs))
        params = algo.network.init(rng_init, obs)
        tx, lr_schedule = algo.optimizer(h)
        train_state = TrainState.create(apply_fn=algo.network.apply, params=params, tx=tx)
        extra = algo.init_extra(params)

        def env_step(rs: RunnerState, unused):
            keys = jax.random.split(rs.rng, 2 + algo.num_act_keys)
            rng, act_keys, rng_step = keys[0], keys[1:-1], keys[-1]
            action_mask = jax.vmap(env.get_avail_actions)(rs.state)
            action, aux, probs = algo.act(
                rs.train_state.params, rs.obs, action_mask, act_keys, rs.update_step, h
            )
            step_keys = jax.random.split(rng_step, num_envs)
            next_state, next_obs, reward, absorbing, done, info = jax.vmap(env.step)(
                step_keys, rs.state, action
            )
            truncated = done[:, None] & ~absorbing
            if gm is None:
                metric_carry, game_counts = rs.metric_carry, {}
            else:
                if not parallel:  # the acting player's distribution in its row
                    probs = jnp.broadcast_to(
                        probs[:, None], (num_envs, env.num_agents, probs.shape[-1])
                    )
                if game.metrics_info is not None:
                    info = jax.vmap(game.metrics_info)(step_keys, info)
                metric_carry, game_counts = jax.vmap(gm.step)(
                    rs.metric_carry, rs.state, action, next_state, reward, done, info,
                    probs,
                )
            game_return = rs.game_return + reward
            game_length = rs.game_length + 1
            transition = Transition(
                obs=rs.obs,
                action_mask=action_mask,
                action=action,
                aux=aux,
                reward=reward,
                done=done,
                truncated=truncated,
                player=None if parallel else rs.state.current_player_idx,
                game_return=game_return,
                game_length=game_length,
                game_counts=game_counts,
            )
            rs = rs._replace(
                state=next_state,
                obs=next_obs,
                game_return=jnp.where(done[:, None], 0.0, game_return),
                game_length=jnp.where(done, 0, game_length),
                metric_carry=metric_carry,
                rng=rng,
            )
            return rs, transition

        def update_step(rs: RunnerState, unused):
            rs, tr = lax.scan(env_step, rs, None, num_steps)
            rng, rng_update = jax.random.split(rs.rng)
            rollout = Rollout(
                tr=tr,
                last_obs=rs.obs,
                last_mask=jax.vmap(env.get_avail_actions)(rs.state),
                last_player=None if parallel else rs.state.current_player_idx,
            )
            train_state, extra, metric = algo.update(
                rs.train_state, rs.extra, rollout, rng_update, rs.update_step, h
            )
            u = rs.update_step
            params = train_state.params

            # Self-play statistics of the games that ended in this rollout.
            episodes = tr.done.sum()
            agent_end = jnp.broadcast_to(tr.done[..., None], tr.game_return.shape)
            metric.update(
                {
                    "update_step": u,
                    "episodes_completed": episodes,
                    "episodes_truncated_frac": (tr.done & tr.truncated.any(-1)).sum()
                    / jnp.maximum(episodes, 1),
                    "ep_length_avg": jnp.where(tr.done, tr.game_length, 0).sum()
                    / jnp.maximum(episodes, 1),
                    "return_abs_per_episode": (jnp.abs(tr.game_return) * agent_end).sum()
                    / jnp.maximum(agent_end.sum(), 1),
                    "lr": lr_schedule(train_state.step),
                }
            )
            if gm is not None:
                totals = masked_totals(
                    tr.game_counts, jnp.ones(tr.game_return.shape, dtype=bool)
                )
                metric.update(prefixed("game", gm.summarize(totals)))

            # Evaluation against random, from a stream of its own.
            if config["compare"]:
                evaluated = compare_due(u, config)

                def compare():
                    return game.vs_random(
                        algo.eval_act, params, config["compare_episodes"],
                        eval_key(rs.rng),
                    )

                metric.update(lax.cond(evaluated, compare, _zeros_like_shapes(compare)))
            else:
                evaluated = jnp.array(False)
            metric["evaluated"] = evaluated

            # Exact evaluation of the output policy (and of
            # Algorithm.exact_extra): its metrics on device (metric["exact"])
            # or the policy tables for the host (exact_tables), when due.
            exact_tables = {}
            if exact is not None:
                due = exact_due(u, config)
                metric["exact_evaluated"] = due
                obs_s, legal = exact.inputs(tables)
                nets = {"": params, **algo.exact_extra(extra)}

                def table(p):
                    return probs_in_chunks(
                        lambda o, l: algo.eval_probs(p, o, l), obs_s, legal
                    )

                if exact.device_metrics is not None:

                    def compute():
                        return merge_exact(
                            {pre: exact.device_metrics(tables, table(p))
                             for pre, p in nets.items()}
                        )

                    metric["exact"] = lax.cond(due, compute, _zeros_like_shapes(compute))
                else:
                    exact_tables = {pre: table(p) for pre, p in nets.items()}

            io_callback(logging_callback, None, instance, metric, exact_tables)

            take_half = u + 1 == num_half
            half = jax.tree_util.tree_map(
                lambda new, old: jnp.where(take_half, new, old),
                algo.checkpoints(params, extra),
                rs.half,
            )
            rs = rs._replace(
                train_state=train_state, extra=extra, half=half,
                update_step=u + 1, rng=rng,
            )
            return rs, None

        init = RunnerState(
            train_state=train_state,
            extra=extra,
            state=state,
            obs=obs,
            game_return=jnp.zeros((num_envs, env.num_agents), jnp.float32),
            game_length=jnp.zeros((num_envs,), jnp.int32),
            metric_carry=()
            if gm is None
            else jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), gm.init_carry()
            ),
            half=algo.checkpoints(params, extra),
            update_step=jnp.array(0, jnp.int32),
            rng=rng,
        )
        final, _ = lax.scan(
            update_step, init, None,
            num_updates_total if num_updates is None else num_updates,
        )
        return final

    return train


# =============================================================================
# Host-side logging (through jax.experimental.io_callback)
# =============================================================================


def is_eval_metric(key: str) -> bool:
    """Metrics of the evaluation against random (not the exact value_*)."""
    return "_vs_" in key and not key.startswith("value_")


def merge_exact(by_prefix: dict[str, dict]) -> dict:
    """The exact metrics of the output policy (prefix "") and the
    exploitability of every further network, as {prefix}exploitability."""
    out = dict(by_prefix[""])
    for prefix, m in by_prefix.items():
        if prefix:
            out[f"{prefix}exploitability"] = m["exploitability"]
    return out


def log_update(
    logs: Logs, config: dict, exact: ExactEval | None, instance: int,
    metric_dict: dict, exact_tables: dict,
) -> None:
    """Logs the metrics of one update of one instance to wandb and
    results.jsonl: the evaluation against random only when it ran, the exact
    metrics only when due (computed here from exact_tables when the game's
    exact metrics are the host's). Keeps the evaluations in logs.evals and
    the exact metrics (but the game/ ones) in logs.exact."""
    metric_dict = dict(metric_dict)
    device_exact = metric_dict.pop("exact", {})
    metrics = {k: np.asarray(v) for k, v in metric_dict.items()}
    if logs.instances:
        metrics.update(logs.instances[instance])
    update = int(metrics["update_step"])
    # On the host: the device counter is int32 and wraps past 2**31 steps.
    env_steps = env_steps_after(update, config)
    metrics["env_steps"] = env_steps

    if bool(metrics.pop("evaluated")):
        evals = {k: float(v) for k, v in metrics.items() if is_eval_metric(k)}
        logs.evals.setdefault(instance, []).append((env_steps, evals))
    else:
        metrics = {k: v for k, v in metrics.items() if not is_eval_metric(k)}

    if exact is not None and bool(metrics.pop("exact_evaluated")):
        if exact.host_metrics is None:
            values = {k: float(v) for k, v in device_exact.items()}
        else:
            values = merge_exact(
                {pre: exact.host_metrics(np.asarray(t, dtype=np.float64))
                 for pre, t in exact_tables.items()}
            )
        metrics.update(values)
        kept = {k: v for k, v in values.items() if not k.startswith("game/")}
        logs.exact.setdefault(instance, []).append((env_steps, kept))
        print(
            f"instance {instance} update {update + 1}/{config['num_update_steps']} "
            f"({env_steps} env steps): "
            + ", ".join(f"{k} {v:+.4f}" for k, v in kept.items()),
            flush=True,
        )
    logs.results.log(metrics, instance)


def print_sweep_summary(logs: Logs) -> None:
    """Final exploitability of every grid point (mean, std over its seeds)."""
    if not logs.exact:
        return
    by_grid: dict[int, list[float]] = {}
    for i, inst in enumerate(logs.instances):
        if i in logs.exact:
            by_grid.setdefault(int(inst["hp/grid_index"]), []).append(
                logs.exact[i][-1][1]["exploitability"]
            )
    swept = [k for k in logs.instances[0] if k not in ("hp/seed", "hp/grid_index")]
    for g, vals in sorted(by_grid.items(), key=lambda kv: np.mean(kv[1])):
        point = next(i for i in logs.instances if i["hp/grid_index"] == g)
        varying = [k for k in swept if len({i[k] for i in logs.instances}) > 1]
        hps = " ".join(f"{k[3:]}={point[k]:g}" for k in varying)
        print(
            f"grid {g}: final exploitability {np.mean(vals):.4f} "
            f"std {np.std(vals):.4f} over {len(vals)} seed(s) | {hps}"
        )


# =============================================================================
# Runs
# =============================================================================


def prepare_config(config: dict) -> dict:
    """Adds num_update_steps and half_update_steps."""
    config["num_update_steps"] = int(
        config["num_timesteps"]
        // config["num_envs"]
        // config["num_steps_per_env_per_update"]
    )
    config["half_update_steps"] = half_update_steps(config["num_update_steps"])
    return config


def run(
    config: dict,
    make_game: Callable[[dict], Game],
    algorithm: type[Algorithm],
) -> str:
    """Trains every instance (sweep grid x num_seeds), logging to
    results.jsonl and wandb, saves the checkpoints and returns the run
    directory."""
    config = prepare_config(config)
    game = make_game(config)
    algo = algorithm(config, game.env)
    logs = Logs()
    logs.instances = instances(config, algo.SWEEPABLE)
    train = make_train(config, game, algo, logs)
    run_dir = make_run_dir(config)
    with open(os.path.join(run_dir, "sweep.json"), "w") as f:
        json.dump(logs.instances, f, indent=1)
    wandb_runs = []
    try:
        group = config["env_name"] + datetime.datetime.now().strftime(
            "_%Y-%m-%d_%H-%M-%S"
        )
        wandb_runs = [
            wandb.init(
                project=config["project"],
                group=group,
                job_type=f"{config['job_type']}_{config['env_name']}",
                name=f"{config['seed']}_{i}",
                config={**config, **inst},
                mode=None if config["wandb"] else "disabled",
                dir=str(REPO_ROOT),
                reinit="create_new",
            )
            for i, inst in enumerate(logs.instances)
        ]
        logs.results = ResultsLog(run_dir, wandb_runs)
        num = len(logs.instances)
        print(f"Run directory: {run_dir}; {num} instance(s)")

        tables = None if game.exact is None else game.exact.tables
        seed_keys = jax.random.split(jax.random.PRNGKey(config["seed"]), config["num_seeds"])
        rngs = seed_keys[jnp.asarray([int(i["hp/seed"]) for i in logs.instances])]
        ids = jnp.arange(num)
        swept = swept_hparams(config, logs.instances)
        num_chunks = -(-num // config["max_vmap_instances"])
        size = -(-num // num_chunks)
        train_vjit = jax.jit(jax.vmap(train, in_axes=(0, 0, 0, None)))
        compiled = {}  # chunk size -> compiled program
        run_time = 0.0
        finals = []
        for c in range(num_chunks):
            sl = slice(c * size, min(num, (c + 1) * size))
            args = (rngs[sl], ids[sl], jax.tree_util.tree_map(lambda x: x[sl], swept))
            if sl.stop - sl.start not in compiled:
                start = time.time()
                compiled[sl.stop - sl.start] = train_vjit.lower(*args, tables).compile()
                print(f"Compiled in {time.time() - start:.1f} s", flush=True)
            start = time.time()
            finals.append(jax.block_until_ready(compiled[sl.stop - sl.start](*args, tables)))
            jax.effects_barrier()  # every logging callback has run
            run_time += time.time() - start
            print(
                f"Chunk {c + 1}/{num_chunks} (instances {sl.start}..{sl.stop - 1}) "
                f"done after {run_time:.1f} s of training",
                flush=True,
            )
        # Chunks of unequal size compile separately, so their static fields
        # (the optimizer's functions) differ: merge the arrays under the first
        # chunk's structure.
        final = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(finals[0]),
            [
                jnp.concatenate(xs)
                for xs in zip(*(jax.tree_util.tree_leaves(f) for f in finals))
            ],
        )
        env_steps = env_steps_after(config["num_update_steps"] - 1, config)
        print(
            f"Trained {num} instance(s) x {env_steps} env steps in {run_time:.1f} s "
            f"(evaluations included, compilation not)"
        )
        print_final_evals(logs.evals)
        print_sweep_summary(logs)
        if config["save_checkpoints"]:
            full = algo.checkpoints(final.train_state.params, final.extra)
            for stage, nets in (("half", final.half), ("full", full)):
                for name, params in nets.items():
                    save_seed_params(run_dir, stage, name, params, range(num))
            print(f"Saved checkpoints to {run_dir}")
    finally:
        for wandb_run in wandb_runs:
            wandb_run.finish()
        print("Finished.")
    return run_dir

