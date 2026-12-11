"""
R-NaD (Regularised Nash Dynamics; Perolat et al. 2022, "Mastering the game of
Stratego with model-free multiagent reinforcement learning", the DeepNash
algorithm) in self-play, shared by bluffjax/examples/kuhn/kuhn_rnad.py and
bluffjax/examples/leduc/leduc_rnad.py.

The algorithm follows OpenSpiel's reference implementation
(open_spiel/python/algorithms/rnad/rnad.py, OpenSpiel 1.5), function by
function; bluffjax/tests/test_rnad.py checks every piece against it:

- One network with a shared torso and a policy and a value head plays every
  seat (the observation encodes the acting player's position). Four copies of
  its parameters: `params` (trained, and the one that acts), `params_target`
  (Polyak average of params, rate target_network_avg; its policy is the
  output policy of the algorithm and its value is the v-trace baseline) and
  the regularisation networks `params_prev`, `params_prev_`.
- Reward transformation: the acting player's policy is regularised by
  log(pi / pi_reg) with weight eta_reward_transform, where log pi_reg =
  alpha * log pi_prev + (1 - alpha) * log pi_prev_ mixes the last two
  regularisation policies (alpha rises from 0 to 1 over the first half of
  each regularisation iteration). The penalty is the acting player's and a
  bonus for all the others (`v_trace`).
- Per-player v-trace (`v_trace`, gamma = 1, lambda = 1, rho = inf, c =
  c_vtrace) gives the value targets (on the target network's values) and the
  q-value estimates of all actions of every decision of the player.
- NeuRD loss (`neurd_loss`) on the logits centred over the legal actions,
  with the advantage clipped to [-nerd_clip, nerd_clip] and no push past
  +-nerd_beta; squared value loss. Both are averaged over each player's
  decisions and summed over players.
- Adam with b1 = adam_b1 (0: no momentum) and eps_root = 0, the step scaled
  by -learning_rate and then clipped elementwise to [-clip_gradient,
  clip_gradient] (`make_optimizer`), as in OpenSpiel.
- Regularisation schedule (`regularisation_schedule`, `schedule_step`):
  iterations of entropy_schedule_size learner steps, repeated
  entropy_schedule_repeats times (the last size forever). At the last step of
  an iteration, after the target update, params_prev_ <- params_prev and
  params_prev <- params_target.

Rollouts (the one deviation from OpenSpiel's data collection). OpenSpiel
plays batch_size fresh episodes from the start at every learner step and pads
each with invalid steps up to trajectory_max. Here num_envs vmapped envs play
on with auto-reset, num_steps_per_env_per_update new steps each per learner
step, so episodes run across updates. The learner trains on a window made of
the last `context` = max_episode_length - 1 steps of the previous window
followed by the new steps, and on exactly the steps of the episodes that end
in the new steps (`complete_episode_mask`); these episodes lie entirely in the
window, because an episode is at most max_episode_length steps long. Every
episode is thus trained on once, whole, in the update in which it ends, like
OpenSpiel's complete episodes; consecutive episodes of an env in the window
are separated by `done` (the step that ends an episode), where v-trace starts
afresh, as it does at OpenSpiel's padding. Differences that remain: the
number of episodes per update varies (OpenSpiel: exactly batch_size; here
num_envs * num_steps_per_env_per_update transitions), and the steps of an
episode that began in an earlier update were sampled by the params of that
update (v-trace's importance weights take the recorded sampling policy, as in
OpenSpiel, where it equals the current policy). Samples are env transitions:
env_steps = learner steps x num_envs x num_steps_per_env_per_update, the
count of OpenSpiel's `actor_steps` (one per action applied).

Not implemented, as they are off in OpenSpiel's defaults or outside the
algorithm: policy fine-tuning (thresholding and discretisation, FineTuning,
off by default during learning; OpenSpiel's action_probabilities applies it
to the output policy, the policy evaluated here is the plain softmax of
params_target) and OpenSpiel's trajectory_max truncation (the envs' hands are
never truncated). Rewards are each step's env reward; OpenSpiel takes
state.returns(), the same for games that pay only at the end, such as these.
"""

import datetime
import time
from typing import Any, Callable, NamedTuple, Sequence

import flax.linen as nn
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import optax
import wandb

from bluffjax import make
from bluffjax.examples.parallel_nfsp_common import print_final_exact
from bluffjax.examples.run_utils import (
    ResultsLog,
    env_steps_after,
    half_update_steps,
    make_run_dir,
    save_seed_params,
)
from bluffjax.utils.jax_utils import pytree_norm
from bluffjax.utils.paths import REPO_ROOT
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

# =============================================================================
# Network and policies
# =============================================================================


def _linear(features: int, x: FloatArray, name: str) -> FloatArray:
    """Haiku's default Linear (OpenSpiel's network): weights from a normal
    truncated at 2 standard deviations with stddev 1 / sqrt(fan_in), zero
    biases."""
    init = nn.initializers.truncated_normal(stddev=1.0 / np.sqrt(x.shape[-1]))
    return nn.Dense(features, kernel_init=init, name=name)(x)


class RNaDNetwork(nn.Module):
    """OpenSpiel's R-NaD network: an MLP torso (ReLU after every layer) and a
    linear policy head and value head on it. Returns (logits, value) with the
    value in the env's reward units."""

    num_actions: int
    hidden_sizes: Sequence[int]

    @nn.compact
    def __call__(self, obs: FloatArray) -> tuple[FloatArray, FloatArray]:
        x = obs
        for i, size in enumerate(self.hidden_sizes):
            x = nn.relu(_linear(size, x, f"torso_{i}"))
        logits = _linear(self.num_actions, x, "policy")
        value = _linear(1, x, "value")[..., 0]
        return logits, value


def legal_policy(logits: FloatArray, legal: FloatArray) -> FloatArray:
    """Softmax over the legal actions (legal: 1 / 0), 0 on the illegal ones;
    OpenSpiel's _legal_policy."""
    l_min = logits.min(axis=-1, keepdims=True)
    logits = jnp.where(legal, logits, l_min)
    logits = (logits - logits.max(axis=-1, keepdims=True)) * legal
    exp_logits = jnp.where(legal, jnp.exp(logits), 0.0)
    return exp_logits / jnp.sum(exp_logits, axis=-1, keepdims=True)


def legal_log_policy(logits: FloatArray, legal: FloatArray) -> FloatArray:
    """Log of legal_policy on the legal actions, 0 on the illegal ones;
    OpenSpiel's legal_log_policy."""
    logits_masked = logits + jnp.log(legal)
    max_legal_logit = logits_masked.max(axis=-1, keepdims=True)
    baseline = jnp.log(
        jnp.sum(jnp.exp(logits_masked - max_legal_logit), axis=-1, keepdims=True)
    )
    return legal * (logits - max_legal_logit - baseline)


# =============================================================================
# Regularisation schedule
# =============================================================================


def regularisation_schedule(sizes: Sequence[int], repeats: Sequence[int]) -> np.ndarray:
    """Learner steps at which the regularisation iterations start: sizes[k]
    repeated repeats[k] times, the last size forever after the last listed
    start (OpenSpiel's EntropySchedule). E.g. sizes (3, 5, 10), repeats
    (2, 4, 1) -> [0, 3, 6, 11, 16, 21, 26, 36]."""
    if len(sizes) != len(repeats) or not sizes:
        raise ValueError(
            f"sizes ({sizes}) and repeats ({repeats}) must be non-empty and "
            "of the same length"
        )
    if any(r <= 0 for r in repeats) or repeats[-1] != 1:
        raise ValueError(
            f"repeats ({repeats}) must be positive, the last one 1 (the last "
            "size is repeated forever)"
        )
    if any(s <= 0 for s in sizes):
        raise ValueError(f"sizes ({sizes}) must be positive")
    starts = [0]
    for size, repeat in zip(sizes, repeats):
        last = starts[-1]
        starts.extend(last + (i + 1) * size for i in range(repeat))
    return np.asarray(starts, dtype=np.int32)


def schedule_step(
    learner_step: IntArray, starts: np.ndarray
) -> tuple[FloatArray, BoolArray]:
    """(alpha, update_reg) at learner_step for the iteration starts of
    regularisation_schedule. alpha = min(2 (step - start) / size, 1) weighs
    the newer regularisation policy; update_reg is set at the last step of an
    iteration (never at step 0), where the regularisation networks roll
    forward."""
    starts_j = jnp.asarray(starts)
    last = starts[-1]
    last_size = starts[-1] - starts[-2]
    beyond = learner_step >= last
    within_start = jnp.max(jnp.where(starts_j <= learner_step, starts_j, 0))
    within_end = jnp.min(jnp.where(starts_j > learner_step, starts_j, last))
    start = jnp.where(
        beyond,
        last + (learner_step - last) // last_size * last_size,
        within_start,
    )
    size = jnp.where(beyond, last_size, within_end - within_start)
    alpha = jnp.minimum(2.0 * (learner_step - start) / size, 1.0)
    update_reg = (learner_step > 0) & (learner_step == start + size - 1)
    return alpha, update_reg


# =============================================================================
# Targets and losses
# =============================================================================


def _policy_ratio(
    pi: FloatArray, mu: FloatArray, actions_oh: FloatArray, valid: BoolArray
) -> FloatArray:
    """pi(a) / mu(a) of the taken action a on valid steps, 1 elsewhere."""

    def taken(p: FloatArray) -> FloatArray:
        return jnp.where(valid, jnp.sum(actions_oh * p, axis=-1), 1.0)

    return taken(pi) / taken(mu)


def v_trace(
    v: FloatArray,
    valid: BoolArray,
    done: BoolArray,
    player_id: IntArray,
    acting_policy: FloatArray,
    merged_policy: FloatArray,
    merged_log_policy: FloatArray,
    actions_oh: FloatArray,
    reward: FloatArray,
    player: IntArray,
    eta: float,
    lambda_: float,
    c: float,
    rho: float,
) -> tuple[FloatArray, FloatArray]:
    """OpenSpiel's per-player v-trace (gamma = 1) for trajectories in which
    the players' steps mix, e.g. 0 1 0 0 1.

    Shapes: T steps, then any batch shape B, A actions.
        v: (T, *B) baseline value of the acting player.
        valid: (T, *B) the step is trained on.
        done: (T, *B) the episode ends at this step; the next step (if any)
            starts another one. v-trace restarts there, as it does at
            OpenSpiel's invalid padding steps (where done may stay False).
        player_id: (T, *B) acting player.
        acting_policy: (T, *B, A) policy that sampled the action (mu).
        merged_policy: (T, *B, A) current policy (pi).
        merged_log_policy: (T, *B, A) log(pi / pi_reg), the regularisation.
        actions_oh: (T, *B, A) the taken action, one-hot.
        reward: (T, *B) `player`'s reward from this step.
        player: the player whose targets are computed.

    Returns (v_target (T, *B), q (T, *B, A)): the value target and the
    estimate of the regularised q-value of every action at `player`'s valid
    steps, 0 at all other steps.
    """
    own_player = player_id == player
    # +1 for the player's steps, -1 for the other players', 0 if invalid.
    player_others = jnp.where(valid, jnp.where(own_player, 1.0, -1.0), 0.0)
    policy_ratio = _policy_ratio(merged_policy, acting_policy, actions_oh, valid)
    inv_mu = _policy_ratio(
        jnp.ones_like(merged_policy), acting_policy, actions_oh, valid
    )
    eta_reg_entropy = (
        -eta * jnp.sum(merged_policy * merged_log_policy, axis=-1) * player_others
    )
    eta_log_policy = -eta * merged_log_policy * player_others[..., None]

    zeros = jnp.zeros_like(v[0])
    # (reward to the player's next step, the same uncorrected, next value,
    # next v-target, importance weight), about the player's next step.
    init = (zeros, zeros, zeros, zeros, jnp.ones_like(v[0]))

    def body(carry, x):
        (cs, pid_is_player, v_t, r, entropy, valid_t, d, imu, a_oh, log_reg) = x
        carry = jax.tree_util.tree_map(lambda i, cr: jnp.where(d, i, cr), init, carry)
        reward_acc, reward_unc, next_value, next_v_target, is_ = carry
        reward_uncorrected = r + reward_unc + entropy
        discounted_reward = r + reward_acc

        v_target = (
            v_t
            + jnp.minimum(rho, cs * is_) * (reward_uncorrected + next_value - v_t)
            + lambda_ * jnp.minimum(c, cs * is_) * (next_v_target - next_value)
        )
        q = (
            v_t[..., None]
            + log_reg
            + a_oh * (imu * (discounted_reward + is_ * next_v_target - v_t))[..., None]
        )

        own = valid_t & pid_is_player
        opp = valid_t & ~pid_is_player
        own_carry = (zeros, zeros, v_t, v_target, jnp.ones_like(is_))
        opp_carry = (
            entropy + cs * discounted_reward,
            reward_uncorrected,
            next_value,
            next_v_target,
            cs * is_,
        )
        new_carry = jax.tree_util.tree_map(
            lambda o, p, i: jnp.where(own, o, jnp.where(opp, p, i)),
            own_carry,
            opp_carry,
            init,
        )
        return new_carry, (
            jnp.where(own, v_target, 0.0),
            jnp.where(own[..., None], q, 0.0),
        )

    _, (v_target, q) = lax.scan(
        body,
        init,
        (
            policy_ratio,
            own_player,
            v,
            reward,
            eta_reg_entropy,
            valid,
            done,
            inv_mu,
            actions_oh,
            eta_log_policy,
        ),
        reverse=True,
    )
    return v_target, q


def renormalize(loss: FloatArray, mask: FloatArray) -> FloatArray:
    """Mean of loss over the steps where mask is set (0 if there are none)."""
    normalization = jnp.sum(mask)
    return jnp.sum(loss * mask) / (normalization + (normalization == 0.0))


def neurd_loss(
    logits: FloatArray,
    pi: FloatArray,
    q: FloatArray,
    legal: FloatArray,
    mask: FloatArray,
    beta: float,
    clip: float,
) -> FloatArray:
    """NeuRD loss of one player (OpenSpiel's get_loss_nerd for one k).

    The advantage q - <pi, q> (clipped to [-clip, clip], no gradient) pushes
    the logits centred over the legal actions, except an increase above beta
    or a decrease below -beta. Averaged over the steps in mask."""
    adv = q - jnp.sum(pi * q, axis=-1, keepdims=True)
    adv = lax.stop_gradient(jnp.clip(adv, -clip, clip))
    num_legal = jnp.sum(legal, axis=-1, keepdims=True)
    centred = logits - jnp.sum(logits * legal, axis=-1, keepdims=True) / num_legal
    force = (centred > -beta) * jnp.minimum(adv, 0.0) + (centred < beta) * jnp.maximum(
        adv, 0.0
    )
    per_step = jnp.sum(legal * centred * lax.stop_gradient(force), axis=-1)
    return -renormalize(per_step, mask)


class Batch(NamedTuple):
    """A window of steps, (T, *B, ...); see v_trace for done and valid."""

    obs: FloatArray
    legal: BoolArray  # (T, *B, A) legal actions of the acting player
    player_id: IntArray  # acting player
    action: IntArray
    policy: FloatArray  # (T, *B, A) the policy that sampled the action
    reward: FloatArray  # (T, *B, num_players) reward of every player
    done: BoolArray
    valid: BoolArray


def rnad_loss(
    params: Any,
    params_target: Any,
    params_prev: Any,
    params_prev_: Any,
    batch: Batch,
    alpha: FloatArray,
    apply_fn: Callable,
    config: dict,
) -> tuple[FloatArray, dict[str, FloatArray]]:
    """Value loss plus NeuRD loss over every player (OpenSpiel's
    RNaDSolver.loss with fine-tuning off). Returns (loss, statistics)."""
    legal = batch.legal.astype(jnp.float32)
    logits, v = apply_fn(params, batch.obs)
    pi = legal_policy(logits, legal)
    log_pi = legal_log_policy(logits, legal)
    _, v_baseline = apply_fn(params_target, batch.obs)
    log_pi_prev = legal_log_policy(apply_fn(params_prev, batch.obs)[0], legal)
    log_pi_prev_ = legal_log_policy(apply_fn(params_prev_, batch.obs)[0], legal)
    log_policy_reg = log_pi - (alpha * log_pi_prev + (1 - alpha) * log_pi_prev_)
    actions_oh = jax.nn.one_hot(batch.action, logits.shape[-1])

    num_players = batch.reward.shape[-1]
    players = jnp.arange(num_players)
    v_targets, q = jax.vmap(
        lambda reward, player: v_trace(
            v_baseline,
            batch.valid,
            batch.done,
            batch.player_id,
            batch.policy,
            pi,
            log_policy_reg,
            actions_oh,
            reward,
            player,
            eta=config["eta_reward_transform"],
            lambda_=1.0,
            c=config["c_vtrace"],
            rho=np.inf,
        ),
        in_axes=(-1, 0),
    )(batch.reward, players)
    # masks[p]: the valid steps at which player p acts
    masks = [
        (batch.valid & (batch.player_id == p)).astype(jnp.float32)
        for p in range(num_players)
    ]
    loss_v = sum(
        renormalize((v - lax.stop_gradient(v_targets[p])) ** 2, masks[p])
        for p in range(num_players)
    )
    loss_nerd = sum(
        neurd_loss(
            logits,
            pi,
            q[p],
            legal,
            masks[p],
            beta=config["nerd_beta"],
            clip=config["nerd_clip"],
        )
        for p in range(num_players)
    )
    return loss_v + loss_nerd, {"loss_v": loss_v, "loss_nerd": loss_nerd}


# =============================================================================
# Learner
# =============================================================================


class LearnerState(NamedTuple):
    params: Any
    params_target: Any
    params_prev: Any
    params_prev_: Any
    opt_state: Any
    learner_step: IntArray


def make_optimizer(config: dict) -> optax.GradientTransformation:
    """OpenSpiel's: Adam (eps_root 0) scaled by -learning_rate, then the
    update clipped elementwise to [-clip_gradient, clip_gradient]."""
    return optax.chain(
        optax.scale_by_adam(
            b1=config["adam_b1"],
            b2=config["adam_b2"],
            eps=config["adam_eps"],
            eps_root=0.0,
        ),
        optax.scale(-config["learning_rate"]),
        optax.clip(config["clip_gradient"]),
    )


def init_learner(params: Any, optimizer: optax.GradientTransformation) -> LearnerState:
    """All four networks start from the same parameters, as in OpenSpiel."""
    return LearnerState(
        params=params,
        params_target=params,
        params_prev=params,
        params_prev_=params,
        opt_state=optimizer.init(params),
        learner_step=jnp.int32(0),
    )


def learner_update(
    learner: LearnerState,
    batch: Batch,
    starts: np.ndarray,
    apply_fn: Callable,
    optimizer: optax.GradientTransformation,
    config: dict,
) -> tuple[LearnerState, dict[str, FloatArray]]:
    """One learner step (OpenSpiel's RNaDSolver.update_parameters): a
    gradient step on params, the Polyak step of params_target towards the new
    params and, at the end of a regularisation iteration, the roll of the
    regularisation networks."""
    alpha, update_reg = schedule_step(learner.learner_step, starts)
    (loss, stats), grads = jax.value_and_grad(rnad_loss, has_aux=True)(
        learner.params,
        learner.params_target,
        learner.params_prev,
        learner.params_prev_,
        batch,
        alpha,
        apply_fn,
        config,
    )
    updates, opt_state = optimizer.update(grads, learner.opt_state)
    params = optax.apply_updates(learner.params, updates)
    tau = config["target_network_avg"]
    params_target = jax.tree_util.tree_map(
        lambda t, p: t - tau * (t - p), learner.params_target, params
    )
    params_prev, params_prev_ = jax.tree_util.tree_map(
        lambda new, old: jnp.where(update_reg, new, old),
        (params_target, learner.params_prev),
        (learner.params_prev, learner.params_prev_),
    )
    learner = LearnerState(
        params=params,
        params_target=params_target,
        params_prev=params_prev,
        params_prev_=params_prev_,
        opt_state=opt_state,
        learner_step=learner.learner_step + 1,
    )
    stats = {
        "loss": loss,
        **stats,
        "alpha": alpha,
        "reg_update": update_reg.astype(jnp.float32),
        "grad_norm": pytree_norm(grads),
    }
    return learner, stats


# =============================================================================
# Rollouts
# =============================================================================


def complete_episode_mask(done: BoolArray, context: int) -> BoolArray:
    """(T, *B) mask of the steps whose episode ends at a step >= context (an
    index in the window's new steps). Steps of an episode that ended in the
    first `context` steps were trained on before; those of an episode still
    running at the end of the window will be trained on later."""
    is_new = jnp.arange(done.shape[0]) >= context

    def body(ends_in_new, x):
        d, new = x
        ends_in_new = jnp.where(d, new, ends_in_new)
        return ends_in_new, ends_in_new

    _, mask = lax.scan(
        body, jnp.zeros(done.shape[1:], dtype=jnp.bool_), (done, is_new), reverse=True
    )
    return mask


def empty_context(
    context: int, num_envs: int, obs_dim: int, num_actions: int, num_players: int
) -> Batch:
    """Context of the first update: steps that each end an episode of their
    own (done), so none of them is trained on; their legal actions and
    policy are well defined so that no NaN appears in the losses."""
    shape = (context, num_envs)
    return Batch(
        obs=jnp.zeros(shape + (obs_dim,), dtype=jnp.float32),
        legal=jnp.ones(shape + (num_actions,), dtype=jnp.bool_),
        player_id=jnp.zeros(shape, dtype=jnp.int32),
        action=jnp.zeros(shape, dtype=jnp.int32),
        policy=jnp.full(shape + (num_actions,), 1.0 / num_actions, dtype=jnp.float32),
        reward=jnp.zeros(shape + (num_players,), dtype=jnp.float32),
        done=jnp.ones(shape, dtype=jnp.bool_),
        valid=jnp.zeros(shape, dtype=jnp.bool_),
    )


# =============================================================================
# Training run
# =============================================================================


class GameSpec(NamedTuple):
    """What a per-game script supplies."""

    env_id: str  # bluffjax.make id
    max_episode_length: int  # most env steps in one episode
    # (apply_fn, params) -> (num_infosets, num_actions) policy table, in jit
    policy_table: Callable[[Callable, Any], FloatArray]
    # policy table (NumPy) -> exploitability, in the env's reward units
    exploitability: Callable[[np.ndarray], float]
    # policy table (NumPy) -> other exact metrics (value_vs_random, game/...)
    exact_metrics: Callable[[np.ndarray], dict[str, float]]


class RunnerState(NamedTuple):
    learner: LearnerState
    env_state: Any
    obs: FloatArray
    context: Batch  # the last `context` steps of the previous window
    half_params: Any  # params_target after half_update_steps updates
    rng: PRNGKeyArray


def make_train(
    config: dict, game: GameSpec, log_fn: Callable[..., None]
) -> Callable[[PRNGKeyArray, IntArray], RunnerState]:
    """train(rng, seed) runs config["num_update_steps"] learner steps. After
    every eval_interval of them it calls log_fn(seed, learner_steps, stats,
    target_table, online_table) on the host (jax io_callback), with the
    training statistics averaged over the interval and the policy tables of
    params_target and params."""
    env = make(game.env_id, **config["env_kwargs"])
    if env.horizon < game.max_episode_length:
        # A truncated hand pays 0, but exploitability is for the full game.
        raise ValueError(
            f"horizon={env.horizon} truncates {game.env_id} episodes (up to "
            f"{game.max_episode_length} steps)"
        )
    num_updates = config["num_update_steps"]
    eval_interval = config["eval_interval"]
    if num_updates % eval_interval:
        raise ValueError(
            f"num_update_steps ({num_updates}) must be a multiple of "
            f"eval_interval ({eval_interval})"
        )
    num_envs = config["num_envs"]
    num_steps = config["num_steps_per_env_per_update"]
    context = game.max_episode_length - 1
    num_players = env.num_agents
    network = RNaDNetwork(
        num_actions=env.num_actions,
        hidden_sizes=tuple(config["policy_network_layers"]),
    )
    optimizer = make_optimizer(config)
    starts = regularisation_schedule(
        config["entropy_schedule_size"], config["entropy_schedule_repeats"]
    )
    num_half = half_update_steps(num_updates)

    def env_step(carry, rng):
        params, env_state, obs = carry
        rng_action, rng_step = jax.random.split(rng)
        logits, _ = network.apply(params, obs)
        legal = jax.vmap(env.get_avail_actions)(env_state)
        policy = legal_policy(logits, legal.astype(jnp.float32))
        action = jax.random.categorical(rng_action, jnp.where(legal, logits, -jnp.inf))
        next_state, next_obs, reward, _, done, _ = jax.vmap(env.step)(
            jax.random.split(rng_step, num_envs), env_state, action
        )
        step = Batch(
            obs=obs,
            legal=legal,
            player_id=env_state.current_player_idx,
            action=action,
            policy=policy,
            reward=reward,
            done=done,
            valid=jnp.zeros_like(done),  # set on the whole window
        )
        return (params, next_state, next_obs), step

    def update(runner: RunnerState, unused: None) -> tuple[RunnerState, dict]:
        rng, rng_steps = jax.random.split(runner.rng)
        (_, env_state, obs), new = lax.scan(
            env_step,
            (runner.learner.params, runner.env_state, runner.obs),
            jax.random.split(rng_steps, num_steps),
        )
        window = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([a, b]), runner.context, new
        )
        window = window._replace(valid=complete_episode_mask(window.done, context))
        learner, stats = learner_update(
            runner.learner, window, starts, network.apply, optimizer, config
        )
        stats["episodes_trained"] = jnp.sum(window.done[context:])
        stats["trained_steps"] = jnp.sum(window.valid)
        half_params = jax.tree_util.tree_map(
            lambda new_p, old: jnp.where(learner.learner_step == num_half, new_p, old),
            learner.params_target,
            runner.half_params,
        )
        runner = RunnerState(
            learner=learner,
            env_state=env_state,
            obs=obs,
            context=jax.tree_util.tree_map(lambda x: x[num_steps:], window),
            half_params=half_params,
            rng=rng,
        )
        return runner, stats

    def block(runner: RunnerState, seed: IntArray) -> RunnerState:
        runner, stats = lax.scan(update, runner, None, eval_interval)
        trained_steps = stats["trained_steps"].sum()
        episodes = stats["episodes_trained"].sum()
        stats = {k: v.mean() for k, v in stats.items()}
        stats["ep_length_avg"] = trained_steps / jnp.maximum(episodes, 1)
        stats["reg_update"] = stats["reg_update"] * eval_interval  # count
        learner = runner.learner
        jax.experimental.io_callback(
            log_fn,
            None,
            seed,
            learner.learner_step,
            stats,
            game.policy_table(network.apply, learner.params_target),
            game.policy_table(network.apply, learner.params),
        )
        return runner

    def train(rng: PRNGKeyArray, seed: IntArray) -> RunnerState:
        rng, rng_reset, rng_init = jax.random.split(rng, 3)
        env_state, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, num_envs))
        params = network.init(rng_init, obs[0])
        runner = RunnerState(
            learner=init_learner(params, optimizer),
            env_state=env_state,
            obs=obs,
            context=empty_context(
                context, num_envs, obs.shape[-1], env.num_actions, num_players
            ),
            half_params=params,  # replaced after num_half updates
            rng=rng,
        )
        runner, _ = lax.scan(
            lambda r, _: (block(r, seed), None),
            runner,
            None,
            num_updates // eval_interval,
        )
        return runner

    return train


def run(config: Any, game: GameSpec) -> None:
    """The per-game scripts' main(): run directory, wandb, training of
    num_seeds vmapped seeds with logging, final summary and checkpoints.

    Run directory ({save_dir}/{job_type}_{timestamp}/; run_utils):
        config.yaml              resolved config, with half_update_steps
        results.jsonl            one record per seed every eval_interval
                                 learner steps: update_step (learner steps
                                 done), env_steps, the training statistics
                                 averaged over the interval (loss, loss_v,
                                 loss_nerd, alpha, grad_norm, episodes_trained
                                 and trained_steps per update, ep_length_avg;
                                 reg_update counts the regularisation updates
                                 in the interval), exploitability (of the
                                 softmax policy of params_target, the R-NaD
                                 output policy), exploitability_online (of
                                 params) and the game's exact metrics of the
                                 output policy
        half/policy_{i}.msgpack  params_target after half_update_steps(
                                 num_update_steps) learner steps
        full/policy_{i}.msgpack  params_target after all of them
    (checkpoints when save_checkpoints; i = 0..num_seeds-1, the wandb run
    "{seed}_{i}"). A checkpoint holds the flax params of RNaDNetwork(
    num_actions, policy_network_layers), mapping the acting player's
    observation to (logits, value); the policy is the softmax over the legal
    actions. Load with run_utils.load_params(path, network.init(rng, obs)).
    """
    wandb_runs: list = []
    try:
        config = OmegaConf.to_container(config, resolve=True)
        config["half_update_steps"] = half_update_steps(config["num_update_steps"])
        run_dir = make_run_dir(config)
        group = config["env_name"] + datetime.datetime.now().strftime(
            "_%Y-%m-%d_%H-%M-%S"
        )
        wandb_runs = [
            wandb.init(
                project=config["project"],
                group=group,
                job_type=f"{config['job_type']}_{config['env_name']}",
                name=f"{config['seed']}_{i}",
                config=config,
                mode=None if config["wandb"] else "disabled",
                dir=str(REPO_ROOT),
                reinit="create_new",
            )
            for i in range(config["num_seeds"])
        ]
        results_log = ResultsLog(run_dir, wandb_runs)
        exact: dict[int, list[tuple[int, dict[str, float]]]] = {}
        print(f"Run directory: {run_dir}")

        def log_fn(seed, learner_steps, stats, target_table, online_table) -> None:
            seed_i, update = int(seed), int(learner_steps)
            env_steps = env_steps_after(update - 1, config)
            target_table = np.asarray(target_table, dtype=np.float64)
            evals = {
                "exploitability": game.exploitability(target_table),
                "exploitability_online": game.exploitability(
                    np.asarray(online_table, dtype=np.float64)
                ),
                **game.exact_metrics(target_table),
            }
            exact.setdefault(seed_i, []).append((env_steps, evals))
            metrics = {
                "update_step": update,
                "env_steps": env_steps,
                **{k: np.asarray(v) for k, v in stats.items()},
                **evals,
            }
            results_log.log(metrics, seed_i)
            print(
                f"seed {seed_i} learner step {update}/{config['num_update_steps']} "
                f"({env_steps} env steps): exploitability "
                f"{evals['exploitability']:.4f} (online "
                f"{evals['exploitability_online']:.4f}), loss "
                f"{float(stats['loss']):.4f}",
                flush=True,
            )

        rng_seeds = jax.random.split(
            jax.random.PRNGKey(config["seed"]), config["num_seeds"]
        )
        seeds = jnp.arange(config["num_seeds"])
        print("Starting compile...")
        start = time.time()
        train = (
            jax.jit(jax.vmap(make_train(config, game, log_fn)))
            .lower(rng_seeds, seeds)
            .compile()
        )
        print(f"Compile finished in {time.time() - start:.1f} s")
        start = time.time()
        final = jax.block_until_ready(train(rng_seeds, seeds))
        jax.effects_barrier()  # every logging callback has run
        print(
            f"Trained {config['num_seeds']} seed(s) x {config['num_update_steps']} "
            f"learner steps in {time.time() - start:.1f} s (all seeds in "
            "parallel, evaluations included)"
        )
        print_final_exact(exact)
        if config["save_checkpoints"]:
            for stage, params in (
                ("half", final.half_params),
                ("full", final.learner.params_target),
            ):
                save_seed_params(
                    run_dir, stage, "policy", params, range(config["num_seeds"])
                )
            print(f"Saved checkpoints to {run_dir}")
    finally:
        for wandb_run in wandb_runs:
            wandb_run.finish()
        print("Finished.")
