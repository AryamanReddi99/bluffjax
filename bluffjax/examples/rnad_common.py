"""
R-NaD (Regularised Nash Dynamics; Perolat et al. 2022, "Mastering the game of
Stratego with model-free multiagent reinforcement learning", the DeepNash
algorithm) in self-play, for every game of bluffjax/examples
(<game>/<game>_rnad.py). The games, their evaluation and their metrics are
those of the shared self-play driver (selfplay_common.Game: kuhn_game to
werewolf_game), so R-NaD is evaluated as PPO, PQN, MMD and NFSP are; the
training loop is this module's own.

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
  each regularisation iteration). The term of the acting player's step is a
  penalty in its own reward and a bonus in the others' (`v_trace`'s
  player_others; for more players and teams see below).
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

Beyond OpenSpiel's two-player turn-based games:

- More players and teams. Every player is credited with its own env rewards
  (the env pays partners their team's reward) and has its own v-trace over
  its own decisions, as in OpenSpiel's loop over players. In a two-player
  zero-sum game OpenSpiel's transformed reward of player i is r_i - eta
  log(pi_i / pi_reg_i) + eta log(pi_j / pi_reg_j): the regulariser of the
  opponent's step enters with weight -1 (_player_others), which keeps the
  transformed game zero-sum. Generalised, with the players in num_teams
  teams that each are paid alike and whose payoffs sum to zero (two-player
  and n-player poker and Bluff: every player a team of its own; Kemps: pairs
  of partners; Werewolf: the werewolves and the village), the term of a
  step enters with weight +1 in the reward of the acting player and of its
  partners (a team's joint policy is the product of its members', so its log
  ratio is the sum of theirs) and with weight -1 / (num_teams - 1) in the
  reward of every other player (`regularisation_weights`). The transformed
  rewards of the teams still sum to zero, and with two teams (or players)
  this is OpenSpiel's +1 / -1. (Taken literally, OpenSpiel's -1 for every
  other player would not keep a game of three or more teams zero-sum, and
  would penalise a player for its own partner's regulariser.)
- Simultaneous moves (ParallelEnv: Goofspiel, Kemps). Every player decides
  at every step. The learner sees the game turn-based, as OpenSpiel's
  pyspiel.convert_to_turn_based does for sequential algorithms (`interleave`):
  each env step becomes num_agents turns, player 0's decision first, each
  turn on that player's own observation (which does not show the others'
  decisions of the same step), and the step's rewards and end of episode come
  with the last turn. Each player's decisions at every step thus make its
  own trajectory, with the other players' decisions of the steps in between
  as the opponent turns of v-trace (their regularisation terms and
  importance weights included, as for any turn-based game).
- Truncation. An episode that the env cuts off at its horizon (done without
  absorbing, e.g. Bluff at `horizon`) has no known
  outcome, as in selfplay_common: the last decision of every player it was
  cut off for is left out of both losses (`known_outcome`), and v-trace
  gives that decision its own value as the target (no importance weight past
  it), so the player's earlier decisions bootstrap from its value with the
  trace cut there, as selfplay_common's GAE does.

Rollouts (the one deviation from OpenSpiel's data collection). OpenSpiel
plays batch_size fresh episodes from the start at every learner step and pads
each with invalid steps up to trajectory_max. Here num_envs vmapped envs play
on with auto-reset, num_steps_per_env_per_update new steps each per learner
step, so episodes run across updates. The learner trains on a window made of
the last `context` = max_episode_length - 1 steps of the previous window
followed by the new steps, and on exactly the steps of the episodes that end
in the new steps (`complete_episode_mask`); these episodes lie entirely in the
window, because an episode is at most max_episode_length steps long
(RNaDGame.max_episode_length, a bound on the game's episodes, at most the env
horizon). Every episode is thus trained on once, whole, in the update in which
it ends, like OpenSpiel's complete episodes; consecutive episodes of an env in
the window are separated by `done` (the step that ends an episode), where
v-trace starts afresh, as it does at OpenSpiel's padding. Differences that
remain: the number of episodes per update varies (OpenSpiel: exactly
batch_size; here num_envs * num_steps_per_env_per_update transitions), and
the steps of an episode that began in an earlier update were sampled by the
params of that update (v-trace's importance weights take the recorded sampling
policy, as in OpenSpiel, where it equals the current policy). Samples are env
transitions: env_steps = learner steps x num_envs x
num_steps_per_env_per_update, the count of OpenSpiel's `actor_steps` (one per
action applied; in a simultaneous-move game one env step applies every
player's action).

Not implemented, as they are off in OpenSpiel's defaults or outside the
algorithm: policy fine-tuning (thresholding and discretisation, FineTuning,
off by default during learning; OpenSpiel's action_probabilities applies it
to the output policy, the policy evaluated here is the plain softmax of
params_target) and OpenSpiel's trajectory_max truncation (an episode is
trained on whole). Rewards are each step's env reward; OpenSpiel takes
state.returns(), the same for games that pay only at the end, such as these.

Evaluation, every eval_interval learner steps, of the output policy (softmax
of params_target over the legal actions), with the game's selfplay_common.Game
and from a random stream of its own (kuhn_leduc_eval.eval_key: training does
not depend on it): compare_episodes complete games against uniformly random
legal play (Game.vs_random, *_vs_random); where the game has one (Kuhn Poker,
Leduc Hold'em, two-player Goofspiel with at most 6 cards), its exact
evaluation every exact_eval_interval learner steps and after the last
(exploitability, value_vs_random, the game/ metrics of the Kuhn and Leduc
policy tables) with exploitability_online, the exploitability of params; the
step-based game metrics (game/, Game.step_metrics) of the self-play rollouts
of the interval.
"""

import datetime
import time
from typing import Any, Callable, NamedTuple, Sequence

import flax.linen as nn
import jax
from jax import lax
from jax.experimental import io_callback
import jax.numpy as jnp
import numpy as np
import optax
import wandb

from bluffjax.examples.eval_common import (
    print_final_evals,
    print_final_exact,
    sample_logits,
)
from bluffjax.examples.kuhn_leduc_eval import eval_key
from bluffjax.examples.run_utils import (
    ResultsLog,
    env_steps_after,
    half_update_steps,
    make_run_dir,
    save_seed_params,
)
from bluffjax.examples.selfplay_common import (
    Game,
    is_eval_metric,
    is_parallel,
    probs_in_chunks,
)
from bluffjax.metrics import masked_totals, prefixed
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
    truncated: BoolArray,
    player_id: IntArray,
    acting_policy: FloatArray,
    merged_policy: FloatArray,
    merged_log_policy: FloatArray,
    player_others: FloatArray,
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
        truncated: (T, *B) the episode was cut off at this step (where done
            is set) without an outcome for `player`: no importance weight
            reaches past it, so player's last decision in it gets its own
            value as the target and the decisions before bootstrap from that
            value (see known_outcome for the loss mask).
        player_id: (T, *B) acting player.
        acting_policy: (T, *B, A) policy that sampled the action (mu).
        merged_policy: (T, *B, A) current policy (pi).
        merged_log_policy: (T, *B, A) log(pi / pi_reg), the regularisation.
        player_others: (T, *B) weight of the step's regularisation term in
            `player`'s reward: OpenSpiel's _player_others, +1 at player's
            steps and -1 at the opponent's in a two-player game
            (regularisation_weights in general), 0 at invalid steps.
        actions_oh: (T, *B, A) the taken action, one-hot.
        reward: (T, *B) `player`'s reward from this step.
        player: the player whose targets are computed.

    Returns (v_target (T, *B), q (T, *B, A)): the value target and the
    estimate of the regularised q-value of every action at `player`'s valid
    steps, 0 at all other steps.
    """
    own_player = player_id == player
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
        (cs, pid_is_player, v_t, r, entropy, valid_t, d, trunc, imu, a_oh, log_reg) = x
        # The episode ends here: what follows is the next episode's.
        reset = init[:4] + (jnp.where(trunc, 0.0, 1.0),)
        carry = jax.tree_util.tree_map(lambda i, cr: jnp.where(d, i, cr), reset, carry)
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
            truncated,
            inv_mu,
            actions_oh,
            eta_log_policy,
        ),
        reverse=True,
    )
    return v_target, q


def known_outcome(
    done: BoolArray, truncated: BoolArray, player_id: IntArray, player: IntArray
) -> BoolArray:
    """(T, *B), shapes as in v_trace: whether a decision of `player` at this
    step has a known outcome, i.e. player decides again later in the episode
    or the episode ends without being truncated for it. False only at
    player's last decision in an episode truncated for it."""

    def body(known, x):
        d, trunc, pid = x
        known = jnp.where(d, ~trunc, known)
        return known | (pid == player), known

    _, known = lax.scan(
        body,
        jnp.ones(done.shape[1:], dtype=jnp.bool_),
        (done, truncated, player_id),
        reverse=True,
    )
    return known


def regularisation_weights(
    team: IntArray, acting: IntArray, num_teams: int
) -> FloatArray:
    """(*acting.shape, num_players): the weight of the acting player's
    regularisation term in the reward of every player of one env, +1 for
    the acting player and its partners and -1 / (num_teams - 1) for the
    others (OpenSpiel's +1 / -1 with two teams; with one team there are no
    others). team: (num_players,) team of every player; acting: the acting
    player(s), any shape."""
    same = team == team[acting][..., None]
    return jnp.where(same, 1.0, -1.0 / max(num_teams - 1, 1))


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
    """A window of steps, (T, *B, ...); see v_trace for done, truncated and
    valid. The learner's layout is turn-based (one acting player per step);
    a simultaneous-move game's window has a player axis after the env axis
    in its decision fields until `interleave` makes it turn-based."""

    obs: FloatArray
    legal: BoolArray  # (T, *B, A) legal actions of the acting player
    player_id: IntArray  # acting player
    action: IntArray
    policy: FloatArray  # (T, *B, A) the policy that sampled the action
    reward: FloatArray  # (T, *B, num_players) reward of every player
    done: BoolArray
    truncated: BoolArray  # (T, *B, num_players) cut off without an outcome
    # (T, *B, num_players) the weight of the step's regularisation term in
    # every player's reward (regularisation_weights)
    reg_weight: FloatArray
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
    RNaDSolver.loss with fine-tuning off) on a turn-based batch; decisions
    without a known outcome (known_outcome) are left out. Returns (loss,
    statistics)."""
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
        lambda reward, truncated, reg_weight, player: v_trace(
            v_baseline,
            batch.valid,
            batch.done,
            truncated,
            batch.player_id,
            batch.policy,
            pi,
            log_policy_reg,
            jnp.where(batch.valid, reg_weight, 0.0),
            actions_oh,
            reward,
            player,
            eta=config["eta_reward_transform"],
            lambda_=1.0,
            c=config["c_vtrace"],
            rho=np.inf,
        ),
        in_axes=(-1, -1, -1, 0),
    )(batch.reward, batch.truncated, batch.reg_weight, players)
    known = jax.vmap(known_outcome, in_axes=(None, -1, None, 0))(
        batch.done, batch.truncated, batch.player_id, players
    )
    # masks[p]: the valid steps at which player p acts, with a known outcome
    masks = [
        (batch.valid & (batch.player_id == p) & known[p]).astype(jnp.float32)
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
    context: int,
    decisions: tuple[int, ...],
    obs_dim: int,
    num_actions: int,
    num_players: int,
) -> Batch:
    """Context of the first update: steps that each end an episode of their
    own (done), so none of them is trained on; their legal actions and
    policy are well defined so that no NaN appears in the losses.
    decisions: (num_envs,) in a turn-based game, (num_envs, num_agents) in a
    simultaneous-move one."""
    shape = (context,) + decisions
    steps = (context, decisions[0])
    return Batch(
        obs=jnp.zeros(shape + (obs_dim,), dtype=jnp.float32),
        legal=jnp.ones(shape + (num_actions,), dtype=jnp.bool_),
        player_id=jnp.zeros(shape, dtype=jnp.int32),
        action=jnp.zeros(shape, dtype=jnp.int32),
        policy=jnp.full(shape + (num_actions,), 1.0 / num_actions, dtype=jnp.float32),
        reward=jnp.zeros(steps + (num_players,), dtype=jnp.float32),
        done=jnp.ones(steps, dtype=jnp.bool_),
        truncated=jnp.zeros(steps + (num_players,), dtype=jnp.bool_),
        reg_weight=jnp.zeros(shape + (num_players,), dtype=jnp.float32),
        valid=jnp.zeros(steps, dtype=jnp.bool_),
    )


def interleave(window: Batch) -> Batch:
    """A simultaneous-move window (decision fields (T, num_envs, N, ...),
    the others (T, num_envs, ...)) as the turn-based one the learner takes,
    (T * N, num_envs, ...): env step t becomes the turns of players 0 .. N-1
    in that order, each with its own decision; the step's rewards, done and
    truncation come with its last turn (0 / False at the others) and every
    turn is valid where the step is."""
    T, B, N = window.player_id.shape
    last = jnp.arange(N) == N - 1

    def turns(x):  # (T, B, N, ...) -> (T * N, B, ...)
        return jnp.swapaxes(x, 1, 2).reshape((T * N, B) + x.shape[3:])

    def at_last_turn(x):  # (T, B, ...) -> (T * N, B, ...)
        mask = last.reshape((1, N) + (1,) * (x.ndim - 1))
        return jnp.where(mask, x[:, None], jnp.zeros_like(x[:, None])).reshape(
            (T * N,) + x.shape[1:]
        )

    def every_turn(x):  # (T, B) -> (T * N, B)
        return jnp.broadcast_to(x[:, None], (T, N, B)).reshape(T * N, B)

    return Batch(
        obs=turns(window.obs),
        legal=turns(window.legal),
        player_id=turns(window.player_id),
        action=turns(window.action),
        policy=turns(window.policy),
        reward=at_last_turn(window.reward),
        done=at_last_turn(window.done),
        truncated=at_last_turn(window.truncated),
        reg_weight=turns(window.reg_weight),
        valid=every_turn(window.valid),
    )


# =============================================================================
# Games
# =============================================================================


class Teams(NamedTuple):
    """The teams of a game whose players are paid by team."""

    num_teams: int
    # one env's state -> (num_agents,) team of every player (0..num_teams-1)
    of_state: Callable[[Any], IntArray]


class RNaDGame(NamedTuple):
    """What a per-game script supplies.

    make_game(config) -> selfplay_common.Game: the env, the evaluation
        against random, the exact evaluation and the game metrics
        (selfplay_common.kuhn_game, ..., werewolf_game).
    max_episode_length(env) -> int: a bound on the env steps of one episode
        (the window's context is one less; the env horizon bounds it too).
    teams(env) -> Teams, or None: every player is a team of its own.
    """

    make_game: Callable[[dict], Game]
    max_episode_length: Callable[[Any], int]
    teams: Callable[[Any], Teams] | None = None


def betting_steps_bound(num_agents: int, num_rounds: int, raises: int) -> int:
    """Most decisions in num_rounds betting rounds of num_agents players
    with at most `raises` bets and raises in all. A round ends when every
    player still in has acted since the last raise, so it has at most
    num_agents - 1 other decisions before its first raise, num_agents - 2
    between two raises and num_agents - 1 after the last: num_agents +
    raises_in_round * (num_agents - 1) decisions (num_agents without a raise;
    a posted blind or bring-in counts as no decision)."""
    return num_rounds * num_agents + raises * (num_agents - 1)


def no_limit_raises_bound(num_agents: int, init_chips: int) -> int:
    """Most bets and raises in a hand of no-limit with blinds 1 and 2, the
    pot raises floor(pot / 2), pot or all-in of the bluffjax Hold'em and
    5-Card Draw envs: every raise but an all-in adds at least floor(pot / 2)
    to a pot that starts at 3 and holds at most num_agents * init_chips, and
    each player goes all-in at most once."""
    pot, raises = 3, 0
    while pot + pot // 2 <= num_agents * init_chips:
        pot, raises = pot + pot // 2, raises + 1
    return raises + num_agents


# =============================================================================
# Training run
# =============================================================================


class RunnerState(NamedTuple):
    learner: LearnerState
    env_state: Any
    obs: FloatArray
    context: Batch  # the last `context` steps of the previous window
    metric_carry: Any  # per-env carry of the game's step metrics (() if none)
    half_params: Any  # params_target after half_update_steps updates
    rng: PRNGKeyArray


def _zeros_like_output(fn: Callable) -> Callable:
    shapes = jax.eval_shape(fn)
    return lambda: jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)


def make_train(
    config: dict, spec: RNaDGame, game: Game, log_fn: Callable[..., None]
) -> Callable[[PRNGKeyArray, IntArray, Any], RunnerState]:
    """train(rng, seed, tables) runs config["num_update_steps"] learner steps
    (tables: game.exact.tables, or None). After every eval_interval of them
    it calls log_fn(seed, learner_steps, metrics, exact_tables) on the host
    (jax io_callback): metrics holds the training statistics averaged over
    the interval, the evaluation against random (*_vs_random), the game
    metrics (game/) and, with an exact evaluation, exact_due and (for a game
    whose exact metrics are computed on device) "exact", the dict of them;
    exact_tables holds the policy tables of params_target and params,
    {"target", "online"}, for a game whose exact metrics are computed on the
    host ({} otherwise)."""
    env = game.env
    parallel = is_parallel(env)
    num_updates = config["num_update_steps"]
    eval_interval = config["eval_interval"]
    if num_updates % eval_interval:
        raise ValueError(
            f"num_update_steps ({num_updates}) must be a multiple of "
            f"eval_interval ({eval_interval})"
        )
    exact = game.exact
    if exact is not None and config["exact_eval_interval"] % eval_interval:
        raise ValueError(
            f"exact_eval_interval ({config['exact_eval_interval']}) must be a "
            f"multiple of eval_interval ({eval_interval})"
        )
    num_envs = config["num_envs"]
    num_steps = config["num_steps_per_env_per_update"]
    context = min(spec.max_episode_length(env), env.horizon) - 1
    num_players = env.num_agents
    if spec.teams is None:
        num_teams = num_players

        def team_of(state):
            return jnp.arange(num_players)

    else:
        num_teams, team_of = spec.teams(env)
    gm = game.step_metrics
    network = RNaDNetwork(
        num_actions=env.num_actions,
        hidden_sizes=tuple(config["policy_network_layers"]),
    )
    optimizer = make_optimizer(config)
    starts = regularisation_schedule(
        config["entropy_schedule_size"], config["entropy_schedule_repeats"]
    )
    num_half = half_update_steps(num_updates)

    def output_act(params, obs, mask, rng):
        """The output policy as the evaluation against random plays it."""
        return sample_logits(network.apply(params, obs)[0], mask, rng)

    def output_probs(params, obs, legal):
        logits = network.apply(params, obs)[0]
        return jax.nn.softmax(jnp.where(legal, logits, -jnp.inf), axis=-1)

    def env_step(carry, rng):
        params, env_state, obs, metric_carry = carry
        rng_action, rng_step = jax.random.split(rng)
        logits, _ = network.apply(params, obs)
        legal = jax.vmap(env.get_avail_actions)(env_state)
        policy = legal_policy(logits, legal.astype(jnp.float32))
        action = jax.random.categorical(rng_action, jnp.where(legal, logits, -jnp.inf))
        step_keys = jax.random.split(rng_step, num_envs)
        next_state, next_obs, reward, absorbing, done, info = jax.vmap(env.step)(
            step_keys, env_state, action
        )
        if parallel:  # every player decides
            player_id = jnp.broadcast_to(jnp.arange(num_players), action.shape)
        else:
            player_id = env_state.current_player_idx
        reg_weight = jax.vmap(
            lambda state, acting: regularisation_weights(
                team_of(state), acting, num_teams
            )
        )(env_state, player_id)
        step = Batch(
            obs=obs,
            legal=legal,
            player_id=player_id,
            action=action,
            policy=policy,
            reward=reward,
            done=done,
            truncated=done[:, None] & ~absorbing,
            reg_weight=reg_weight,
            valid=jnp.zeros_like(done),  # set on the whole window
        )
        totals = {}
        if gm is not None:
            if not parallel:  # the acting player's distribution in its row
                policy = jnp.broadcast_to(
                    policy[:, None], (num_envs, num_players, policy.shape[-1])
                )
            if game.metrics_info is not None:
                info = jax.vmap(game.metrics_info)(step_keys, info)
            metric_carry, counts = jax.vmap(gm.step)(
                metric_carry, env_state, action, next_state, reward, done, info, policy
            )
            totals = masked_totals(counts, jnp.ones(reward.shape, dtype=jnp.bool_))
        return (params, next_state, next_obs, metric_carry), (step, totals)

    def update(runner: RunnerState, unused: None) -> tuple[RunnerState, dict]:
        rng, rng_steps = jax.random.split(runner.rng)
        (_, env_state, obs, metric_carry), (new, game_totals) = lax.scan(
            env_step,
            (runner.learner.params, runner.env_state, runner.obs, runner.metric_carry),
            jax.random.split(rng_steps, num_steps),
        )
        window = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([a, b]), runner.context, new
        )
        window = window._replace(valid=complete_episode_mask(window.done, context))
        learner, stats = learner_update(
            runner.learner,
            interleave(window) if parallel else window,
            starts,
            network.apply,
            optimizer,
            config,
        )
        ended = window.done[context:]
        stats["episodes_trained"] = jnp.sum(ended)
        stats["trained_steps"] = jnp.sum(window.valid)
        stats["episodes_truncated"] = jnp.sum(
            ended & window.truncated[context:].any(-1)
        )
        stats["game_totals"] = jax.tree_util.tree_map(
            lambda x: x.sum(0), game_totals
        )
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
            metric_carry=metric_carry,
            half_params=half_params,
            rng=rng,
        )
        return runner, stats

    def block(runner: RunnerState, seed: IntArray, tables: Any) -> RunnerState:
        runner, stats = lax.scan(update, runner, None, eval_interval)
        game_totals = jax.tree_util.tree_map(
            lambda x: x.sum(0), stats.pop("game_totals")
        )
        episodes = jnp.maximum(stats["episodes_trained"].sum(), 1)
        truncated = stats.pop("episodes_truncated").sum()
        metrics = {k: v.mean() for k, v in stats.items()}
        metrics["ep_length_avg"] = stats["trained_steps"].sum() / episodes
        metrics["episodes_truncated_frac"] = truncated / episodes
        metrics["reg_update"] = metrics["reg_update"] * eval_interval  # count
        if gm is not None:
            metrics.update(prefixed("game", gm.summarize(game_totals)))
        learner = runner.learner
        metrics.update(
            game.vs_random(
                output_act,
                learner.params_target,
                config["compare_episodes"],
                eval_key(runner.rng),
            )
        )
        exact_tables = {}
        if exact is not None:
            step = learner.learner_step
            due = (step % config["exact_eval_interval"] == 0) | (step == num_updates)
            metrics["exact_due"] = due
            obs_s, legal_s = exact.inputs(tables)

            def table(params):
                return probs_in_chunks(
                    lambda o, l: output_probs(params, o, l), obs_s, legal_s
                )

            if exact.device_metrics is not None:

                def compute():
                    target = table(learner.params_target)
                    out = dict(exact.device_metrics(tables, target))
                    online = exact.device_metrics(tables, table(learner.params))
                    out["exploitability_online"] = online["exploitability"]
                    return out

                metrics["exact"] = lax.cond(due, compute, _zeros_like_output(compute))
            else:
                exact_tables = {
                    "target": table(learner.params_target),
                    "online": table(learner.params),
                }
        io_callback(log_fn, None, seed, learner.learner_step, metrics, exact_tables)
        return runner

    def train(rng: PRNGKeyArray, seed: IntArray, tables: Any) -> RunnerState:
        rng, rng_reset, rng_init = jax.random.split(rng, 3)
        env_state, obs = jax.vmap(env.reset)(jax.random.split(rng_reset, num_envs))
        params = network.init(rng_init, obs[0])
        runner = RunnerState(
            learner=init_learner(params, optimizer),
            env_state=env_state,
            obs=obs,
            context=empty_context(
                context,
                obs.shape[:-1],
                obs.shape[-1],
                env.num_actions,
                num_players,
            ),
            metric_carry=()
            if gm is None
            else jax.tree_util.tree_map(
                lambda x: jnp.broadcast_to(x, (num_envs,) + x.shape), gm.init_carry()
            ),
            half_params=params,  # replaced after num_half updates
            rng=rng,
        )
        runner, _ = lax.scan(
            lambda r, _: (block(r, seed, tables), None),
            runner,
            None,
            num_updates // eval_interval,
        )
        return runner

    return train


def run(config: dict, spec: RNaDGame) -> str:
    """The per-game scripts' main(), on the resolved config: run directory,
    wandb, training of num_seeds vmapped seeds with logging, final summary
    and checkpoints. Returns the run directory.

    Run directory ({save_dir}/{job_type}_{timestamp}/; run_utils):
        config.yaml              resolved config, with half_update_steps
        results.jsonl            one record per seed every eval_interval
                                 learner steps: update_step (learner steps
                                 done), env_steps, the training statistics
                                 averaged over the interval (loss, loss_v,
                                 loss_nerd, alpha, grad_norm, episodes_trained
                                 and trained_steps per update; ep_length_avg
                                 and episodes_truncated_frac of the episodes
                                 trained on; reg_update counts the
                                 regularisation updates in the interval), the
                                 output policy's evaluation against random
                                 (*_vs_random), the game metrics of the
                                 interval's rollouts (game/, games with step
                                 metrics) and, when due, the exact metrics
                                 (exploitability and value_vs_random of the
                                 output policy, the game/ metrics of the Kuhn
                                 and Leduc policy tables, and
                                 exploitability_online, of params)
        half/policy_{i}.msgpack  params_target after half_update_steps(
                                 num_update_steps) learner steps
        full/policy_{i}.msgpack  params_target after all of them
    (checkpoints when save_checkpoints; i = 0..num_seeds-1, the wandb run
    "{seed}_{i}"). A checkpoint holds the flax params of RNaDNetwork(
    num_actions, policy_network_layers), mapping one player's observation to
    (logits, value); the policy is the softmax over the legal actions. Load
    with run_utils.load_params(path, network.init(rng, obs)).
    """
    config["half_update_steps"] = half_update_steps(config["num_update_steps"])
    game = spec.make_game(config)
    exact = game.exact
    run_dir = make_run_dir(config)
    wandb_runs: list = []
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
                config=config,
                mode=None if config["wandb"] else "disabled",
                dir=str(REPO_ROOT),
                reinit="create_new",
            )
            for i in range(config["num_seeds"])
        ]
        results_log = ResultsLog(run_dir, wandb_runs)
        exact_by_seed: dict[int, list[tuple[int, dict[str, float]]]] = {}
        evals_by_seed: dict[int, list[tuple[int, dict[str, float]]]] = {}
        print(f"Run directory: {run_dir}")

        def log_fn(seed, learner_steps, metrics, exact_tables) -> None:
            seed_i, update = int(seed), int(learner_steps)
            env_steps = env_steps_after(update - 1, config)
            metrics = dict(metrics)
            device_exact = metrics.pop("exact", {})
            due = bool(metrics.pop("exact_due", False))
            record = {
                "update_step": update,
                "env_steps": env_steps,
                **{k: np.asarray(v) for k, v in metrics.items()},
            }
            evals = {k: float(v) for k, v in metrics.items() if is_eval_metric(k)}
            evals_by_seed.setdefault(seed_i, []).append((env_steps, evals))
            line = (
                f"seed {seed_i} learner step {update}/{config['num_update_steps']} "
                f"({env_steps} env steps): loss {float(metrics['loss']):.4f}, "
                f"avg_return_vs_random {evals['avg_return_vs_random']:+.4f}"
            )
            if due:
                if exact.host_metrics is None:
                    values = {k: float(v) for k, v in device_exact.items()}
                else:
                    values = exact.host_metrics(
                        np.asarray(exact_tables["target"], dtype=np.float64)
                    )
                    online = np.asarray(exact_tables["online"], dtype=np.float64)
                    values["exploitability_online"] = exact.host_metrics(online)[
                        "exploitability"
                    ]
                exact_by_seed.setdefault(seed_i, []).append((env_steps, values))
                record.update(values)
                line += (
                    f", exploitability {values['exploitability']:.4f} (online "
                    f"{values['exploitability_online']:.4f})"
                )
            results_log.log(record, seed_i)
            print(line, flush=True)

        rng_seeds = jax.random.split(
            jax.random.PRNGKey(config["seed"]), config["num_seeds"]
        )
        seeds = jnp.arange(config["num_seeds"])
        tables = None if exact is None else exact.tables
        print("Starting compile...")
        start = time.time()
        train = (
            jax.jit(
                jax.vmap(make_train(config, spec, game, log_fn), in_axes=(0, 0, None))
            )
            .lower(rng_seeds, seeds, tables)
            .compile()
        )
        print(f"Compile finished in {time.time() - start:.1f} s")
        start = time.time()
        final = jax.block_until_ready(train(rng_seeds, seeds, tables))
        jax.effects_barrier()  # every logging callback has run
        print(
            f"Trained {config['num_seeds']} seed(s) x {config['num_update_steps']} "
            f"learner steps in {time.time() - start:.1f} s (all seeds in "
            "parallel, evaluations included)"
        )
        print_final_evals(evals_by_seed)
        print_final_exact(exact_by_seed)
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
    return run_dir
