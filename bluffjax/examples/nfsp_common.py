"""
Neural Fictitious Self-Play (NFSP; Heinrich & Silver 2016, arXiv:1603.01121)
for any game, with the best-response (BR) learner pluggable: PPONFSP learns
the BR with PPO (ppo_common.PPO), PQNNFSP with PQN (pqn_common.PQN) in place
of NFSP's DQN. selfplay_common.py does the rollouts, evaluation, logging,
sweeps and checkpoints; the per-game scripts (e.g.
bluffjax/examples/leduc/leduc_ppo_nfsp.py) only pick the game, and every game
runs this code with the hyperparameters of its config_{ppo,pqn}_nfsp.yaml
(the same names and defaults in every game).

Two networks play every seat: the BR (the train state's network,
ActorCriticDiscreteMLP for PPO, QNetworkDiscreteMLP for PQN) and the average
policy, an ActorDiscreteMLP(action_dim=env.num_actions,
hidden_dim=fc_dim_size) whose policy is the softmax of its logits over the
legal actions. The average policy is NFSP's output strategy: it is the
evaluated policy (exploitability, value_vs_random, *_vs_random).

- Policy mixing (br_mode_scheme): at the first step of every game each
  player draws the policy it follows for the whole game. anticipatory: every
  player independently, the BR with probability anticipatory_eta and the
  average policy otherwise (NFSP's anticipatory dynamics). learner_seat:
  exactly one player per game, drawn uniformly, follows the BR and every
  other player the average policy, so the BR learns a best response to the
  average policy alone (as in XFP), from 1 / num_agents of the decisions.
- BR learning, along every player's own decisions (selfplay_common.gae and
  q_lambda_targets; truncated games as there):
  - PPO is on-policy: the actor and critic train only on the decisions made
    while following the BR (Rollout.learner). Everything else is
    ppo_common.PPO (clipped surrogate with per-minibatch normalised
    advantages, clipped value loss, Adam after gradient clipping), with its
    entropy coefficient ent_coef until ent_decay_start x num_update_steps
    updates, then linear to ent_coef x ent_final_frac at the last update
    (1.0: constant), and the target KL: an update's epochs stop after the
    first epoch whose mean approximate KL (kl_backward over its minibatches)
    exceeds target_kl (.inf: never; epochs_run logs how many ran).
  - PQN is off-policy, as NFSP's DQN: the Q-network learns from every
    decision, whichever policy took it. Peng's Q(lambda) trace runs through
    the decisions of the epsilon-greedy BR and is cut at the average
    policy's (q_lambda x [BR decision]), so those give one-step targets.
    Everything else is pqn_common.PQN (epsilon schedule, optimizer adam or
    radam).
- Average policy: every BR decision goes to a reservoir of
  sl_reservoir_capacity decisions (Algorithm R over all BR decisions,
  reservoir_append) as (observation, legal actions, target action), and
  after every BR update the average policy takes sl_num_steps_per_update
  steps of cross-entropy over the legal actions on uniform minibatches of
  sl_batch_size from it (none while it is empty). The reservoir stores the
  observations as sl_obs_dtype, a setting of the game: bool (a quarter of
  float32's memory) where every observation feature is 0 or 1, uint8 (the
  same memory) where every feature is a whole number from 0 to 255, float32
  otherwise; the average policy trains on them as float32. Adam (eps 1e-5) after
  clipping the gradient's global norm to sl_max_grad_norm, learning rate
  linear over all SL steps from sl_lr to sl_lr x sl_lr_final_frac.
- Reservoir target (sl_target): sampled, the action the BR played; greedy,
  the argmax over the legal actions of the BR's logits (PPO) or Q-values
  (PQN); sharpened, a sample of the softmax of those divided by
  sl_target_temperature. The BR always plays and learns from the action it
  sampled; only the stored target changes. An entropy-softened PPO BR makes
  the average policy converge to a smoothed fictitious-play fixed point
  rather than a Nash equilibrium, which greedy and sharpened avoid.

Evaluation (selfplay_common): the average policy, sampled from its softmax,
is evaluated exactly where the game has an exact evaluation
(exploitability, value_vs_random, game/ table metrics) and against random
(*_vs_random); the BR's exploitability is logged as br_exploitability (its
softmax policy for PPO, the greedy one for PQN) and the BR plays the same
games against random, logged as {stat}_br_vs_random (PPO sampled, PQN
greedy). The step-based game metrics of the self-play rollouts are split by
the policy the credited player followed in its game: game/<rate> for the
average policy, game_br/<rate> for the BR. With log_br_gap (Leduc Hold'em,
br_mode_scheme anticipatory), every exact evaluation also logs the exact
quality of the BR's table against the average policy and against the
per-hand anticipatory mixture: br_value_vs_*, learned_value_vs_* and
br_gap_vs_* (bluffjax/utils/game_utils/leduc_br_gap.py).

Logged per update besides the BR learner's own metrics (ppo_common,
pqn_common): br_decision_frac (share of decisions taken by the BR),
avg_policy_return_per_episode and br_return_per_episode (mean return of the
players following each policy in the games that ended), sl_target_differs_frac
(BR decisions whose stored target is not the action played), sl_loss,
sl_acc (argmax of the average policy = target), sl_grad_norm, sl_lr (of the
next SL step), sl_buffer_size and sl_buffer_seen.

Checkpoints (selfplay_common.py's run directory), for every instance i at
half and full budget:
    avg_policy_{i}.msgpack  the average policy, ActorDiscreteMLP(
                            action_dim=env.num_actions,
                            hidden_dim=fc_dim_size): logits
    br_{i}.msgpack          the BR: PPO-NFSP ActorCriticDiscreteMLP (logits,
                            value in env reward units), PQN-NFSP
                            QNetworkDiscreteMLP (Q-values in env reward
                            units; its policy is the argmax over the legal
                            actions)
Both take one player's observation (env.obs_from_state); load with
run_utils.load_params(path, network.init(rng, obs)) and mask illegal actions
before the softmax or argmax.
"""

from typing import Any, NamedTuple

from flax.training.train_state import TrainState
import jax
from jax import lax
import jax.numpy as jnp
import optax

from bluffjax.examples.eval_common import sample_logits
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.selfplay_common import (
    Algorithm,
    HParams,
    Rollout,
    Transition,
    linear_schedule,
)
from bluffjax.networks.mlp import ActorDiscreteMLP
from bluffjax.utils.jax_utils import pytree_norm
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

BR_MODE_SCHEMES = ("anticipatory", "learner_seat")
SL_TARGETS = ("sampled", "greedy", "sharpened")
# sl_obs_dtype: the dtype the reservoir stores observations in
SL_OBS_DTYPES = {"float32": jnp.float32, "bool": jnp.bool_, "uint8": jnp.uint8}
# Scalar hyperparameters of NFSP itself a sweep may vary (and the BR's)
NFSP_SWEEPABLE = (
    "anticipatory_eta",
    "sl_lr",
    "sl_lr_final_frac",
    "sl_max_grad_norm",
    "sl_target_temperature",
)


# =============================================================================
# Reservoir buffer
# =============================================================================


class Reservoir(NamedTuple):
    """Algorithm R sample of the BR decisions: rows [0, size) are filled;
    seen counts every decision offered so far."""

    obs: FloatArray  # (capacity, obs_dim)
    action_mask: BoolArray  # (capacity, num_actions)
    action: IntArray  # (capacity,) the target action
    seen: IntArray
    size: IntArray


def init_reservoir(capacity: int, obs_dim: int, num_actions: int, obs_dtype) -> Reservoir:
    return Reservoir(
        obs=jnp.zeros((capacity, obs_dim), dtype=obs_dtype),
        action_mask=jnp.zeros((capacity, num_actions), dtype=jnp.bool_),
        action=jnp.zeros((capacity,), dtype=jnp.int32),
        seen=jnp.array(0, dtype=jnp.int32),
        size=jnp.array(0, dtype=jnp.int32),
    )


def reservoir_append(
    buffer: Reservoir,
    obs: FloatArray,
    action_mask: BoolArray,
    action: IntArray,
    valid: BoolArray,
    rng: PRNGKeyArray,
) -> Reservoir:
    """Adds the valid rows to the reservoir exactly as Algorithm R would when
    processing them one at a time in order.

    The k-th valid item of the whole stream (k from 0) goes to slot k while the
    buffer is not full, and otherwise replaces slot j ~ U{0, ..., k} if
    j < capacity. Whether and where an item is written doesn't depend on the
    buffer contents, so the batch is written with one scatter; when several
    items pick the same slot the latest one wins, as in the sequential version.
    """
    capacity = buffer.action.shape[0]
    valid_i = valid.astype(jnp.int32)
    k = buffer.seen + jnp.cumsum(valid_i) - valid_i
    j = jax.random.randint(rng, k.shape, 0, k + 1, dtype=jnp.int32)
    slot = jnp.where(k < capacity, k, j)
    write = valid & (slot < capacity)
    slot = jnp.where(write, slot, capacity)
    last_writer = (
        jnp.full((capacity,), -1, dtype=jnp.int32)
        .at[slot]
        .max(jnp.where(write, k, -1), mode="drop")
    )
    write = write & (last_writer[jnp.minimum(slot, capacity - 1)] == k)
    slot = jnp.where(write, slot, capacity)  # out of range: dropped
    num_new = valid_i.sum()
    return Reservoir(
        obs=buffer.obs.at[slot].set(obs.astype(buffer.obs.dtype), mode="drop"),
        action_mask=buffer.action_mask.at[slot].set(action_mask, mode="drop"),
        action=buffer.action.at[slot].set(action, mode="drop"),
        seen=buffer.seen + num_new,
        size=jnp.minimum(capacity, buffer.size + num_new),
    )


def sample_reservoir(rng: PRNGKeyArray, buffer: Reservoir, batch_size: int):
    """Uniform sample (with replacement) of (obs as float32, action_mask,
    action) from the filled rows."""
    indices = jax.random.randint(
        rng, (batch_size,), 0, jnp.maximum(buffer.size, 1), dtype=jnp.int32
    )
    obs = buffer.obs[indices].astype(jnp.float32)
    return obs, buffer.action_mask[indices], buffer.action[indices]


def draw_br_modes(
    rng: PRNGKeyArray, shape: tuple[int, int], scheme: str, eta
) -> BoolArray:
    """(num_envs, num_agents) policy of every player for a new game, True =
    BR: anticipatory, every player independently with probability eta;
    learner_seat, exactly one player per game, drawn uniformly."""
    if scheme == "learner_seat":
        seat = jax.random.randint(rng, shape[:-1], 0, shape[-1])
        return jax.nn.one_hot(seat, shape[-1], dtype=jnp.bool_)
    return jax.random.bernoulli(rng, p=eta, shape=shape)


# =============================================================================
# Best-response learners
# =============================================================================


class PPOBestResponse(PPO):
    """ppo_common.PPO trained on the BR's decisions only, with NFSP's entropy
    schedule (ent_decay_start) and target KL."""

    SWEEPABLE = PPO.SWEEPABLE + ("ent_decay_start", "target_kl")

    def regulariser_coefs(self, train_state, update_step, h):
        num_updates = self.config["num_update_steps"]
        start = h["ent_decay_start"] * num_updates
        span = jnp.maximum(num_updates - 1 - start, 1.0)
        frac = jnp.clip((update_step - start) / span, 0.0, 1.0)
        return {"ent_coef": h["ent_coef"] * (1.0 + frac * (h["ent_final_frac"] - 1.0))}

    def stop_epochs(self, h):
        return lambda stats: stats["kl_backward"].mean() > h["target_kl"]

    def update(self, train_state, extra, rollout: Rollout, rng, update_step, h):
        tr = rollout.tr
        aux = {k: tr.aux[k] for k in ("log_prob", "value")}
        rollout = rollout._replace(tr=tr._replace(aux=aux), learner=tr.aux["is_br"])
        return super().update(train_state, extra, rollout, rng, update_step, h)


class PQNBestResponse(PQN):
    """pqn_common.PQN on every decision, the trace cut at the average
    policy's."""

    def traces(self, rollout: Rollout, h) -> FloatArray:
        return h["q_lambda"] * rollout.tr.aux["is_br"].astype(jnp.float32)


# =============================================================================
# NFSP
# =============================================================================


class Extra(NamedTuple):
    """What NFSP carries besides the BR's train state."""

    avg: TrainState  # the average policy
    reservoir: Reservoir


class NFSP(Algorithm):
    """NFSP with the best-response learner BEST_RESPONSE (PPONFSP, PQNNFSP)."""

    BEST_RESPONSE: type  # PPOBestResponse or PQNBestResponse

    def __init__(self, config: dict, env) -> None:
        super().__init__(config, env)
        if config["br_mode_scheme"] not in BR_MODE_SCHEMES:
            raise ValueError(
                f"br_mode_scheme must be one of {BR_MODE_SCHEMES}, "
                f"got {config['br_mode_scheme']!r}"
            )
        if config["sl_target"] not in SL_TARGETS:
            raise ValueError(
                f"sl_target must be one of {SL_TARGETS}, got {config['sl_target']!r}"
            )
        if config["sl_obs_dtype"] not in SL_OBS_DTYPES:
            raise ValueError(
                f"sl_obs_dtype must be one of {tuple(SL_OBS_DTYPES)}, "
                f"got {config['sl_obs_dtype']!r}"
            )
        self.log_br_gap = config.get("log_br_gap", False)
        if self.log_br_gap and config["br_mode_scheme"] != "anticipatory":
            raise ValueError("log_br_gap needs br_mode_scheme anticipatory")
        self.br = self.BEST_RESPONSE(config, env)
        self.network = self.br.network
        self.avg_network = ActorDiscreteMLP(
            action_dim=env.num_actions, hidden_dim=config["fc_dim_size"]
        )
        # BR keys, then the average policy's action, the game's policies and
        # the sharpened target
        self.num_act_keys = self.br.num_act_keys + 3
        self.num_sl_steps = config["num_update_steps"] * config["sl_num_steps_per_update"]

    # The BR: the train state

    def optimizer(self, h: HParams):
        return self.br.optimizer(h)

    # The average policy and the reservoir: Extra

    def sl_optimizer(self, h: HParams):
        lr = linear_schedule(h["sl_lr"], h["sl_lr_final_frac"], self.num_sl_steps)
        tx = optax.chain(
            optax.clip_by_global_norm(h["sl_max_grad_norm"]),
            optax.adam(learning_rate=lr, eps=1e-5),
        )
        return tx, lr

    def init_extra(self, params, obs, rng, h):
        tx, _ = self.sl_optimizer(h)
        avg = TrainState.create(
            apply_fn=self.avg_network.apply, params=self.avg_network.init(rng, obs), tx=tx
        )
        reservoir = init_reservoir(
            self.config["sl_reservoir_capacity"], obs.shape[-1], self.env.num_actions,
            SL_OBS_DTYPES[self.config["sl_obs_dtype"]],
        )
        return Extra(avg=avg, reservoir=reservoir)

    def init_act_state(self, num_envs: int) -> BoolArray:
        # (num_envs, num_agents): who follows the BR in the env's game, drawn
        # at its first step
        return jnp.zeros((num_envs, self.env.num_agents), dtype=bool)

    def act_in_game(
        self, params, extra, act_state, obs, action_mask, player, new_game, keys,
        update_step, h,
    ):
        num_br = self.br.num_act_keys
        rng_avg, rng_modes, rng_target = keys[num_br], keys[num_br + 1], keys[num_br + 2]
        br_mode = jnp.where(
            new_game[:, None],
            draw_br_modes(
                rng_modes, act_state.shape, self.config["br_mode_scheme"],
                h["anticipatory_eta"],
            ),
            act_state,
        )
        if self.parallel:
            is_br = br_mode
        else:
            is_br = jnp.take_along_axis(br_mode, player[:, None], axis=-1)[:, 0]
        br_action, aux, br_probs, br_logits = self.br.act_and_logits(
            params, obs, action_mask, keys[:num_br], update_step, h
        )
        avg_logits = jnp.where(
            action_mask, self.avg_network.apply(extra.avg.params, obs), -jnp.inf
        )
        avg_action = jax.random.categorical(rng_avg, avg_logits)
        action = jnp.where(is_br, br_action, avg_action)
        probs = jnp.where(
            is_br[..., None], br_probs, jax.nn.softmax(avg_logits, axis=-1)
        )
        sl_target = self.config["sl_target"]
        if sl_target == "greedy":
            sl_action = jnp.argmax(br_logits, axis=-1)
        elif sl_target == "sharpened":
            sl_action = jax.random.categorical(
                rng_target, br_logits / h["sl_target_temperature"]
            )
        else:
            sl_action = action
        aux = {**aux, "is_br": is_br, "br_mode": br_mode, "sl_action": sl_action}
        return action, aux, probs, br_mode

    def update(self, train_state, extra, rollout: Rollout, rng, update_step, h):
        rng_br, rng_append, rng_sl = jax.random.split(rng, 3)
        train_state, _, metrics = self.br.update(
            train_state, (), rollout, rng_br, update_step, h
        )
        tr = rollout.tr
        is_br = tr.aux["is_br"]
        reservoir = reservoir_append(
            extra.reservoir,
            tr.obs.reshape(-1, tr.obs.shape[-1]),
            tr.action_mask.reshape(-1, tr.action_mask.shape[-1]),
            tr.aux["sl_action"].reshape(-1),
            is_br.reshape(-1),
            rng_append,
        )
        avg, sl_stats = self.sl_update(extra.avg, reservoir, rng_sl)

        # Returns of the games that ended, by the policy each player followed.
        ended = jnp.broadcast_to(tr.done[..., None], tr.game_return.shape)
        br_mode = tr.aux["br_mode"]
        by_policy = {}
        for name, players in (("avg_policy", ended & ~br_mode), ("br", ended & br_mode)):
            by_policy[f"{name}_return_per_episode"] = (tr.game_return * players).sum() / (
                jnp.maximum(players.sum(), 1)
            )
        _, sl_lr = self.sl_optimizer(h)
        metrics.update(
            {
                **sl_stats,
                **by_policy,
                "br_decision_frac": is_br.mean(),
                "sl_target_differs_frac": ((tr.aux["sl_action"] != tr.action) & is_br).sum()
                / jnp.maximum(is_br.sum(), 1),
                "sl_lr": sl_lr(avg.step),
                "sl_buffer_size": reservoir.size.astype(jnp.float32),
                "sl_buffer_seen": reservoir.seen.astype(jnp.float32),
            }
        )
        return train_state, Extra(avg=avg, reservoir=reservoir), metrics

    def sl_update(self, avg: TrainState, reservoir: Reservoir, rng):
        """sl_num_steps_per_update cross-entropy steps of the average policy
        on the reservoir (skipped while it is empty); their mean stats."""

        def step(carry, unused):
            avg, rng = carry
            rng, rng_batch = jax.random.split(rng)
            obs, mask, target = sample_reservoir(
                rng_batch, reservoir, self.config["sl_batch_size"]
            )

            def loss(params):
                logits = jnp.where(mask, self.avg_network.apply(params, obs), -jnp.inf)
                log_probs = jax.nn.log_softmax(logits, axis=-1)
                ce = -jnp.take_along_axis(log_probs, target[:, None], axis=-1).mean()
                acc = (jnp.argmax(logits, axis=-1) == target).mean()
                return ce, {"sl_loss": ce, "sl_acc": acc}

            def train(avg):
                (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(avg.params)
                stats["sl_grad_norm"] = pytree_norm(grads)
                return avg.apply_gradients(grads=grads), stats

            def skip(avg):
                zero = jnp.array(0.0, dtype=jnp.float32)
                return avg, {"sl_loss": zero, "sl_acc": zero, "sl_grad_norm": zero}

            avg, stats = lax.cond(reservoir.size > 0, train, skip, avg)
            return (avg, rng), stats

        (avg, _), stats = lax.scan(
            step, (avg, rng), None, self.config["sl_num_steps_per_update"]
        )
        return avg, jax.tree_util.tree_map(jnp.mean, stats)

    # Evaluation and checkpoints

    def eval_params(self, params, extra):
        return extra.avg.params

    def eval_act(self, params, obs, action_mask, rng):
        return sample_logits(self.avg_network.apply(params, obs), action_mask, rng)

    def eval_probs(self, params, obs, legal):
        logits = self.avg_network.apply(params, obs)
        return jax.nn.softmax(jnp.where(legal, logits, -jnp.inf), axis=-1)

    def exact_extra(self, params, extra):
        return {"br_": (self.br.eval_probs, params)}

    def vs_random_extra(self, params, extra):
        return {"br": (self.br.eval_act, params)}

    def check_game(self, game) -> None:
        if self.log_br_gap and (game.exact is None or game.exact.br_gap is None):
            raise ValueError(
                "log_br_gap needs a game with an exact best-response gap "
                "(Leduc Hold'em) and exact_eval_interval > 0"
            )

    def exact_host_metrics(self, exact, tables, hp):
        if not self.log_br_gap:
            return {}
        eta = hp.get("hp/anticipatory_eta", self.config["anticipatory_eta"])
        return exact.br_gap(tables[""], tables["br_"], float(eta))

    def metric_groups(self, tr: Transition) -> dict[str, BoolArray]:
        br_mode = tr.aux["br_mode"]
        return {"game": ~br_mode, "game_br": br_mode}

    def checkpoints(self, params, extra) -> dict[str, Any]:
        return {"avg_policy": extra.avg.params, "br": params}


class PPONFSP(NFSP):
    """NFSP with a PPO best response."""

    BEST_RESPONSE = PPOBestResponse
    SWEEPABLE = PPOBestResponse.SWEEPABLE + NFSP_SWEEPABLE


class PQNNFSP(NFSP):
    """NFSP with a PQN best response."""

    BEST_RESPONSE = PQNBestResponse
    SWEEPABLE = PQNBestResponse.SWEEPABLE + NFSP_SWEEPABLE
