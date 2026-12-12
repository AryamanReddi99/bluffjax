"""
Self-play PQN for any game (Gallici et al. 2024, "Simplifying Deep Temporal
Difference Learning"; selfplay_common.py does the rollouts, evaluation,
logging, sweeps and checkpoints, the per-game scripts only pick the game).

One Q-network with LayerNorm, QNetworkDiscreteMLP(action_dim=env.num_actions,
hidden_dim=fc_dim_size), plays every seat epsilon-greedily over the legal
actions and learns from Peng's Q(lambda) targets (q_lambda) of its own
rollouts, along every player's own decisions (selfplay_common.q_lambda_targets;
every decision is the epsilon-greedy policy's, so the trace is never cut).

- Loss: 0.5 (Q(s, a) - G)^2 averaged over the minibatch's decisions with a
  known outcome; optimizer adam or radam (purejaxql's) after clipping the
  gradient's global norm to max_grad_norm; num_epochs passes in
  num_minibatches minibatches per update.
- Schedules: the learning rate linear over all gradient steps from lr to lr
  * lr_final_frac; epsilon linear from start_e to end_e over the first
  exploration_fraction of the updates, then end_e.
- The evaluated policy is the greedy one: argmax of Q over the legal
  actions, ties to the first.

Checkpoints: q_network_{i}.msgpack, the Q-network's params; its outputs are
Q-values in env reward units.
"""

import jax
import jax.numpy as jnp
import optax

from bluffjax.examples.eval_common import epsilon_greedy_probs
from bluffjax.examples.selfplay_common import (
    Algorithm,
    HParams,
    Rollout,
    linear_schedule,
    minibatch_epochs,
    q_lambda_targets,
)
from bluffjax.networks.mlp import QNetworkDiscreteMLP
from bluffjax.utils.jax_utils import pytree_norm
from bluffjax.utils.typing import FloatArray

OPTIMIZERS = {"adam": optax.adam, "radam": optax.radam}


def greedy(q_vals, action_mask):
    """argmax of Q over the legal actions, ties to the first."""
    return jnp.argmax(jnp.where(action_mask, q_vals, -jnp.inf), axis=-1)


class PQN(Algorithm):
    SWEEPABLE = (
        "lr",
        "lr_final_frac",
        "gamma",
        "q_lambda",
        "max_grad_norm",
        "start_e",
        "end_e",
    )
    num_act_keys = 2  # exploration coin, random action

    def __init__(self, config: dict, env) -> None:
        super().__init__(config, env)
        if config["optimizer"] not in OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {sorted(OPTIMIZERS)}, got {config['optimizer']!r}"
            )
        self.network = QNetworkDiscreteMLP(
            action_dim=env.num_actions, hidden_dim=config["fc_dim_size"]
        )

    def optimizer(self, h: HParams):
        lr = linear_schedule(h["lr"], h["lr_final_frac"], self.num_gradient_steps)
        tx = optax.chain(
            optax.clip_by_global_norm(h["max_grad_norm"]),
            OPTIMIZERS[self.config["optimizer"]](learning_rate=lr),
        )
        return tx, lr

    def epsilon(self, update_step, h):
        decay_steps = max(
            self.config["exploration_fraction"] * self.config["num_update_steps"], 1
        )
        frac = jnp.minimum(1.0, update_step.astype(jnp.float32) / decay_steps)
        return h["start_e"] + frac * (h["end_e"] - h["start_e"])

    def act(self, params, obs, action_mask, keys, update_step, h):
        action, aux, probs, _ = self.act_and_logits(
            params, obs, action_mask, keys, update_step, h
        )
        return action, aux, probs

    def act_and_logits(self, params, obs, action_mask, keys, update_step, h):
        """act() and the masked Q-values."""
        q_vals = self.network.apply(params, obs)
        q_vals = jnp.where(action_mask, q_vals, -jnp.inf)
        greedy_action = jnp.argmax(q_vals, axis=-1)
        eps = self.epsilon(update_step, h)
        explore = jax.random.uniform(keys[0], greedy_action.shape) < eps
        random_action = jax.random.categorical(
            keys[1], jnp.where(action_mask, 0.0, -jnp.inf)
        )
        action = jnp.where(explore, random_action, greedy_action)
        aux = {"q_max": jnp.max(q_vals, axis=-1)}
        probs = epsilon_greedy_probs(greedy_action, action_mask, eps)
        return action, aux, probs, q_vals

    def traces(self, rollout: Rollout, h) -> FloatArray:
        """Trace coefficient of every decision (q_lambda_targets):
        q_lambda, as every decision is the epsilon-greedy policy's."""
        return jnp.full(rollout.tr.aux["q_max"].shape, h["q_lambda"])

    def update(self, train_state, extra, rollout: Rollout, rng, update_step, h):
        tr = rollout.tr
        last_q = self.network.apply(train_state.params, rollout.last_obs)
        last_q_max = jnp.max(jnp.where(rollout.last_mask, last_q, -jnp.inf), axis=-1)
        q_max = tr.aux["q_max"]
        targets, valid = q_lambda_targets(
            self.parallel, rollout, q_max, self.traces(rollout, h), last_q_max,
            h["gamma"],
        )
        data = (tr.obs, tr.action, targets, valid)
        train_state, stats = minibatch_epochs(
            train_state, data, self.decision_dims, self.config["num_epochs"],
            self.config["num_minibatches"], rng, self.minibatch_step,
        )
        metrics = {
            **stats,
            "q_sample_frac": valid.mean(),
            "epsilon": self.epsilon(update_step, h),
        }
        return train_state, extra, metrics

    def minibatch_step(self, train_state, minibatch):
        obs, action, targets, valid = minibatch

        def loss(params):
            q_vals = self.network.apply(params, obs)
            chosen_q = jnp.take_along_axis(
                q_vals, action[..., None].astype(jnp.int32), axis=-1
            ).squeeze(-1)
            mask = valid.astype(jnp.float32)
            denom = jnp.maximum(mask.sum(), 1.0)
            td_loss = (0.5 * jnp.square(chosen_q - targets) * mask).sum() / denom
            return td_loss, {
                "td_loss": td_loss,
                "q_values": (chosen_q * mask).sum() / denom,
                "mean_target": (targets * mask).sum() / denom,
            }

        (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(train_state.params)
        stats["grad_norm"] = pytree_norm(grads)
        return train_state.apply_gradients(grads=grads), stats

    def eval_act(self, params, obs, action_mask, rng):
        return greedy(self.network.apply(params, obs), action_mask)

    def eval_probs(self, params, obs, legal):
        q_vals = self.network.apply(params, obs)
        return jax.nn.one_hot(greedy(q_vals, legal), legal.shape[-1], dtype=jnp.float32)

    def checkpoints(self, params, extra):
        return {"q_network": params}
