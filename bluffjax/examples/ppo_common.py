"""
Self-play PPO for any game (selfplay_common.py does the rollouts, evaluation,
logging, sweeps and checkpoints; the per-game scripts, e.g.
bluffjax/examples/kuhn/kuhn_ppo.py, only pick the game).

One actor-critic, ActorCriticDiscreteMLP(action_dim=env.num_actions,
hidden_dim=fc_dim_size), plays every seat; its policy is the softmax of the
logits over the legal actions, the policy that is evaluated (there is no
average policy).

- Targets: GAE along every player's own decisions (selfplay_common.gae), in
  env reward units.
- Loss, on every minibatch of the decisions with a known outcome (means over
  them): the clipped surrogate (clip_eps) with the advantages normalised per
  minibatch, vf_coef times the clipped value loss (vf_clip, reward units),
  minus ent_coef_t times the entropy. Adam (eps 1e-5) after clipping the
  gradient's global norm to max_grad_norm; num_epochs passes over a new
  permutation of the decisions in num_minibatches minibatches per update.
- Schedules, linear over all gradient steps: the learning rate from lr to lr
  * lr_final_frac, the entropy coefficient from ent_coef to ent_coef *
  ent_final_frac (1.0: constant; ent_coef_t is the value at the start of the
  update).

Checkpoints: policy_{i}.msgpack, the actor-critic's params; its outputs are
(logits, value in env reward units).
"""

import distrax
import jax
import jax.numpy as jnp
import optax

from bluffjax.examples.eval_common import sample_logits
from bluffjax.examples.selfplay_common import (
    Algorithm,
    HParams,
    Rollout,
    gae,
    linear_schedule,
    masked_mean,
    minibatch_epochs,
)
from bluffjax.networks.mlp import ActorCriticDiscreteMLP
from bluffjax.utils.jax_utils import pytree_norm


class PPO(Algorithm):
    SWEEPABLE = (
        "lr",
        "lr_final_frac",
        "ent_coef",
        "ent_final_frac",
        "gamma",
        "gae_lambda",
        "clip_eps",
        "vf_coef",
        "max_grad_norm",
    )
    num_act_keys = 1

    def __init__(self, config: dict, env) -> None:
        super().__init__(config, env)
        self.network = ActorCriticDiscreteMLP(
            action_dim=env.num_actions, hidden_dim=config["fc_dim_size"]
        )

    def optimizer(self, h: HParams):
        lr = linear_schedule(h["lr"], h["lr_final_frac"], self.num_gradient_steps)
        tx = optax.chain(
            optax.clip_by_global_norm(h["max_grad_norm"]),
            optax.adam(learning_rate=lr, eps=1e-5),
        )
        return tx, lr

    def act(self, params, obs, action_mask, keys, update_step, h):
        action, aux, probs, _ = self.act_and_logits(
            params, obs, action_mask, keys, update_step, h
        )
        return action, aux, probs

    def act_and_logits(self, params, obs, action_mask, keys, update_step, h):
        """act() and the masked logits the actions were drawn from."""
        logits, value = self.network.apply(params, obs)
        logits = jnp.where(action_mask, logits, -jnp.inf)
        pi = distrax.Categorical(logits=logits)
        action = pi.sample(seed=keys[0])
        aux = {"log_prob": pi.log_prob(action), "value": value}
        return action, aux, jax.nn.softmax(logits, axis=-1), logits

    # The regularisation of the loss: PPO's entropy bonus. MMD replaces it.

    def regulariser_coefs(self, train_state, update_step, h) -> dict:
        """Coefficients of the regulariser for one update (logged)."""
        ent = linear_schedule(
            h["ent_coef"], h["ent_final_frac"], self.num_gradient_steps
        )
        return {"ent_coef": ent(train_state.step)}

    def regulariser(self, logits, entropy, minibatch, weight, coefs, extra):
        """-> (term added to the loss, its statistics). logits: the masked
        logits of the minibatch's decisions; entropy: their mean entropy."""
        return -(coefs["ent_coef"] * entropy), {}

    def after_update(self, params, extra, h):
        return extra

    def stop_epochs(self, h):
        """minibatch_epochs' early stop (stats of an epoch -> stop after
        it), or None: every epoch runs."""
        return None

    def update(self, train_state, extra, rollout: Rollout, rng, update_step, h):
        tr = rollout.tr
        _, last_value = self.network.apply(train_state.params, rollout.last_obs)
        advantages, targets, valid = gae(
            self.parallel, rollout, tr.aux["value"], last_value,
            h["gamma"], h["gae_lambda"],
        )
        coefs = self.regulariser_coefs(train_state, update_step, h)
        data = (tr.obs, tr.action_mask, tr.action, tr.aux, advantages, targets, valid)

        def minibatch_step(train_state, minibatch):
            return self.minibatch_step(train_state, minibatch, coefs, extra, h)

        train_state, stats = minibatch_epochs(
            train_state, data, self.decision_dims, self.config["num_epochs"],
            self.config["num_minibatches"], rng, minibatch_step, self.stop_epochs(h),
        )
        extra = self.after_update(train_state.params, extra, h)
        metrics = {**stats, **coefs, "ppo_sample_frac": valid.mean()}
        return train_state, extra, metrics

    def minibatch_step(self, train_state, minibatch, coefs, extra, h):
        obs, action_mask, action, aux, advantages, targets, valid = minibatch
        clip_eps, vf_clip = h["clip_eps"], self.config["vf_clip"]
        # Only decisions with a known outcome enter the loss.
        mask = valid.astype(jnp.float32)
        denom = jnp.maximum(mask.sum(), 1.0)

        def loss(params):
            logits, value = self.network.apply(params, obs)
            logits = jnp.where(action_mask, logits, -jnp.inf)
            pi = distrax.Categorical(logits=logits)
            log_prob = pi.log_prob(action)

            mean_adv = masked_mean(advantages, mask)
            std_adv = jnp.sqrt(masked_mean(jnp.square(advantages - mean_adv), mask))
            adv_n = (advantages - mean_adv) / (std_adv + 1e-8)

            logratio = jnp.where(valid, log_prob - aux["log_prob"], 0.0)
            ratio = jnp.exp(logratio)
            actor_raw = ratio * adv_n
            actor_clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_n
            actor_per_item = -jnp.minimum(actor_raw, actor_clipped)
            actor_loss = (actor_per_item * mask).sum() / denom
            entropy = (pi.entropy() * mask).sum() / denom

            # critic loss, clipped to keep the value near the rollout's
            old_value = aux["value"]
            value_clipped = old_value + jnp.clip(value - old_value, -vf_clip, vf_clip)
            value_err = jnp.maximum(
                jnp.square(value - targets), jnp.square(value_clipped - targets)
            )
            value_loss = 0.5 * (value_err * mask).sum() / denom

            reg, reg_stats = self.regulariser(
                logits, entropy, minibatch, mask, coefs, extra
            )
            total = actor_loss + h["vf_coef"] * value_loss + reg
            return total, {
                "total_loss": total,
                "value_loss": value_loss,
                "actor_loss": actor_loss,
                "entropy": entropy,
                "ratio_mean": masked_mean(ratio, mask),
                "ratio_min": jnp.where(valid, ratio, jnp.inf).min(),
                "ratio_max": jnp.where(valid, ratio, -jnp.inf).max(),
                "gae_mean": mean_adv,
                "gae_std": std_adv,
                "mean_target": masked_mean(targets, mask),
                "value_pred_mean": masked_mean(value, mask),
                "kl_backward": masked_mean((ratio - 1) - logratio, mask),
                "kl_forward": masked_mean(ratio * logratio - (ratio - 1), mask),
                "clip_frac": masked_mean(
                    (jnp.abs(ratio - 1) > clip_eps).astype(jnp.float32), mask
                ),
                **reg_stats,
            }

        (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(train_state.params)
        stats["grad_norm"] = pytree_norm(grads)
        return train_state.apply_gradients(grads=grads), stats

    def eval_act(self, params, obs, action_mask, rng):
        return sample_logits(self.network.apply(params, obs)[0], action_mask, rng)

    def eval_probs(self, params, obs, legal):
        logits = self.network.apply(params, obs)[0]
        return jax.nn.softmax(jnp.where(legal, logits, -jnp.inf), axis=-1)

    def checkpoints(self, params, extra):
        return {"policy": params}

