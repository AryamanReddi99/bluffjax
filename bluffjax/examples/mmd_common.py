"""
Self-play magnetic mirror descent (MMD; Sokota et al. 2023, "A Unified
Approach to Reinforcement Learning, Quantal Response Equilibria, and
Two-Player Zero-Sum Games", ICLR) for any game, as a modification of
ppo_common.PPO (rollouts, GAE, epochs, minibatches, clipped surrogate,
clipped value loss and learning-rate schedule unchanged; selfplay_common.py
does the rest).

Tabular MMD with the negative-entropy mirror map (the paper's eq. 10) is, at
every decision state s,

    pi_{t+1}(s) = argmax_pi  <q_t(s), pi> - alpha KL(pi, rho(s)) - (1/eta) KL(pi, pi_t(s)),

rho the magnet, alpha the temperature, eta the stepsize. The deep form (the
paper's Appendix J and L: RLlib's PPO with its adaptive forward KL replaced
by a constant reverse KL, a uniform magnet through the entropy bonus, and
both coefficients annealed) minimises, on every minibatch,

    L(theta) = L_clip(theta) + vf_coef L_V(theta)
               + alpha_t KL(pi_theta || rho) + beta_t KL(pi_theta || pi_old),

pi_old the rollout policy and beta = 1/eta. Both KLs have the new policy
first and are exact over the legal actions at every sampled decision state,
sum_a pi_theta(a|s) (log pi_theta(a|s) - log q(a|s)), averaged over the
decisions with a known outcome.

- mmd_temp: alpha; mmd_prox_coef: beta. PPO's ratio clip (clip_eps) is kept,
  as in RLlib's PPO which the paper modified.
- mmd_schedule: constant, or sqrt: alpha_t = mmd_temp sqrt(num_update_steps
  / (u + 1)) in update u and beta_t = mmd_prox_coef times the same factor,
  i.e. c sqrt(T / t) with t the env steps so far and T the run's, both
  reaching their config values at the end of the run. The paper (Appendix
  J) gives eta_t and alpha_t this form (0.05 sqrt(10M / t) over 10M steps)
  for RLlib's KL coefficient and entropy coefficient; scaling both
  coefficients alike is that reading (and IIG-RL-Benchmark's, whose MMD
  computes this factor but never applies it). Reading the KL coefficient as
  1 / eta_t instead would make it grow over the run.
- magnet:
  - uniform: rho uniform over the legal actions, KL(pi || rho) = log |A(s)| -
    H(pi(s)): an entropy bonus alpha_t, the paper's deep RL setting.
  - moving: rho is the network at magnet parameters phi, phi_0 = theta_0,
    moved toward the policy after every update (after its epochs): phi <- phi
    + magnet_lr (theta - phi). The paper's moving magnet (Appendix H.5) is
    geometric in policy space, rho_{t+1} proportional to rho_t^(1 - g)
    pi_{t+1}^g; the parameter-space average is its function-approximation
    form. With the exact evaluation the magnet's exploitability is logged
    as magnet_exploitability.

Logged per update: mmd_temp and mmd_prox_coef (alpha_t, beta_t),
kl_to_magnet, kl_prox, entropy, and magnet_dist (||theta - phi|| after the
update's magnet step, moving magnet).

Checkpoints: policy_{i}.msgpack (the actor-critic, as ppo_common's) and, with
the moving magnet, magnet_{i}.msgpack (the same network at phi).
"""

import jax
import jax.numpy as jnp

from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.selfplay_common import masked_mean
from bluffjax.utils.jax_utils import pytree_norm

MAGNETS = ("uniform", "moving")
SCHEDULES = ("constant", "sqrt")


def masked_log_softmax(logits, mask):
    """log pi over the actions, 0 (not -inf) at the illegal ones so that
    products with their zero probabilities stay finite in the gradient."""
    return jnp.where(mask, jax.nn.log_softmax(jnp.where(mask, logits, -jnp.inf)), 0.0)


class MMD(PPO):
    SWEEPABLE = (
        "lr",
        "lr_final_frac",
        "gamma",
        "gae_lambda",
        "clip_eps",
        "vf_coef",
        "max_grad_norm",
        "mmd_temp",
        "mmd_prox_coef",
        "magnet_lr",
    )

    def __init__(self, config: dict, env) -> None:
        super().__init__(config, env)
        if config["magnet"] not in MAGNETS:
            raise ValueError(f"magnet must be one of {MAGNETS}, got {config['magnet']!r}")
        if config["mmd_schedule"] not in SCHEDULES:
            raise ValueError(
                f"mmd_schedule must be one of {SCHEDULES}, got {config['mmd_schedule']!r}"
            )
        self.moving = config["magnet"] == "moving"

    def init_extra(self, params, obs, rng, h):
        return params if self.moving else ()

    def act(self, params, obs, action_mask, keys, update_step, h):
        action, aux, probs = super().act(params, obs, action_mask, keys, update_step, h)
        logits, _ = self.network.apply(params, obs)
        aux["log_probs"] = masked_log_softmax(logits, action_mask)  # pi_old
        return action, aux, probs

    def regulariser_coefs(self, train_state, update_step, h):
        scale = 1.0
        if self.config["mmd_schedule"] == "sqrt":
            scale = jnp.sqrt(self.config["num_update_steps"] / (update_step + 1.0))
        return {
            "mmd_temp": h["mmd_temp"] * scale,
            "mmd_prox_coef": h["mmd_prox_coef"] * scale,
        }

    def regulariser(self, logits, entropy, minibatch, weight, coefs, extra):
        obs, action_mask, _, aux, _, _, _ = minibatch
        if self.moving:  # the magnet's log-probabilities (constants)
            lp_magnet = masked_log_softmax(
                self.network.apply(extra, obs)[0], action_mask
            )
        else:
            lp_magnet = jnp.where(
                action_mask, -jnp.log(action_mask.sum(-1, keepdims=True)), 0.0
            )
        lp = masked_log_softmax(logits, action_mask)
        p = jnp.where(action_mask, jnp.exp(lp), 0.0)
        kl_magnet = masked_mean((p * (lp - lp_magnet)).sum(-1), weight)
        kl_prox = masked_mean((p * (lp - aux["log_probs"])).sum(-1), weight)
        term = coefs["mmd_temp"] * kl_magnet + coefs["mmd_prox_coef"] * kl_prox
        return term, {"kl_to_magnet": kl_magnet, "kl_prox": kl_prox}

    def after_update(self, params, extra, h):
        if not self.moving:
            return extra
        return jax.tree_util.tree_map(
            lambda m, p: m + h["magnet_lr"] * (p - m), extra, params
        )

    def update(self, train_state, extra, rollout, rng, update_step, h):
        train_state, extra, metrics = super().update(
            train_state, extra, rollout, rng, update_step, h
        )
        if self.moving:
            metrics["magnet_dist"] = pytree_norm(
                jax.tree_util.tree_map(lambda p, m: p - m, train_state.params, extra)
            )
        return train_state, extra, metrics

    def exact_extra(self, params, extra):
        return {"magnet_": (self.eval_probs, extra)} if self.moving else {}

    def checkpoints(self, params, extra):
        nets = {"policy": params}
        if self.moving:
            nets["magnet"] = extra
        return nets
