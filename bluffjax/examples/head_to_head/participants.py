"""
Participants of the head-to-head evaluation (evaluate.py): one adapter per
method turns a checkpoint of a training run into a Policy, so that a new
checkpoint layout or network of a method changes only its adapter.

    policy = METHODS[name].load(run_dir, config, env, stage, seed_index)
    policy = heuristic(env_id, env); policy = RANDOM

run_dir is a run directory ({save_dir}/{job_type}_{timestamp}/, run_utils),
config its config.yaml (resolved, a dict), env the game the run trained on
(env_id its bluffjax.make id),
stage "half" or "full" and seed_index the vmapped seed i of the run's
{stage}/{name}_{i}.msgpack. Networks are rebuilt as the training script
documents them, from the run's config, and loaded strictly
(run_utils.load_params: every key, shape and dtype must match).

Policy(kind, act, probs, params):
    act(params, obs, mask, key) -> action (int32): one decision of one
        player, obs (obs_dim,) its observation and mask (num_actions,) its
        legal actions (unbatched; vmap for more), played as the method's own
        evaluation plays it.
    probs(params, obs, legal) -> the action probabilities of act, for any
        batch shape (the exact evaluation, exact.py); None when act has no
        closed form (Heuristic: exact.policy_table estimates them by
        sampling act).
    kind: hashable; policies of one kind share act and probs and have
        params of the same tree and shapes, so their params are stacked and
        play in one branch of the compiled rollout (evaluate.Bank).
    params: the checkpoint's pytree (() for Heuristic and Random).

Methods (METHODS, in the order of the tables):
    PPO-NFSP  NFSP's average policy avg_policy_{i} (*_ppo_nfsp.py), an
              ActorCriticDiscreteMLP; softmax of the logits over the legal
              actions
    PQN-NFSP  avg_policy_{i} (*_pqn_nfsp.py), an ActorDiscreteMLP; the same
              (both wrapped in the scripts' chip_scaled in 5-Card Draw and
              No-Limit Hold'em)
    PPO       policy_{i} (ppo_common.PPO): PPO.eval_act, softmax sampling
    PQN       q_network_{i} (pqn_common.PQN): PQN.eval_act, greedy over the
              legal actions (ties to the first), as its evaluation plays
    MMD       policy_{i} (mmd_common.MMD): the actor-critic, as PPO
    R-NaD     policy_{i} (rnad_common.py: params_target), an RNaDNetwork;
              softmax of the policy logits over the legal actions
Fixed participants:
    Heuristic the game's scripted agent (heuristic(): bluffjax.agents,
              deterministic where it is)
    Random    uniform over the legal actions
"""

from typing import Any, Callable, Hashable, NamedTuple

import jax
import jax.numpy as jnp

from bluffjax.examples.mmd_common import MMD
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.rnad_common import RNaDNetwork
from bluffjax.examples.run_utils import checkpoint_path, load_params
from bluffjax.networks.mlp import ActorCriticDiscreteMLP, ActorDiscreteMLP
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray


class Policy(NamedTuple):
    kind: Hashable
    act: Callable[[Any, FloatArray, BoolArray, PRNGKeyArray], IntArray]
    probs: Callable[[Any, FloatArray, BoolArray], FloatArray] | None
    params: Any


class Method(NamedTuple):
    job: str  # job_type suffix of the method's runs ({game}_{job})
    load: Callable[[str, dict, Any, str, int], Policy]


def one_observation(env) -> FloatArray:
    """One player's observation, the input of every network."""
    _, obs = env.reset(jax.random.PRNGKey(0))
    return obs[0] if obs.ndim > 1 else obs


def num_actions(env) -> int:
    state, _ = env.reset(jax.random.PRNGKey(0))
    return int(env.get_avail_actions(state).shape[-1])


def _load(network, run_dir: str, stage: str, name: str, seed_index: int, env):
    template = network.init(jax.random.PRNGKey(0), one_observation(env))
    return load_params(checkpoint_path(run_dir, stage, name, seed_index), template)


def _sample(logits: FloatArray, mask: BoolArray, key: PRNGKeyArray) -> IntArray:
    return jax.random.categorical(key, jnp.where(mask, logits, -jnp.inf)).astype(jnp.int32)


def _softmax(logits: FloatArray, legal: BoolArray) -> FloatArray:
    return jax.nn.softmax(jnp.where(legal, logits, -jnp.inf), axis=-1)


def logits_policy(network, logits_of: Callable, params) -> Policy:
    """Sampling from the softmax over the legal actions of
    logits_of(network.apply(params, obs))."""

    def act(params, obs, mask, key):
        return _sample(logits_of(network.apply(params, obs)), mask, key)

    def probs(params, obs, legal):
        return _softmax(logits_of(network.apply(params, obs)), legal)

    return Policy(("logits", network, logits_of), act, probs, params)


def _first(out):
    return out[0]


def _identity(out):
    return out


# =============================================================================
# NFSP: the average policy
# =============================================================================


def _nfsp_network(cls, config: dict, env):
    network = cls(action_dim=num_actions(env), hidden_dim=config["fc_dim_size"])
    if config["env_name"] == "five_card_draw":
        from bluffjax.examples.five_card_draw.five_card_draw_ppo_nfsp import chip_scaled

        return chip_scaled(network, env)
    if config["env_name"] == "hunl":
        from bluffjax.examples.HUNL.hunl_ppo_nfsp import chip_scaled

        return chip_scaled(network, env)
    return network


def load_ppo_nfsp(run_dir, config, env, stage, seed_index) -> Policy:
    network = _nfsp_network(ActorCriticDiscreteMLP, config, env)
    params = _load(network, run_dir, stage, "avg_policy", seed_index, env)
    return logits_policy(network, _first, params)


def load_pqn_nfsp(run_dir, config, env, stage, seed_index) -> Policy:
    network = _nfsp_network(ActorDiscreteMLP, config, env)
    params = _load(network, run_dir, stage, "avg_policy", seed_index, env)
    return logits_policy(network, _identity, params)


# =============================================================================
# Self-play PPO, PQN, MMD (selfplay_common.Algorithm)
# =============================================================================


def _algorithm_loader(cls, name: str):
    """Loader of checkpoint `name` of a selfplay_common.Algorithm: its
    network, played by its eval_act / eval_probs (the policy of its own
    evaluation, a function of the network alone)."""

    def load(run_dir, config, env, stage, seed_index) -> Policy:
        algo = cls(config, env)
        params = _load(algo.network, run_dir, stage, name, seed_index, env)
        # the class's functions (MMD's are PPO's) and the network make the kind
        return Policy(
            ("algorithm", cls.eval_act, cls.eval_probs, algo.network),
            lambda p, obs, mask, key: algo.eval_act(p, obs, mask, key).astype(jnp.int32),
            algo.eval_probs,
            params,
        )

    return load


# =============================================================================
# R-NaD: params_target
# =============================================================================


def load_rnad(run_dir, config, env, stage, seed_index) -> Policy:
    network = RNaDNetwork(
        num_actions=num_actions(env), hidden_sizes=tuple(config["policy_network_layers"])
    )
    params = _load(network, run_dir, stage, "policy", seed_index, env)
    return logits_policy(network, _first, params)


METHODS: dict[str, Method] = {
    "PPO-NFSP": Method("ppo_nfsp", load_ppo_nfsp),
    "PQN-NFSP": Method("pqn_nfsp", load_pqn_nfsp),
    "PPO": Method("ppo", _algorithm_loader(PPO, "policy")),
    "PQN": Method("pqn", _algorithm_loader(PQN, "q_network")),
    "MMD": Method("mmd", _algorithm_loader(MMD, "policy")),
    "R-NaD": Method("rnad", load_rnad),
}


# =============================================================================
# Heuristic and Random
# =============================================================================


def _random_act(params, obs, mask, key):
    return jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf)).astype(jnp.int32)


def _uniform(params, obs, legal):
    legal = legal.astype(jnp.float32)
    return legal / legal.sum(-1, keepdims=True)


RANDOM = Policy("random", _random_act, _uniform, ())


def heuristic_agent(env_id: str, env) -> Callable:
    """The game's scripted agent, fn(rng, obs, avail) -> action:
    bluffjax.agents.heuristic_policy for the seven games ported from the
    demo; Bluff: bluff_heuristic.make_policy; Kemps: make_kemps_heuristic
    with keyed signals and no eavesdropping (an eavesdropper reads random
    signals as four of a kind and loses to Random, -0.72 per hand); Werewolf:
    make_team_policy of the informed village and the counter-claiming
    werewolves."""
    if env_id == "bluff":
        from bluffjax.agents.bluff_heuristic import make_policy

        return make_policy(env)
    if env_id == "kemps":
        from bluffjax.agents.kemps_heuristic import make_kemps_heuristic

        return make_kemps_heuristic(env, keyed=True, eavesdrop=False)
    if env_id == "werewolf":
        from bluffjax.agents import werewolf_heuristic as W

        return W.make_team_policy(
            W.make_informed_village(env), W.make_counter_claiming_werewolves(env)
        )
    from bluffjax.agents import heuristic_policy

    return heuristic_policy(env_id)


def heuristic(env_id: str, env) -> Policy:
    """The Heuristic of the game with bluffjax.make id env_id."""
    agent = heuristic_agent(env_id, env)

    def act(params, obs, mask, key):
        return agent(key, obs, mask).astype(jnp.int32)

    return Policy("heuristic", act, None, ())
