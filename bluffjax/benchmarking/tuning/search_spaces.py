"""Hyperparameter search spaces of the tuning protocol (see protocol.md).

Every tuned hyperparameter has a documented default and is drawn from powers
of 2 around it: value = transform(default, 2**k) with k uniform over the
listed exponents, independently per hyperparameter.
- "scale": default * 2**k
- "int_scale": int(default * 2**k)
- "one_minus": 1 - (1 - default) * 2**k (for discounts and trace decays)
A Param with listed=True is written as a one-element list (R-NaD's
entropy_schedule_size).
Settings in BASE are applied to every game's config for that method, so one
configuration means the same thing in every game; anything in neither keeps
the value in the game's config file (the environment, its kwargs, and
vf_clip, which is set per game from the spread of its returns).

Configuration 0 of every method is the default (every k = 0); configurations
1..NUM_CONFIGS-1 are drawn with numpy's default_rng(SAMPLE_SEED +
METHOD_INDEX[method]). `python -m bluffjax.benchmarking.tuning.search_spaces`
writes them to configs.json.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

NUM_CONFIGS = 32
SAMPLE_SEED = 20261211
# Training scripts derive their seeds as jax.random.split(PRNGKey(seed), num_seeds).
TUNING_SEED, TUNING_NUM_SEEDS = 1000, 3
# Fixed per method, so adding a method later leaves the others' samples unchanged.
METHOD_INDEX = {"ppo": 0, "pqn": 1, "mmd": 2, "ppo_nfsp": 3, "pqn_nfsp": 4, "rnad": 5}
NUM_TIMESTEPS = 1e9
# PPO's default shape (COMMON_BASE and COMMON_PG: 1024 envs x 64 steps, 4 epochs
# x 4 minibatches), which the frozen PPO configuration keeps: 15258 updates of
# 65536 transitions, 16 gradient steps each.
RNAD_UPDATE_STEPS = int(NUM_TIMESTEPS // (1024 * 64)) * 4 * 4  # 244128
RNAD_TRANSITIONS_PER_STEP = 1024 * 64 // (4 * 4)  # 4096


@dataclass(frozen=True)
class Param:
    default: float
    kind: str  # "scale", "int_scale" or "one_minus"
    exponents: tuple[int, ...]
    cap: float | None = None  # upper bound applied after the transform
    listed: bool = False

    def value(self, k: int) -> float | int:
        factor = 2.0**k
        if self.kind == "scale":
            v = self.default * factor
        elif self.kind == "int_scale":
            v = int(round(self.default * factor))
        elif self.kind == "one_minus":
            v = 1.0 - (1.0 - self.default) * factor
        else:
            raise ValueError(self.kind)
        if self.cap is not None:
            v = min(v, self.cap)
        return [v] if self.listed else v


# exact_eval_interval: evaluation only (its own random stream); every 10 updates
# would be ~80% of a Leduc run, every 100 gives ~150 points of a 1e9-step curve.
COMMON_BASE = {
    "num_timesteps": NUM_TIMESTEPS,
    "num_envs": 1024,
    "lr_final_frac": 0.0,
    "exact_eval_interval": 100,
}

BASE: dict[str, dict] = {
    "ppo": {**COMMON_BASE, "ent_final_frac": 1.0},
    "mmd": {**COMMON_BASE, "mmd_schedule": "sqrt", "magnet": "uniform"},
    "pqn": {**COMMON_BASE, "optimizer": "adam", "start_e": 1.0},
    # NFSP keeps its Leduc-tuned schedules (lr_final_frac, sl_lr_final_frac,
    # optimizer) and gamma 1.0 (undiscounted, as in the NFSP paper), so neither
    # COMMON_BASE's lr_final_frac nor a discount is applied.
    "ppo_nfsp": {"num_timesteps": NUM_TIMESTEPS, "num_envs": 1024, "exact_eval_interval": 100},
    "pqn_nfsp": {"num_timesteps": NUM_TIMESTEPS, "num_envs": 1024, "exact_eval_interval": 100},
    # R-NaD takes one gradient step per learner step and is matched to PPO on
    # both totals: RNAD_UPDATE_STEPS learner steps (PPO's gradient steps) of
    # RNAD_TRANSITIONS_PER_STEP transitions (every game's config splits them
    # into num_envs x num_steps_per_env_per_update) are PPO's env steps.
    # Evaluation every RNAD_UPDATE_STEPS / 96 learner steps.
    "rnad": {
        "num_update_steps": RNAD_UPDATE_STEPS,
        "eval_interval": RNAD_UPDATE_STEPS // 96,
        "exact_eval_interval": RNAD_UPDATE_STEPS // 96,
    },
}

COMMON_PG = {
    "lr": Param(2.5e-4, "scale", (-2, -1, 0, 1, 2)),
    "num_epochs": Param(4, "int_scale", (-1, 0, 1)),
    "num_minibatches": Param(4, "int_scale", (-1, 0, 1, 2)),
    "num_steps_per_env_per_update": Param(64, "int_scale", (-1, 0, 1)),
    "gamma": Param(0.99, "one_minus", (-2, -1, 0, 1, 2)),
    "gae_lambda": Param(0.95, "one_minus", (-2, -1, 0, 1, 2)),
    "clip_eps": Param(0.2, "scale", (-1, 0, 1)),
    "vf_coef": Param(1.0, "scale", (-1, 0, 1)),
    "max_grad_norm": Param(0.5, "scale", (-1, 0, 1, 2)),
    "fc_dim_size": Param(128, "int_scale", (-1, 0, 1)),
}

SPACES: dict[str, dict[str, Param]] = {
    "ppo": {
        **COMMON_PG,
        "ent_coef": Param(0.02, "scale", (-3, -2, -1, 0, 1, 2, 3, 4)),
    },
    "mmd": {
        **COMMON_PG,
        "mmd_temp": Param(0.05, "scale", (-3, -2, -1, 0, 1, 2, 3)),
        "mmd_prox_coef": Param(0.05, "scale", (-3, -2, -1, 0, 1, 2, 3)),
    },
    "pqn": {
        "lr": Param(2.5e-4, "scale", (-2, -1, 0, 1, 2)),
        "num_epochs": Param(4, "int_scale", (-1, 0, 1)),
        "num_minibatches": Param(4, "int_scale", (-1, 0, 1, 2, 3)),
        "num_steps_per_env_per_update": Param(64, "int_scale", (-1, 0, 1)),
        "gamma": Param(0.99, "one_minus", (-2, -1, 0, 1, 2)),
        "q_lambda": Param(0.9, "one_minus", (-2, -1, 0, 1, 2)),
        "exploration_fraction": Param(0.1, "scale", (-2, -1, 0, 1, 2, 3), cap=1.0),
        "end_e": Param(0.005, "scale", (-2, -1, 0, 1, 2)),
        "max_grad_norm": Param(0.5, "scale", (-1, 0, 1, 2, 3, 4)),
        "fc_dim_size": Param(128, "int_scale", (-1, 0, 1)),
    },
    # NFSP: the best response's hyperparameters around the Leduc defaults, and
    # the NFSP ones (mixing, reservoir, SL) shared by both variants.
    "ppo_nfsp": {
        "lr": Param(1e-3, "scale", (-2, -1, 0, 1, 2)),
        "num_epochs": Param(8, "int_scale", (-1, 0, 1)),
        "num_minibatches": Param(4, "int_scale", (-1, 0, 1, 2)),
        "num_steps_per_env_per_update": Param(64, "int_scale", (-1, 0, 1)),
        "gae_lambda": Param(0.95, "one_minus", (-2, -1, 0, 1, 2)),
        "clip_eps": Param(0.2, "scale", (-1, 0, 1)),
        "vf_coef": Param(1.0, "scale", (-1, 0, 1)),
        "max_grad_norm": Param(0.5, "scale", (-1, 0, 1, 2)),
        "target_kl": Param(0.015, "scale", (-1, 0, 1, 2)),
        "ent_coef": Param(0.1, "scale", (-3, -2, -1, 0, 1)),
        "fc_dim_size": Param(128, "int_scale", (-1, 0, 1)),
        "anticipatory_eta": Param(0.1, "scale", (-2, -1, 0, 1, 2)),
        "sl_lr": Param(3e-4, "scale", (-2, -1, 0, 1, 2)),
        "sl_num_steps_per_update": Param(512, "int_scale", (-1, 0, 1)),
        "sl_reservoir_capacity": Param(1_000_000, "int_scale", (-1, 0, 1)),
        "sl_target_temperature": Param(0.1, "scale", (-2, -1, 0, 1, 2, 3)),
    },
    "pqn_nfsp": {
        "lr": Param(2.5e-4, "scale", (-2, -1, 0, 1, 2)),
        "num_epochs": Param(4, "int_scale", (-1, 0, 1)),
        "num_minibatches": Param(32, "int_scale", (-2, -1, 0, 1)),
        "num_steps_per_env_per_update": Param(64, "int_scale", (-1, 0, 1)),
        "q_lambda": Param(0.65, "one_minus", (-2, -1, 0, 1)),
        "start_e": Param(0.06, "scale", (-2, -1, 0, 1, 2)),
        "exploration_fraction": Param(1.0, "scale", (-3, -2, -1, 0)),
        "max_grad_norm": Param(10.0, "scale", (-2, -1, 0, 1)),
        "fc_dim_size": Param(128, "int_scale", (-1, 0, 1)),
        "anticipatory_eta": Param(0.1, "scale", (-2, -1, 0, 1, 2)),
        "sl_lr": Param(3e-4, "scale", (-2, -1, 0, 1, 2)),
        "sl_num_steps_per_update": Param(512, "int_scale", (-1, 0, 1)),
        "sl_reservoir_capacity": Param(2_000_000, "int_scale", (-1, 0, 1)),
    },
    # R-NaD around OpenSpiel's RNaDConfig defaults; the batch is not tuned
    # (BASE).
    "rnad": {
        "learning_rate": Param(5e-5, "scale", (-2, -1, 0, 1, 2)),
        "eta_reward_transform": Param(0.2, "scale", (-3, -2, -1, 0, 1)),
        "entropy_schedule_size": Param(20000, "int_scale", (-3, -2, -1, 0, 1), listed=True),
        "target_network_avg": Param(0.001, "scale", (-2, -1, 0, 1, 2)),
        "nerd_beta": Param(2.0, "scale", (-1, 0, 1)),
        "c_vtrace": Param(1.0, "scale", (-1, 0)),
    },
}


def sample_configs(method: str) -> list[dict]:
    """NUM_CONFIGS configurations of `method`: BASE plus the sampled values."""
    space = SPACES[method]
    rng = np.random.default_rng(SAMPLE_SEED + METHOD_INDEX[method])
    configs = []
    for i in range(NUM_CONFIGS):
        point = {**BASE[method], "seed": TUNING_SEED, "num_seeds": TUNING_NUM_SEEDS}
        for name, param in space.items():
            k = 0 if i == 0 else int(rng.choice(param.exponents))
            point[name] = param.value(k)
        configs.append(point)
    return configs


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "configs.json")
    with open(out, "w") as f:
        json.dump({m: sample_configs(m) for m in sorted(SPACES)}, f, indent=1)
    print(f"wrote {out}")
