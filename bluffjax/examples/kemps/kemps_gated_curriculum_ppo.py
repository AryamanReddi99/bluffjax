"""
The Kemps curriculum as one self-play PPO run of one seed (ppo_common.PPO on
selfplay_common.kemps_game; every seat the same network). The run goes
through the stages of config_gated_curriculum.yaml in order, each a rung of
the one env chosen by its env_kwargs (solo, pair, the full game), and moves
on from a stage when the share of hands won in its training rollouts
(game/win_rate) has been at least the stage's gate for gate_updates updates
in a row. The last stage has no gate and takes what is left of the budget
(num_timesteps, counted over all stages).

A stage that has not passed its gate after retry_after env steps starts
again: with the network it was entered with (a new network in the first
stage) and a new random stream. The env steps of every attempt count towards
the budget, and a seed that never passes a gate spends the whole budget on
that stage.

The network goes on from one stage to the next (the observation and action
sizes are the same at every rung). The optimizer's state and its count of
gradient steps go on through every stage and attempt, so the schedules (lr,
ent_coef) run over the gradient steps of the whole budget. A stage's
`config` replaces settings of the run for that stage (env_kwargs, vf_clip,
ent_coef, ...).

Run directory {save_dir}/{job_type}_{timestamp}/: config.yaml; results.jsonl,
the metrics of every update (selfplay_common.log_update) with
curriculum/stage, the stage's position, and curriculum/attempt, counted from
1; stages.json, for every stage reached its name, its attempts, whether its
gate was passed, and the env steps when it ended; and
{position}_{name}/ per stage reached, a run directory of the stage's own
config with the network at the end of the stage (full/policy_0.msgpack), as
kemps_curriculum_eval.py and the head to head read them.
"""

import json
import os
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import hydra
import jax
import jax.numpy as jnp
import wandb
from jax import lax
from omegaconf import OmegaConf

from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.run_utils import ResultsLog, env_steps_after, make_run_dir, save_params
from bluffjax.examples.selfplay_common import Logs, kemps_game, make_start, prepare_config
from bluffjax.utils.paths import REPO_ROOT, register_resolvers
from bluffjax.utils.typing import BoolArray, IntArray, PRNGKeyArray


class Optimizer(NamedTuple):
    """What goes on through every stage and attempt besides the network."""

    opt_state: Any
    step: IntArray  # gradient steps so far


def stage_config(config: dict, stage: dict) -> dict:
    """The run's config with the stage's settings in place."""
    merged = OmegaConf.merge(OmegaConf.create(config), OmegaConf.create(stage["config"]))
    return OmegaConf.to_container(merged)


def make_stage(config: dict, stage: dict, logs: Logs) -> Callable:
    """run_stage(rng, params, optimizer, update_step) -> (params, optimizer,
    update_step, passed): one attempt at `stage`, whose config is `config`.
    Updates from update number update_step (counted over the whole run) until
    the gate is passed, the attempt has taken the stage's retry_after env
    steps, or the budget is spent. params: the network to start from, or
    None for a new one; optimizer: the Optimizer to go on from, or None at
    the start of the run."""
    game = kemps_game(config)
    start = make_start(config, game, PPO(config, game.env), logs)
    gate, gate_updates = stage["gate"], config["gate_updates"]
    num_updates = config["num_update_steps"]
    steps_per_update = config["num_envs"] * config["num_steps_per_env_per_update"]
    attempt_updates = num_updates if gate is None else stage["retry_after"] // steps_per_update

    def run_stage(
        rng: PRNGKeyArray, params: Any, optimizer: Optimizer | None, update_step: IntArray
    ) -> tuple[Any, Optimizer, IntArray, BoolArray]:
        rs, update = start(rng, 0, {}, None)
        ts = rs.train_state
        if params is not None:
            ts = ts.replace(params=params)
        if optimizer is not None:
            ts = ts.replace(**optimizer._asdict())
        rs = rs._replace(train_state=ts, update_step=update_step)
        stop = jnp.minimum(num_updates, update_step + attempt_updates)

        def unfinished(carry: tuple) -> BoolArray:
            rs, streak = carry
            return (rs.update_step < stop) & (streak < gate_updates)

        def one_update(carry: tuple) -> tuple:
            rs, streak = carry
            rs, metrics = update(rs)
            if gate is None:
                return rs, streak
            return rs, jnp.where(metrics["game/win_rate"] >= gate, streak + 1, 0)

        rs, streak = lax.while_loop(unfinished, one_update, (rs, jnp.array(0, jnp.int32)))
        ts = rs.train_state
        return ts.params, Optimizer(ts.opt_state, ts.step), rs.update_step, streak >= gate_updates

    return run_stage


def train(config: dict) -> str:
    """Trains one seed through the stages and returns the run directory."""
    config = prepare_config(config)
    run_dir = make_run_dir(config)
    wandb_run = wandb.init(
        project=config["project"],
        job_type=f"{config['job_type']}_{config['env_name']}",
        name=str(config["seed"]),
        config=config,
        mode=None if config["wandb"] else "disabled",
        dir=str(REPO_ROOT),
    )
    results = ResultsLog(run_dir, [wandb_run])
    print(f"Run directory: {run_dir}; seed {config['seed']}", flush=True)

    stages = config["stages"]
    rngs = jax.random.split(jax.random.PRNGKey(config["seed"]), len(stages))
    params, optimizer, update_step = None, None, jnp.array(0, jnp.int32)
    reached = []
    start_time = time.time()
    for position, (stage, rng) in enumerate(zip(stages, rngs), start=1):
        this_config = stage_config(config, stage)
        logs = Logs()
        logs.results = results
        run_stage = jax.jit(make_stage(this_config, stage, logs))
        last = stage["gate"] is None
        entered_with, attempt, passed = params, 0, False
        while not passed and int(update_step) < config["num_update_steps"]:
            attempt += 1
            logs.instances = [
                {"hp/seed": config["seed"], "curriculum/stage": position, "curriculum/attempt": attempt}
            ]
            params, optimizer, update_step, passed = jax.block_until_ready(
                run_stage(jax.random.fold_in(rng, attempt), entered_with, optimizer, update_step)
            )
            jax.effects_barrier()  # every logging callback has run
        env_steps = env_steps_after(int(update_step) - 1, config)
        passed = bool(passed) or last
        reached.append(
            {"name": stage["name"], "attempts": attempt, "passed": passed, "env_steps": env_steps}
        )
        print(
            f"Stage {position} ({stage['name']}) "
            + ("ended" if last else "passed its gate" if passed else "did not pass its gate")
            + f" after {env_steps} env steps of the run, attempt {attempt}, {time.time() - start_time:.1f} s",
            flush=True,
        )
        stage_dir = os.path.join(run_dir, f"{position}_{stage['name']}")
        os.makedirs(stage_dir)
        OmegaConf.save(OmegaConf.create(this_config), os.path.join(stage_dir, "config.yaml"))
        with open(os.path.join(stage_dir, "sweep.json"), "w") as f:
            json.dump(logs.instances, f, indent=1)
        save_params(stage_dir, "full", "policy", params, 0)
        with open(os.path.join(run_dir, "stages.json"), "w") as f:
            json.dump(reached, f, indent=1)
        if not passed:
            break
    wandb_run.finish()
    print("Finished.")
    return run_dir


@hydra.main(version_base=None, config_path="./", config_name="config_gated_curriculum")
def main(config) -> None:
    train(OmegaConf.to_container(config, resolve=True))


if __name__ == "__main__":
    register_resolvers()
    main()
