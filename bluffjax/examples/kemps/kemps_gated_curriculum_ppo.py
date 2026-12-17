"""
The Kemps curriculum as one self-play PPO run of one seed (ppo_common.PPO on
selfplay_common.kemps_game; every seat the same network). The run goes
through the stages of config_gated_curriculum.yaml in order, each a rung of
the one env chosen by its env_kwargs (solo, pair, the full game), and moves
on from a stage when the share of hands won in its training rollouts
(game/win_rate) has been at least the stage's gate for gate_updates updates
in a row. The last stage has no gate and takes what is left of the budget
(num_timesteps, counted over all stages). A seed that never passes a gate
stays in that stage until the budget is spent.

The network, the optimizer's state and the count of gradient steps go on from
one stage to the next: the observation and action sizes are the same at
every rung, and the schedules (lr, ent_coef) run over the gradient steps of
the whole budget. A stage's `config` replaces settings of the run for that
stage (env_kwargs, vf_clip, ent_coef, ...).

Run directory {save_dir}/{job_type}_{timestamp}/: config.yaml; results.jsonl,
the metrics of every update (selfplay_common.log_update) with
curriculum/stage, the stage's position; stages.json, for every stage reached
its name, whether its gate was passed, and the env steps when it ended;
{position}_{name}/ per stage reached, a run directory of the stage's own
config with the network at the end of the stage (full/policy_0.msgpack), as
kemps_curriculum_eval.py reads them; and final/, a run directory of the last
stage's config (the full game) with the network at the end of the run,
whatever stage the seed reached: the run's result, read as a PPO run by the
head to head (a variant of PPO in its manifest) and the exploiter.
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


class Learner(NamedTuple):
    """What goes on from one stage to the next."""

    params: Any
    opt_state: Any
    step: IntArray  # gradient steps so far


def stage_config(config: dict, stage: dict) -> dict:
    """The run's config with the stage's settings in place."""
    merged = OmegaConf.merge(OmegaConf.create(config), OmegaConf.create(stage["config"]))
    return OmegaConf.to_container(merged)


def make_stage(config: dict, gate: float | None, logs: Logs) -> Callable:
    """run_stage(rng, learner, update_step) -> (learner, update_step, passed)
    for the stage with config `config`: updates from update number
    update_step (counted over all stages) until the gate is passed or the
    budget is spent. learner: the Learner to go on from, or None for a new
    network."""
    game = kemps_game(config)
    start = make_start(config, game, PPO(config, game.env), logs)
    num_updates, gate_updates = config["num_update_steps"], config["gate_updates"]

    def run_stage(
        rng: PRNGKeyArray, learner: Learner | None, update_step: IntArray
    ) -> tuple[Learner, IntArray, BoolArray]:
        rs, update = start(rng, 0, {}, None)
        if learner is not None:
            rs = rs._replace(train_state=rs.train_state.replace(**learner._asdict()))
        rs = rs._replace(update_step=update_step)

        def unfinished(carry: tuple) -> BoolArray:
            rs, streak = carry
            return (rs.update_step < num_updates) & (streak < gate_updates)

        def one_update(carry: tuple) -> tuple:
            rs, streak = carry
            rs, metrics = update(rs)
            if gate is None:
                return rs, streak
            return rs, jnp.where(metrics["game/win_rate"] >= gate, streak + 1, 0)

        rs, streak = lax.while_loop(unfinished, one_update, (rs, jnp.array(0, jnp.int32)))
        ts = rs.train_state
        return Learner(ts.params, ts.opt_state, ts.step), rs.update_step, streak >= gate_updates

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
    learner, update_step = None, jnp.array(0, jnp.int32)
    reached = []
    start_time = time.time()
    for position, (stage, rng) in enumerate(zip(stages, rngs), start=1):
        this_config = stage_config(config, stage)
        logs = Logs()
        logs.results = results
        logs.instances = [{"hp/seed": config["seed"], "curriculum/stage": position}]
        run_stage = jax.jit(make_stage(this_config, stage["gate"], logs))
        learner, update_step, passed = jax.block_until_ready(run_stage(rng, learner, update_step))
        jax.effects_barrier()  # every logging callback has run
        env_steps = env_steps_after(int(update_step) - 1, config)
        last = stage["gate"] is None
        reached.append({"name": stage["name"], "passed": bool(passed) or last, "env_steps": env_steps})
        print(
            f"Stage {position} ({stage['name']}) "
            + ("ended" if last else "passed its gate" if passed else "did not pass its gate")
            + f" after {env_steps} env steps of the run, {time.time() - start_time:.1f} s",
            flush=True,
        )
        stage_dir = os.path.join(run_dir, f"{position}_{stage['name']}")
        os.makedirs(stage_dir)
        OmegaConf.save(OmegaConf.create(this_config), os.path.join(stage_dir, "config.yaml"))
        with open(os.path.join(stage_dir, "sweep.json"), "w") as f:
            json.dump(logs.instances, f, indent=1)
        save_params(stage_dir, "full", "policy", learner.params, 0)
        with open(os.path.join(run_dir, "stages.json"), "w") as f:
            json.dump(reached, f, indent=1)
        if not (passed or last):
            break
    final_dir = os.path.join(run_dir, "final")
    os.makedirs(final_dir)
    final_config = OmegaConf.create(stage_config(config, stages[-1]))
    OmegaConf.save(final_config, os.path.join(final_dir, "config.yaml"))
    save_params(final_dir, "full", "policy", learner.params, 0)
    wandb_run.finish()
    print("Finished.")
    return run_dir


@hydra.main(version_base=None, config_path="./", config_name="config_gated_curriculum")
def main(config) -> None:
    train(OmegaConf.to_container(config, resolve=True))


if __name__ == "__main__":
    register_resolvers()
    main()
