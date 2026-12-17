"""The gated Kemps curriculum (examples/kemps/kemps_gated_curriculum_ppo.py):
a run moves from stage to stage when a gate is passed, stays in a stage whose
gate it does not pass, carries the learner and the schedules over, and
leaves its last network as a PPO run of the full game (final/)."""

import json
import os

import numpy as np
from omegaconf import OmegaConf

from bluffjax.environments.kemps import Kemps
from bluffjax.examples.head_to_head.participants import METHODS
from bluffjax.examples.kemps import kemps_gated_curriculum_ppo as gated
from bluffjax.examples.run_utils import checkpoint_path, job_method, read_results
from bluffjax.utils.paths import register_resolvers

# 32 steps: longer than a hand of the solo and pair stages, so every update has finished hands
ENVS, STEPS, UPDATES, GATE_UPDATES = 8, 32, 12, 3


def _run(tmp_path, gates: tuple[float, float]) -> tuple[str, list[dict], list[dict]]:
    """A run of UPDATES updates with the solo and pair gates set to `gates`:
    its directory, stages.json and the logged updates."""
    register_resolvers()
    path = os.path.join(os.path.dirname(gated.__file__), "config_gated_curriculum.yaml")
    config = OmegaConf.load(path)
    del config["hydra"]
    config = OmegaConf.to_container(config, resolve=True)
    config.update(
        num_envs=ENVS, num_steps_per_env_per_update=STEPS, num_timesteps=ENVS * STEPS * UPDATES,
        gate_updates=GATE_UPDATES, save_dir=str(tmp_path),
    )
    for stage, gate in zip(config["stages"], gates):
        stage["gate"] = gate
    run_dir = gated.train(config)
    with open(os.path.join(run_dir, "stages.json")) as f:
        stages = json.load(f)
    return run_dir, stages, read_results(run_dir)


def _network(run_dir: str) -> bytes:
    with open(checkpoint_path(run_dir, "full", "policy", 0), "rb") as f:
        return f.read()


def _final(run_dir: str) -> bytes:
    """The network of the run's final/ directory, after checking that the
    directory is a PPO run of one seed of the full game, as the head to head
    and the exploiter read it."""
    final_dir = os.path.join(run_dir, "final")
    config = OmegaConf.to_container(OmegaConf.load(os.path.join(final_dir, "config.yaml")))
    env = Kemps(**config["env_kwargs"])
    assert env.num_teams == 2 and env.step_limit == 100
    assert job_method(config["job_type"]) == "ppo" and config["num_seeds"] == 1
    METHODS["PPO"].load(final_dir, config, env, "full", 0)
    return _network(final_dir)


def test_stages_follow_the_gates(tmp_path):
    """A gate of 0 is passed after gate_updates updates; the last stage takes
    the rest of the budget. The schedule and the logged steps run on across
    the stages, and every stage leaves a network that loads in its own env."""
    run_dir, stages, rows = _run(tmp_path, (0.0, 0.0))
    per_update = ENVS * STEPS
    assert stages == [
        {"name": "solo", "passed": True, "env_steps": GATE_UPDATES * per_update},
        {"name": "pair", "passed": True, "env_steps": 2 * GATE_UPDATES * per_update},
        {"name": "full", "passed": True, "env_steps": UPDATES * per_update},
    ]
    assert [row["update_step"] for row in rows] == list(range(UPDATES))
    expected = [1] * GATE_UPDATES + [2] * GATE_UPDATES + [3] * (UPDATES - 2 * GATE_UPDATES)
    assert [row["curriculum/stage"] for row in rows] == expected
    # one linear decay to 0 over the whole run: the same drop at every update
    lr = np.array([row["lr"] for row in rows])
    np.testing.assert_allclose(np.diff(lr), -0.003 / UPDATES, rtol=1e-4)
    assert "game/kemps_win_rate" in rows[-1] and "game/kemps_win_rate" not in rows[0]
    for position, stage in enumerate(stages, start=1):
        stage_dir = os.path.join(run_dir, f"{position}_{stage['name']}")
        config = OmegaConf.to_container(OmegaConf.load(os.path.join(stage_dir, "config.yaml")))
        env = Kemps(**config["env_kwargs"])
        assert env.num_teams == (2 if stage["name"] == "full" else 1)
        METHODS["PPO"].load(stage_dir, config, env, "full", 0)
    assert _final(run_dir) == _network(os.path.join(run_dir, "3_full"))


def test_a_gate_not_passed_ends_the_run_in_its_stage(tmp_path):
    """No win rate reaches a gate of 2: the run spends its budget in the pair
    stage and never plays the full game."""
    run_dir, stages, rows = _run(tmp_path, (0.0, 2.0))
    assert [(stage["name"], stage["passed"]) for stage in stages] == [("solo", True), ("pair", False)]
    assert stages[-1]["env_steps"] == ENVS * STEPS * UPDATES
    assert [row["curriculum/stage"] for row in rows] == [1] * GATE_UPDATES + [2] * (UPDATES - GATE_UPDATES)
    assert not os.path.exists(os.path.join(run_dir, "3_full"))
    assert _final(run_dir) == _network(os.path.join(run_dir, "2_pair"))


def test_the_from_scratch_control_is_the_last_stage_alone():
    """config_from_scratch.yaml changes the stages and the job type only, and
    its one stage is the curriculum's last."""
    folder = os.path.dirname(gated.__file__)
    curriculum = OmegaConf.load(os.path.join(folder, "config_gated_curriculum.yaml"))
    control = OmegaConf.load(os.path.join(folder, "config_from_scratch.yaml"))
    assert set(control) == {"defaults", "stages", "job_type"}
    assert list(control["defaults"]) == ["config_gated_curriculum", "_self_"]
    assert control["stages"] == curriculum["stages"][-1:]
