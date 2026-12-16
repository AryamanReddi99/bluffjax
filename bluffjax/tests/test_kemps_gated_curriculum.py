"""The gated Kemps curriculum (examples/kemps/kemps_gated_curriculum_ppo.py):
a run moves from stage to stage when a gate is passed, starts a stage again
when its gate takes too long, never leaves a stage whose gate it does not
pass, and carries the network and the schedules over."""

import json
import os

import jax
import numpy as np
from omegaconf import OmegaConf

from bluffjax.environments.kemps import Kemps
from bluffjax.examples.head_to_head.participants import METHODS
from bluffjax.examples.kemps import kemps_gated_curriculum_ppo as gated
from bluffjax.examples.run_utils import read_results
from bluffjax.utils.paths import register_resolvers

ENVS, STEPS, UPDATES, GATE_UPDATES = 8, 16, 12, 3
RETRY_UPDATES = 4  # updates of one attempt at a stage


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
        stage["gate"], stage["retry_after"] = gate, ENVS * STEPS * RETRY_UPDATES
    run_dir = gated.train(config)
    with open(os.path.join(run_dir, "stages.json")) as f:
        stages = json.load(f)
    return run_dir, stages, read_results(run_dir)


def test_stages_follow_the_gates(tmp_path):
    """A gate of 0 is passed after gate_updates updates; the last stage takes
    the rest of the budget. The schedule and the logged steps run on across
    the stages, and every stage leaves a network that loads in its own env."""
    run_dir, stages, rows = _run(tmp_path, (0.0, 0.0))
    per_update = ENVS * STEPS
    assert stages == [
        {"name": "solo", "attempts": 1, "passed": True, "env_steps": GATE_UPDATES * per_update},
        {"name": "pair", "attempts": 1, "passed": True, "env_steps": 2 * GATE_UPDATES * per_update},
        {"name": "full", "attempts": 1, "passed": True, "env_steps": UPDATES * per_update},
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


def test_a_gate_not_passed_ends_the_run_in_its_stage(tmp_path):
    """No win rate reaches a gate of 2: the run spends its budget on attempts
    at the pair stage, each from the solo network, and never plays the full
    game. The schedule runs on through the attempts."""
    run_dir, stages, rows = _run(tmp_path, (0.0, 2.0))
    left = UPDATES - GATE_UPDATES  # updates after the solo stage
    attempts = -(-left // RETRY_UPDATES)
    assert stages == [
        {"name": "solo", "attempts": 1, "passed": True, "env_steps": GATE_UPDATES * ENVS * STEPS},
        {"name": "pair", "attempts": attempts, "passed": False, "env_steps": UPDATES * ENVS * STEPS},
    ]
    assert [row["curriculum/stage"] for row in rows] == [1] * GATE_UPDATES + [2] * left
    expected = [1 + update // RETRY_UPDATES for update in range(left)]
    assert [row["curriculum/attempt"] for row in rows[GATE_UPDATES:]] == expected
    np.testing.assert_allclose(np.diff([row["lr"] for row in rows]), -0.003 / UPDATES, rtol=1e-4)
    assert not os.path.exists(os.path.join(run_dir, "3_full"))


def test_an_attempt_starts_from_the_network_the_stage_was_entered_with(tmp_path):
    """With a learning rate of 0 no attempt changes the network: what the
    pair stage leaves after its attempts is the solo stage's network."""
    register_resolvers()
    path = os.path.join(os.path.dirname(gated.__file__), "config_gated_curriculum.yaml")
    config = OmegaConf.load(path)
    del config["hydra"]
    config = OmegaConf.to_container(config, resolve=True)
    config.update(
        num_envs=ENVS, num_steps_per_env_per_update=STEPS, num_timesteps=ENVS * STEPS * UPDATES,
        gate_updates=GATE_UPDATES, save_dir=str(tmp_path), lr=0.0,
    )
    for stage, gate in zip(config["stages"], (0.0, 2.0)):
        stage["gate"], stage["retry_after"] = gate, ENVS * STEPS * RETRY_UPDATES
    run_dir = gated.train(config)
    networks = []
    for name in ("1_solo", "2_pair"):
        stage_dir = os.path.join(run_dir, name)
        stage_config = OmegaConf.to_container(OmegaConf.load(os.path.join(stage_dir, "config.yaml")))
        policy = METHODS["PPO"].load(stage_dir, stage_config, Kemps(**stage_config["env_kwargs"]), "full", 0)
        networks.append(policy.params)
    for solo, pair in zip(*(jax.tree_util.tree_leaves(network) for network in networks)):
        np.testing.assert_array_equal(solo, pair)
