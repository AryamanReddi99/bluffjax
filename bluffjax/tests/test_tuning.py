"""The tuning protocol's files (bluffjax/benchmarking/tuning/protocol.md):
the committed configurations are the sampler's, configuration 0 is the
default, every sampled value is in its range and a key of every tuning
game's config, and the scorer's uniform exploitabilities are exact."""

import json
import os

import numpy as np
import pytest
import yaml

from bluffjax import make
from bluffjax.benchmarking.tuning import score, search_spaces as S
from bluffjax.utils.paths import REPO_ROOT

EXAMPLES = os.path.join(REPO_ROOT, "bluffjax", "examples")
TUNING_GAMES = ("leduc", "goofspiel")


def test_configs_json_is_the_sampler_output():
    with open(os.path.join(os.path.dirname(S.__file__), "configs.json")) as f:
        committed = json.load(f)
    assert committed == {m: S.sample_configs(m) for m in sorted(S.SPACES)}


@pytest.mark.parametrize("method", sorted(S.SPACES))
def test_samples(method):
    configs = S.sample_configs(method)
    assert len(configs) == S.NUM_CONFIGS
    space = S.SPACES[method]
    assert all(configs[0][k] == p.value(0) for k, p in space.items())
    for k, p in space.items():
        allowed = {json.dumps(p.value(e)) for e in p.exponents}
        drawn = {json.dumps(c[k]) for c in configs}
        assert drawn <= allowed
        assert len(drawn) > 1  # the draws vary
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == S.NUM_CONFIGS
    for c in configs:
        assert c["seed"] == S.TUNING_SEED and c["num_seeds"] == S.TUNING_NUM_SEEDS


@pytest.mark.parametrize("method", sorted(S.SPACES))
@pytest.mark.parametrize("game", TUNING_GAMES)
def test_every_setting_is_a_config_key(method, game):
    with open(os.path.join(EXAMPLES, game, f"config_{method}.yaml")) as f:
        config = yaml.safe_load(f)
    assert set(S.sample_configs(method)[0]) <= set(config)


GAMES = ("kuhn", "leduc", "HUL", "HUNL", "five_card_draw", "seven_card_stud", "goofspiel", "bluff",
         "kemps", "werewolf")


@pytest.mark.parametrize("game", GAMES)
def test_rnad_is_matched_to_ppo(game):
    """In every game R-NaD's learner steps (one gradient step each) are PPO's
    gradient steps and its env steps are PPO's."""
    configs = {}
    for method in ("ppo", "rnad"):
        with open(os.path.join(EXAMPLES, game, f"config_{method}.yaml")) as f:
            configs[method] = yaml.safe_load(f)
    ppo, rnad = configs["ppo"], configs["rnad"]
    ppo_batch = ppo["num_envs"] * ppo["num_steps_per_env_per_update"]
    ppo_updates = int(ppo["num_timesteps"] // ppo_batch)
    rnad_batch = rnad["num_envs"] * rnad["num_steps_per_env_per_update"]
    assert rnad["num_update_steps"] == ppo_updates * ppo["num_epochs"] * ppo["num_minibatches"]
    assert rnad["num_update_steps"] * rnad_batch == ppo_updates * ppo_batch
    assert (rnad["num_update_steps"], rnad_batch) == (S.RNAD_UPDATE_STEPS, S.RNAD_TRANSITIONS_PER_STEP)
    assert rnad["num_update_steps"] % rnad["eval_interval"] == 0
    assert rnad["num_update_steps"] % 2 == 0  # the half checkpoint


def _write_run(path, config, steps):
    os.makedirs(path)
    with open(os.path.join(path, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f)
    with open(os.path.join(path, "results.jsonl"), "w") as f:
        for seed in range(config["num_seeds"]):
            for step in steps:
                f.write(json.dumps({"seed_index": seed, "update_step": step,
                                    "exploitability": 0.5 + step}) + "\n")


@pytest.mark.parametrize("num_timesteps", [True, False])
def test_score_last_update(tmp_path, num_timesteps):
    """Only a run whose every seed reached the last update is scored; the
    self-play driver's update_step counts from 0, R-NaD's the steps done."""
    last = 9 if num_timesteps else 10
    for name, game, kwargs in (("l", "leduc_poker", {}), ("g", "goofspiel", {"num_cards": 5})):
        config = {"env_name": game, "env_kwargs": kwargs, "num_seeds": 2, "num_update_steps": 10}
        if num_timesteps:
            config["num_timesteps"] = 1e6
        _write_run(str(tmp_path / name), config, [last - 5, last])
    dirs = [str(tmp_path / "l"), str(tmp_path / "g")]
    expected = np.mean([(0.5 + last) / v for v in score.UNIFORM_EXPLOITABILITY.values()])
    assert score.score(dirs) == pytest.approx(expected)
    with open(tmp_path / "g" / "results.jsonl") as f:
        lines = f.readlines()
    with open(tmp_path / "g" / "results.jsonl", "w") as f:
        f.writelines(lines[:-1])  # seed 1 stops before the last update
    with pytest.raises(ValueError, match="last update"):
        score.score(dirs)


def test_uniform_exploitability():
    import bluffjax.utils.game_utils.leduc_exploitability as LE
    from bluffjax.utils.game_utils import goofspiel_exploitability as GE

    leduc = LE.exploitability_from_policy_array(
        np.ones((len(LE._INFOSET_LIST), 3)), LE._KEY_TO_IDX
    )
    assert leduc == pytest.approx(score.UNIFORM_EXPLOITABILITY["leduc_poker"], abs=1e-12)
    config = {"env_kwargs": {"num_agents": 2, "num_cards": 5}, "exact_eval_interval": 1}
    tables = GE.tables_for_training(config, make("goofspiel", **config["env_kwargs"]))
    probs = np.where(tables.legal, 1.0, 0.0)
    probs = probs / probs.sum(-1, keepdims=True)
    goof = float(GE.exploitability(tables, probs))
    assert goof == pytest.approx(score.UNIFORM_EXPLOITABILITY[("goofspiel", 5)], abs=1e-5)


def test_set_value_keeps_comment_and_other_lines():
    from bluffjax.benchmarking.tuning.freeze import set_value

    text = "lr: 2.5e-4  # step size\nlr_final_frac: 1.0\nnested:\n  lr: 1\n"
    assert set_value(text, "lr", 0.001) == (
        "lr: 0.001  # step size\nlr_final_frac: 1.0\nnested:\n  lr: 1\n"
    )
    assert set_value(text, "sizes", [3]) is None
    assert set_value("sizes: [20000]\n", "sizes", [2500]) == "sizes: [2500]\n"
    assert yaml.safe_load(set_value("lr: 1\n", "lr", 5e-05)) == {"lr": 5e-05}
    assert yaml.safe_load(set_value("n: 1\n", "n", 1e9)) == {"n": 1e9}


def test_frozen_configs_are_in_every_game_config():
    """Every frozen configuration is the committed configuration's settings,
    and every game's config of that method runs them, but for the game's
    overrides."""
    from bluffjax.benchmarking.tuning import freeze as F

    path = os.path.join(os.path.dirname(S.__file__), "frozen.json")
    if not os.path.exists(path):
        pytest.skip("no method frozen yet")
    with open(path) as f:
        frozen = json.load(f)
    for method, entry in frozen.items():
        assert entry["settings"] == F.frozen_settings(method, entry["config_index"])
        for game in F.GAMES:
            with open(os.path.join(EXAMPLES, game, f"config_{method}.yaml")) as f:
                config = yaml.safe_load(f)
            expected = {**entry["settings"], **F.GAME_OVERRIDES.get((method, game), {})}
            for key, value in expected.items():
                if key in F.EVALUATION_ONLY and key not in config:
                    continue
                assert config[key] == value, (method, game, key)
