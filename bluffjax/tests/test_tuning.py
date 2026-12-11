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
        allowed = {p.value(e) for e in p.exponents}
        assert {c[k] for c in configs} <= allowed
        assert len({c[k] for c in configs}) > 1  # the draws vary
    assert len({json.dumps(c, sort_keys=True) for c in configs}) == S.NUM_CONFIGS
    for c in configs:
        assert c["seed"] == S.TUNING_SEED and c["num_seeds"] == S.TUNING_NUM_SEEDS


@pytest.mark.parametrize("method", sorted(S.SPACES))
@pytest.mark.parametrize("game", TUNING_GAMES)
def test_every_setting_is_a_config_key(method, game):
    with open(os.path.join(EXAMPLES, game, f"config_{method}.yaml")) as f:
        config = yaml.safe_load(f)
    assert set(S.sample_configs(method)[0]) <= set(config)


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
