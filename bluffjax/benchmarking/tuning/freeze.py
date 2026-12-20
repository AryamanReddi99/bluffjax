"""Freeze the selected configuration of a method (protocol.md, Selection).

    python -m bluffjax.benchmarking.tuning.freeze METHOD INDEX SCORE

records configuration INDEX of METHOD (configs.json) with its score in
frozen.json and writes its settings into every game's config_METHOD.yaml, so
the per-game configs run the frozen configuration unchanged but for
GAME_OVERRIDES. Each setting
replaces the value on its `key: value` line, keeping the line's comment. The
seeds are not written (final runs pass seed=2000 num_seeds=10). A setting
missing from a game's config must be evaluation-only (exact_eval_interval, in
games without an exact evaluation) and is skipped there.
"""

import json
import os
import re
import sys

from bluffjax.utils.paths import REPO_ROOT

HERE = os.path.dirname(__file__)
EXAMPLES = os.path.join(REPO_ROOT, "bluffjax", "examples")
GAMES = (
    "kuhn", "leduc", "HUL", "HUNL", "five_card_draw", "seven_card_stud",
    "goofspiel", "bluff", "kemps", "werewolf",
)
NOT_WRITTEN = ("seed", "num_seeds")
EVALUATION_ONLY = ("exact_eval_interval",)
# (method, game): settings the game's config runs in place of the frozen ones.
# Bluff: a game lasts a hundred steps and more, so PPO's frozen discount of
# 0.96 leaves little of the outcome in most of a game's steps.
GAME_OVERRIDES = {("ppo", "bluff"): {"gamma": 0.99}}


def frozen_settings(method: str, index: int) -> dict:
    with open(os.path.join(HERE, "configs.json")) as f:
        config = json.load(f)[method][index]
    return {k: v for k, v in config.items() if k not in NOT_WRITTEN}


def yaml_value(value) -> str:
    """value as YAML: plain words bare, floats with a decimal point (5.0e-05,
    not 5e-05, which YAML 1.1 reads as a string)."""
    if isinstance(value, str) and re.fullmatch(r"[a-z_]+", value):
        return value
    text = json.dumps(value)
    if isinstance(value, float) and "e" in text and "." not in text.split("e")[0]:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}.0e{exponent}"
    return text


def set_value(text: str, key: str, value) -> str | None:
    """text with the top-level `key: ...` line's value replaced (its comment
    kept), or None if there is no such line."""
    pattern = re.compile(rf"^{re.escape(key)}:[ \t]*[^#\n]*?([ \t]*#.*)?$", re.M)
    if not pattern.search(text):
        return None
    return pattern.sub(lambda m: f"{key}: {yaml_value(value)}{m.group(1) or ''}", text, count=1)


def write_configs(method: str, settings: dict) -> None:
    for game in GAMES:
        path = os.path.join(EXAMPLES, game, f"config_{method}.yaml")
        with open(path) as f:
            text = f.read()
        for key, value in {**settings, **GAME_OVERRIDES.get((method, game), {})}.items():
            new = set_value(text, key, value)
            if new is None:
                if key not in EVALUATION_ONLY:
                    raise KeyError(f"{path}: no line for {key}")
                continue
            text = new
        with open(path, "w") as f:
            f.write(text)


def freeze(method: str, index: int, score: float) -> None:
    settings = frozen_settings(method, index)
    path = os.path.join(HERE, "frozen.json")
    frozen = {}
    if os.path.exists(path):
        with open(path) as f:
            frozen = json.load(f)
    frozen[method] = {"config_index": index, "score": score, "settings": settings}
    with open(path, "w") as f:
        json.dump(dict(sorted(frozen.items())), f, indent=1)
    write_configs(method, settings)


if __name__ == "__main__":
    freeze(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
