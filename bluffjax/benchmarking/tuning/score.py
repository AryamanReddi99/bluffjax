"""Score of a tuning configuration (protocol.md): its final exploitability
divided by that of uniformly random play in the game, averaged over the
seeds of the run, then over the games.

    python -m bluffjax.benchmarking.tuning.score RUN_DIR [RUN_DIR ...]

Each RUN_DIR is a training run directory (results.jsonl, config.yaml) of one
game; give one per tuning game for the configuration's score.
"""

import json
import os
import sys

import numpy as np
import yaml

# Exploitability of the uniform policy (recomputed by tests/test_tuning.py).
UNIFORM_EXPLOITABILITY = {"leduc_poker": 2.373611111111111, ("goofspiel", 5): 4.0}


def game_key(config: dict):
    if config["env_name"] == "goofspiel":
        return ("goofspiel", int(config["env_kwargs"]["num_cards"]))
    return config["env_name"]


def final_exploitability(run_dir: str) -> tuple[object, list[float]]:
    """(game, [final exploitability of every seed]) of one run: the last
    record of each seed_index that has an exploitability."""
    with open(os.path.join(run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    last = {}
    with open(os.path.join(run_dir, "results.jsonl")) as f:
        for line in f:
            rec = json.loads(line)
            if "exploitability" in rec:
                last[rec["seed_index"]] = (rec["update_step"], rec["exploitability"])
    if len(last) != config["num_seeds"]:
        raise ValueError(f"{run_dir}: {len(last)} of {config['num_seeds']} seeds evaluated")
    # The self-play driver's update_step counts from 0 (its configs give
    # num_timesteps); R-NaD's counts the learner steps done.
    final = config["num_update_steps"] - ("num_timesteps" in config)
    if any(step != final for step, _ in last.values()):
        raise ValueError(f"{run_dir}: not every seed reached the last update")
    return game_key(config), [v for _, v in last.values()]


def score(run_dirs: list[str]) -> float:
    per_game = {}
    for d in run_dirs:
        game, values = final_exploitability(d)
        if game in per_game:
            raise ValueError(f"two runs of {game}")
        per_game[game] = float(np.mean(values)) / UNIFORM_EXPLOITABILITY[game]
    if set(per_game) != set(UNIFORM_EXPLOITABILITY):
        raise ValueError(f"need one run of each of {sorted(map(str, UNIFORM_EXPLOITABILITY))}")
    return float(np.mean(list(per_game.values())))


if __name__ == "__main__":
    print(score(sys.argv[1:]))
