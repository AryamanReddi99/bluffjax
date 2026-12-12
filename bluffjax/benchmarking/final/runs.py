"""
The final runs of a manifest: which games and methods there are, where each
checkpoint is, and the checks that every run of a setting is a complete,
unswept run of the same game (bluffjax/benchmarking/final/__init__.py
describes the manifest and the pipeline).

A setting is a game with its size: the game's env_name (the key of
head_to_head.evaluate.GAMES, e.g. kuhn_poker, hul, kemps), or goofspiel_{N}
for Goofspiel with N cards. A method is the lower-case name of its training
script (ppo, pqn, mmd, ppo_nfsp, pqn_nfsp, rnad: {prefix}_{method}.py). A
checkpoint is (run_dir, seed_index, stage): {run_dir}/{stage}/{name}_{i}.msgpack
of the run's vmapped seed i (run_utils.py); a method's seeds in a setting are
the seed indices 0..num_seeds-1 of each of its run directories in turn,
numbered 0, 1, ... in that order (`seed` in every output).

Steps of a stage. The half checkpoint is taken after
half_update_steps(num_update_steps) updates and the full one after all of
them, in every method: env steps = updates x num_envs x
num_steps_per_env_per_update. The results.jsonl record of the same env steps
is the one logged with that checkpoint (self-play and NFSP count update_step
from 0, R-NaD the learner steps done; env_steps agrees in both).
"""

import json
import os
from typing import Callable, NamedTuple

from omegaconf import OmegaConf

from bluffjax.examples import exploiter_common as EC
from bluffjax.examples import selfplay_common as SC
from bluffjax.examples.head_to_head.participants import METHODS as H2H_METHODS
from bluffjax.examples.head_to_head.participants import Policy
from bluffjax.examples.run_utils import (
    checkpoint_path, half_update_steps, job_method, read_results,
)

STAGES = ("half", "full")


class GameInfo(NamedTuple):
    folder: str  # bluffjax/examples/{folder}
    prefix: str  # scripts {prefix}_{method}.py, {prefix}_exploiter.py
    make_game: Callable[[dict], SC.Game]  # selfplay_common's constructor
    exploiter_game: Callable[[dict], EC.Game]  # exploiter_common's constructor


# env_name of the training configs -> the game's scripts and constructors
GAMES: dict[str, GameInfo] = {
    "kuhn_poker": GameInfo("kuhn", "kuhn", SC.kuhn_game, EC.kuhn_game),
    "leduc_poker": GameInfo("leduc", "leduc", SC.leduc_game, EC.leduc_game),
    "hul": GameInfo("HUL", "hul", SC.hul_game, EC.hul_game),
    "hunl": GameInfo("HUNL", "hunl", SC.hunl_game, EC.hunl_game),
    "five_card_draw": GameInfo(
        "five_card_draw", "five_card_draw", SC.five_card_draw_game, EC.five_card_draw_game
    ),
    "seven_card_stud": GameInfo(
        "seven_card_stud", "seven_card_stud", SC.seven_card_stud_game, EC.seven_card_stud_game
    ),
    "goofspiel": GameInfo("goofspiel", "goofspiel", SC.goofspiel_game, EC.goofspiel_game),
    "bluff": GameInfo("bluff", "bluff", SC.bluff_game, EC.bluff_game),
    "kemps": GameInfo("kemps", "kemps", SC.kemps_game, EC.kemps_game),
    "werewolf": GameInfo("werewolf", "werewolf", SC.werewolf_game, EC.werewolf_game),
}

# script name -> head-to-head name (participants.METHODS), in table order
METHOD_NAMES = {
    "ppo_nfsp": "PPO-NFSP",
    "pqn_nfsp": "PQN-NFSP",
    "ppo": "PPO",
    "pqn": "PQN",
    "mmd": "MMD",
    "rnad": "R-NaD",
}
assert list(METHOD_NAMES.values()) == list(H2H_METHODS)


def setting_name(game: str, num_cards: int | None) -> str:
    return f"goofspiel_{num_cards}" if game == "goofspiel" else game


class Checkpoint(NamedTuple):
    run_dir: str
    seed_index: int


class Setting(NamedTuple):
    """One game setting of the manifest: its runs, checked alike."""

    name: str
    game: str  # env_name
    num_cards: int | None
    env_kwargs: dict
    seeds: dict[str, list[Checkpoint]]  # method -> its seeds, in seed order
    configs: dict[str, dict]  # run_dir -> resolved config.yaml

    @property
    def info(self) -> GameInfo:
        return GAMES[self.game]

    def methods(self) -> list[str]:
        """The setting's methods in table order."""
        return [m for m in METHOD_NAMES if m in self.seeds]


def run_config(run_dir: str) -> dict:
    return OmegaConf.to_container(
        OmegaConf.load(os.path.join(run_dir, "config.yaml")), resolve=True
    )


def stage_env_steps(config: dict, stage: str) -> int:
    """Env steps of the run at the checkpoint of `stage`."""
    updates = int(config["num_update_steps"])
    if stage == "half":
        updates = half_update_steps(updates)
    return updates * int(config["num_envs"]) * int(config["num_steps_per_env_per_update"])


def checkpoint_name(method: str) -> str:
    """File name of the evaluated network of a method's checkpoints."""
    return EC.METHODS[method][0]


def _check_run(run_dir: str, config: dict, method: str, game: str, num_cards) -> None:
    if config["env_name"] != game:
        raise ValueError(f"{run_dir}: env_name {config['env_name']} is not {game}")
    if job_method(config["job_type"]) != method:
        raise ValueError(f"{run_dir}: job_type {config['job_type']} is not a {method} run")
    if config.get("sweep"):
        raise ValueError(f"{run_dir} is a sweep; give runs of one setting")
    if game == "goofspiel" and int(config["env_kwargs"]["num_cards"]) != num_cards:
        raise ValueError(
            f"{run_dir}: {config['env_kwargs']['num_cards']} cards, the manifest says {num_cards}"
        )
    name = checkpoint_name(method)
    for stage in STAGES:
        for i in range(int(config["num_seeds"])):
            path = checkpoint_path(run_dir, stage, name, i)
            if not os.path.exists(path):
                raise ValueError(f"{run_dir}: no checkpoint {path}")


def load_manifest(path: str) -> dict[str, Setting]:
    """The settings of a manifest file, in the order of their first run."""
    with open(path) as f:
        manifest = json.load(f)
    settings: dict[str, Setting] = {}
    for entry in manifest["runs"]:
        method, game = entry["method"], entry["game"]
        if method not in METHOD_NAMES:
            raise ValueError(f"unknown method {method!r}; known: {list(METHOD_NAMES)}")
        if game not in GAMES:
            raise ValueError(f"unknown game {game!r}; known: {list(GAMES)}")
        num_cards = entry.get("num_cards")
        if (game == "goofspiel") != (num_cards is not None):
            raise ValueError(f"{entry}: num_cards is given for Goofspiel, and only there")
        run_dir = os.path.abspath(entry["run_dir"])
        config = run_config(run_dir)
        _check_run(run_dir, config, method, game, num_cards)
        name = setting_name(game, num_cards)
        if name not in settings:
            settings[name] = Setting(name, game, num_cards, config["env_kwargs"], {}, {})
        s = settings[name]
        if config["env_kwargs"] != s.env_kwargs:
            raise ValueError(
                f"{run_dir}: env_kwargs {config['env_kwargs']} differ from the setting's "
                f"{s.env_kwargs}"
            )
        if run_dir in s.configs:
            raise ValueError(f"{run_dir} is listed twice")
        s.configs[run_dir] = config
        s.seeds.setdefault(method, []).extend(
            Checkpoint(run_dir, i) for i in range(int(config["num_seeds"]))
        )
    return settings


def make_game(setting: Setting, config: dict) -> SC.Game:
    """The self-play driver's Game of a run, with the exact evaluation where
    the game has one (whatever the run's exact_eval_interval)."""
    return setting.info.make_game({**config, "exact_eval_interval": 1})


def load_policy(setting: Setting, method: str, ckpt: Checkpoint, env, stage: str) -> Policy:
    """The checkpoint's policy as the head-to-head plays it
    (participants.METHODS: NFSP's average policy, PQN greedy, R-NaD's
    params_target, the others' softmax)."""
    config = setting.configs[ckpt.run_dir]
    return H2H_METHODS[METHOD_NAMES[method]].load(
        ckpt.run_dir, config, env, stage, ckpt.seed_index
    )


def logged_record(run_dir: str, config: dict, seed_index: int, stage: str,
                  cache: dict) -> dict | None:
    """The results.jsonl record of the seed at the stage's env steps, or None
    if there is none (cache: run_dir -> its records)."""
    if run_dir not in cache:
        cache[run_dir] = read_results(run_dir)
    steps = stage_env_steps(config, stage)
    found = [
        r for r in cache[run_dir]
        if r.get("seed_index") == seed_index and r.get("env_steps") == steps
    ]
    if len(found) > 1:
        raise ValueError(f"{run_dir}: {len(found)} records of seed {seed_index} at {steps} steps")
    return found[0] if found else None
