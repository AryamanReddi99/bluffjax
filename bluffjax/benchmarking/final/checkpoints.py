"""
Evaluation of every checkpoint of a setting from its saved network: the
exact metrics where the game has them and the strategy metrics of the
policy in self-play.

    python -m bluffjax.benchmarking.final evaluate MANIFEST OUT_DIR \
        [--settings NAME ...] [--games 16384] [--seed 0]

writes OUT_DIR/checkpoints/{setting}.jsonl, one record per checkpoint and
stage (the policy of participants.METHODS, as the head-to-head plays it:
NFSP's average policy, PQN greedy, R-NaD's params_target, PPO and MMD their
softmax):

    setting, game, num_cards, method, seed, run_dir, seed_index, stage,
    env_steps                 the checkpoint's (runs.stage_env_steps)
    exploitability, value_vs_random
                              Kuhn, Leduc, Goofspiel with at most 6 cards:
                              the exact values of the policy table over every
                              information state (selfplay_common's
                              Game.exact, the code of the training run's own
                              exact evaluation)
    logged_update_step, logged_exploitability
                              the run's results.jsonl record of the same env
                              steps (null if there is none) and its
                              exploitability (null if that record has no
                              exact evaluation: training evaluates every
                              exact_eval_interval updates and after the last
                              one, so the full record always has it and the
                              half one only when the interval divides the
                              half step); a check on the checkpoint and the
                              loader
    game/{metric}             the strategy metrics: Kuhn and Leduc from the
                              exact policy table (bluffjax.metrics.kuhn_poker,
                              leduc_holdem); every other game from
                              `games` complete games of the policy against
                              itself (bluffjax.metrics.make_metrics's
                              GameMetrics over every decision of every
                              player, as the game/ metrics of training, which
                              in training are over the rollouts of the
                              learning (exploring) policy instead)
    selfplay_games, selfplay_length, selfplay_truncated
                              those games' number, mean length (env steps)
                              and the share cut off at the env's horizon

Self-play games. Batches of at most BATCH games run at once, each with
env.step (resetting automatically, as the metrics expect) until it is done;
a game's steps after its end are masked out. Every checkpoint plays the same
deals: batch b's reset, env and action keys come from
fold_in(PRNGKey(seed), b), independent of the run (a stream of its own, not
the training's) and common to all checkpoints, so differences between
checkpoints are not deal luck.
"""

import argparse
import json
import math
import os
import time
from typing import Any, Callable

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from bluffjax.benchmarking.final import runs as R
from bluffjax.examples.head_to_head.participants import Policy
from bluffjax.examples.selfplay_common import is_parallel, probs_in_chunks
from bluffjax.metrics import GameMetrics, masked_totals

BATCH = 4096  # self-play games played at once


def make_selfplay(env, gm: GameMetrics, metrics_info: Callable | None, policy: Policy,
                  num_games: int) -> Callable:
    """fn(params, key) -> (metric totals, games, total length, games cut
    off): num_games complete games (rounded up to whole batches) of the
    policy of `policy`'s kind in every seat."""
    batch = min(BATCH, num_games)
    num_batches = -(-num_games // batch)
    parallel = is_parallel(env)
    act, probs_fn = policy.act, policy.probs

    def decide(params, obs, mask, key):
        """Actions and the acting policy's probabilities (num_agents rows)
        of every env."""
        if parallel:  # (batch, num_agents, ...): every player decides
            keys = jax.random.split(key, obs.shape[:2])
            action = jax.vmap(jax.vmap(act, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))(
                params, obs, mask, keys
            )
            return action, probs_fn(params, obs, mask)
        keys = jax.random.split(key, obs.shape[0])
        action = jax.vmap(act, in_axes=(None, 0, 0, 0))(params, obs, mask, keys)
        probs = probs_fn(params, obs, mask)
        return action, jnp.broadcast_to(probs[:, None], (obs.shape[0], env.num_agents) +
                                        probs.shape[-1:])

    def one_batch(params, key):
        reset_key, env_key, act_key = jax.random.split(key, 3)
        state, obs = jax.vmap(env.reset)(jax.random.split(reset_key, batch))
        carry0 = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (batch,) + x.shape), gm.init_carry()
        )

        def _step(carry, state, obs, t):
            mask = jax.vmap(env.get_avail_actions)(state)
            action, probs = decide(params, obs, mask, jax.random.fold_in(act_key, t))
            step_keys = jax.random.split(jax.random.fold_in(env_key, t), batch)
            next_state, next_obs, reward, absorbing, done, info = jax.vmap(env.step)(
                step_keys, state, action
            )
            if metrics_info is not None:
                info = jax.vmap(metrics_info)(step_keys, info)
            carry, counts = jax.vmap(gm.step)(
                carry, state, action, next_state, reward, done, info, probs
            )
            cut = (done[:, None] & ~absorbing).any(-1)  # done, not absorbing: cut off
            return next_state, next_obs, carry, counts, done, cut

        counts_shape = jax.eval_shape(
            lambda c, s, o: _step(c, s, o, jnp.int32(0))[3], carry0, state, obs
        )

        def cond(c):
            return ~c["finished"].all()

        def body(c):
            state, obs, carry, counts, done, cut = _step(c["carry"], c["state"], c["obs"], c["t"])
            live = ~c["finished"]
            totals = masked_totals(counts, jnp.broadcast_to(live[:, None], (batch, env.num_agents)))
            return {
                "state": state,
                "obs": obs,
                "carry": carry,
                "t": c["t"] + 1,
                "finished": c["finished"] | done,
                "length": c["length"] + live,
                "cut": c["cut"] | (live & cut),
                "totals": jax.tree_util.tree_map(jnp.add, c["totals"], totals),
            }

        init = {
            "state": state,
            "obs": obs,
            "carry": carry0,
            "t": jnp.int32(0),
            "finished": jnp.zeros((batch,), bool),
            "length": jnp.zeros((batch,), jnp.int32),
            "cut": jnp.zeros((batch,), bool),
            "totals": jax.tree_util.tree_map(
                lambda s: jnp.zeros(s.shape[2:], jnp.float32), counts_shape
            ),
        }
        out = lax.while_loop(cond, body, init)
        return out["totals"], out["length"].sum(), out["cut"].sum()

    def run(params, key):
        def scan_batch(acc, b):
            totals, length, cut = one_batch(params, jax.random.fold_in(key, b))
            return jax.tree_util.tree_map(jnp.add, acc, (totals, length, cut)), None

        zeros = jax.tree_util.tree_map(
            lambda s: jnp.zeros(s.shape, s.dtype), jax.eval_shape(one_batch, params, key)
        )
        (totals, length, cut), _ = lax.scan(scan_batch, zeros, jnp.arange(num_batches))
        return totals, num_batches * batch, length, cut

    return jax.jit(run)


def _floats(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items()}


class SettingEvaluator:
    """Evaluates the checkpoints of one setting, compiling once per policy
    kind (the methods' networks)."""

    def __init__(self, setting: R.Setting, num_games: int, seed: int) -> None:
        self.setting = setting
        self.num_games = num_games
        self.key = jax.random.PRNGKey(seed)
        any_config = next(iter(setting.configs.values()))
        self.game = R.make_game(setting, any_config)
        self.env = self.game.env
        self.selfplay: dict[Any, Callable] = {}
        self.tables: dict[Any, Callable] = {}

    def exact_metrics(self, policy: Policy) -> dict:
        exact = self.game.exact
        obs, legal = exact.inputs(exact.tables)
        if policy.kind not in self.tables:
            self.tables[policy.kind] = jax.jit(
                lambda p, o, l: probs_in_chunks(lambda x, m: policy.probs(p, x, m), o, l)
            )
        probs = self.tables[policy.kind](policy.params, obs, legal)
        if exact.device_metrics is not None:
            return _floats(jax.device_get(exact.device_metrics(exact.tables, probs)))
        return _floats(exact.host_metrics(np.asarray(probs, dtype=np.float64)))

    def selfplay_metrics(self, policy: Policy) -> dict:
        gm = self.game.step_metrics
        if policy.kind not in self.selfplay:
            self.selfplay[policy.kind] = make_selfplay(
                self.env, gm, self.game.metrics_info, policy, self.num_games
            )
        totals, games, length, cut = self.selfplay[policy.kind](policy.params, self.key)
        rates = gm.summarize(totals)
        return {
            **{f"game/{k}": float(v) for k, v in rates.items()},
            "selfplay_games": int(games),
            "selfplay_length": float(length) / int(games),
            "selfplay_truncated": float(cut) / int(games),
        }

    def records(self, log=print):
        """Yields the record of every checkpoint and stage."""
        s = self.setting
        cache: dict = {}
        for method in s.methods():
            for seed, ckpt in enumerate(s.seeds[method]):
                config = s.configs[ckpt.run_dir]
                for stage in R.STAGES:
                    start = time.time()
                    policy = R.load_policy(s, method, ckpt, self.env, stage)
                    logged = R.logged_record(ckpt.run_dir, config, ckpt.seed_index, stage, cache)
                    record = {
                        "setting": s.name, "game": s.game, "num_cards": s.num_cards,
                        "method": method, "seed": seed, "run_dir": ckpt.run_dir,
                        "seed_index": ckpt.seed_index, "stage": stage,
                        "env_steps": R.stage_env_steps(config, stage),
                    }
                    if self.game.exact is not None:
                        record.update(self.exact_metrics(policy))
                        logged = logged or {}
                        record["logged_update_step"] = logged.get("update_step")
                        record["logged_exploitability"] = logged.get("exploitability")
                    if self.game.step_metrics is not None:
                        record.update(self.selfplay_metrics(policy))
                    record["seconds"] = time.time() - start
                    log(f"{s.name} {method} seed {seed} {stage}: "
                        + ", ".join(f"{k} {record[k]:.4f}" for k in
                                    ("exploitability", "selfplay_length") if k in record)
                        + f" ({record['seconds']:.1f} s)", flush=True)
                    yield record


def _json_value(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def evaluate_setting(setting: R.Setting, out_dir: str, num_games: int, seed: int,
                     log=print) -> str:
    """Writes OUT_DIR/checkpoints/{setting}.jsonl and returns its path."""
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    path = os.path.join(out_dir, "checkpoints", f"{setting.name}.jsonl")
    evaluator = SettingEvaluator(setting, num_games, seed)
    with open(path + ".tmp", "w") as f:
        for record in evaluator.records(log):
            record = {k: _json_value(v) for k, v in record.items()}
            f.write(json.dumps(record, allow_nan=False) + "\n")
    os.replace(path + ".tmp", path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifest")
    parser.add_argument("out_dir")
    parser.add_argument("--settings", nargs="+", help="default: every setting")
    parser.add_argument("--games", type=int, default=16384, help="self-play games per checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    settings = R.load_manifest(args.manifest)
    for name in args.settings or list(settings):
        if name not in settings:
            raise ValueError(f"no setting {name!r} in the manifest; it has {list(settings)}")
        path = evaluate_setting(settings[name], args.out_dir, args.games, args.seed)
        print(f"wrote {path}", flush=True)
