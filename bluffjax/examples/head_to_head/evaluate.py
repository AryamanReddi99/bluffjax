"""
Head-to-head evaluation of trained checkpoints, the Heuristic and Random in
any of the ten games: every checkpoint plays every other in mirrored deals.

    python -m bluffjax.examples.head_to_head.evaluate MANIFEST OUT_DIR \
        [--stages half full] [--deals 1000] [--seed 0] \
        [--deals-per-unit 125] [--units-per-chunk 128]

MANIFEST (JSON) names the game and the runs of every method:
    {"game": "leduc_poker", "env_kwargs": {},
     "runs": {"PPO": [run_dir, ...], "R-NaD": [run_dir], ...}}
game is a key of GAMES, the env_name of the game's training configs
(kuhn_poker, leduc_poker, hul, hunl, five_card_draw, seven_card_stud,
goofspiel, bluff, kemps, werewolf). Methods are participants.METHODS' names;
a method's checkpoints are seed indices 0..num_seeds-1 of each of its run
directories in turn (seeds of one method may come from several runs). Every
run's config.yaml must have the manifest's game as env_name, its env_kwargs,
a job_type of the method's job (participants.Method.job; run_utils.job_method)
and no sweep. The manifest may also give
     "variants": {"Curriculum-PPO": {"method": "PPO", "runs": [run_dir, ...]}}
further participants under names of their own: runs of a method (its job,
its checkpoints, its adapter) trained another way. Participants, in this
order: the methods of the manifest (METHODS order), its variants (the
manifest's order), Heuristic and Random (one checkpoint each). For every
stage (half, full) the evaluation writes OUT_DIR/{game}_{stage}.json, .md
and .npz.

Protocol. A cell (row A, column B) has every checkpoint pair (i of A, j of
B), and on the diagonal i != j when A has several checkpoints. Each pair
plays `deals` deals; a deal is one env.reset key (cards, roles, the first
player or the blinds: every game draws its first player at reset) and one
key for the env's own randomness at every step (env.step_env's key at step t
is fold_in(key, t): 5-Card Draw's reshuffle, Kemps' step order, Werewolf's
tie-breaks), and it is played once from every side of the game with the
same initial state (the deal is reset once and shared), A on that side and
B everywhere else; the players' action sampling is independent in every
game. Sides (GAMES[...].sides):
    two-player games    A's seat (0, 1): seats swapped
    Bluff (n players)   A's seat (0..n-1): A in one seat and B in the n - 1
                        others, A's seat rotated over all seats
    Kemps               A's team (team t: seats {t, t + num_teams}), A
                        playing both partners: teams swapped
    Werewolf            A's team: side 0 the werewolves, side 1 the humans
                        (villagers, doctor, seer), B the other team
Pair p's deal d is fold_in(fold_in(PRNGKey(seed), p), d) (split into the
reset, env and action keys), independent of the batching; games run with
env.step_env until done (the env's horizon is the only cut-off).

Outcomes, from A's point of view: A's return is the mean over A's seats of
their total env reward (a team is paid alike); win if it is positive, loss
if negative, draw if zero. Two-player poker: chips, a draw is a split pot;
Goofspiel: points (own minus the opponent's), a draw a tie; Bluff: 1 - n x
the share of the cards left in hands that the seat holds when a player goes
out (+1 for going out, 0, a draw, for an equal share), 0 (a draw) for a game
cut off at the horizon; Kemps: the team's +1 / -1, 0 a draw (no
call by the step limit); Werewolf: the team's +10 / -10 (always a winner).

Statistics. A deal's value is the mean over its sides (the mirrored group,
which cancels seat and deal luck); a pair's mean is the mean over its deals,
its ci95 = 1.96 sd(deal values) / sqrt(deals). A cell's mean is the mean
over its pairs. Its game-noise standard error is sqrt(sum of the pairs'
squared standard errors) / pairs (ci95_games = 1.96 times it); its seed
standard error the standard deviation of the cell's mean over
BOOTSTRAP_REPS bootstrap resamples of the participants' checkpoints (A's
and B's resampled independently, one resample for both on the diagonal,
pairs i == j left out), which includes the game noise of the pairs. ci95 is
1.96 times the larger of the two (the bootstrap of a few seeds can fall
below the noise it includes), and the game-noise interval when neither
participant has several checkpoints. The same for win, loss and draw rates,
and per side (A's results on side s alone: by_side).

Exact values (exact.py): Kuhn Poker, Leduc Hold'em (return, win, loss,
draw) and two-player Goofspiel with at most 6 cards (return), from the
policy tables of the checkpoints (the Heuristic's table estimated from
exact.table_draws(states) sampled actions per state, recorded as
exact.table_draws); per pair and cell, next to the sampled ones, with z =
(sampled - exact) / SE per pair in checks (make_checks).

Output files.
{game}_{stage}.json:
    game, name, env_id, env_kwargs, stage, units, sides (names), mirroring,
    deals_per_pair, games_per_pair (deals x sides), seed,
    participants: [{name, checkpoints: [{run_dir, seed_index}]}]
        (Heuristic and Random: one checkpoint {}),
    pairs: [{row, col (participant indices), a, b (checkpoint indices),
             return, return_ci95, win, win_ci95, loss, loss_ci95, draw,
             draw_ci95, mean_length, by_side: {return, win, loss, draw:
             [one per side]}, exact_return (exact_win, exact_loss,
             exact_draw) where exact}],
    cells: [row][col] {pairs, games, return, return_ci95,
             return_ci95_games, win, ..., draw_ci95_games, by_side: {metric:
             [{mean, ci95}, one per side]}, exact_* where exact},
    exact: {available, table_draws (null without an estimated table)},
    checks: {random_vs_random, diagonal, antisymmetry (two-sided games),
             exact (z summary per metric)},
    timing: {seconds, games, games_per_second, first_chunk_seconds (the
             compilation and the first chunk)}, generated (time)
  NaN is written as null.
{game}_{stage}.md: the table of return ± ci95 (rows A, columns B) with
    A's win rate (and draw rate in games with draws) in every cell; in
    Werewolf also A's results as the werewolves and as the humans.
{game}_{stage}.npz: return and length (pairs, deals, sides) of every
    game, and pairs (row, col, a, b), the pair order of the JSON.
"""

import argparse
import datetime
import functools
import json
import math
import os
import time
from typing import Any, Callable, NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.examples.exploiter_common import (
    Seating,
    every_seat,
    team_sides,
    werewolf_sides,
)
from bluffjax.examples.head_to_head import exact as X
from bluffjax.examples.head_to_head.participants import (
    METHODS,
    RANDOM,
    Method,
    Policy,
    heuristic,
)
from bluffjax.examples.run_utils import job_method
from bluffjax.examples.selfplay_common import is_parallel

STAGES = ("half", "full")
METRICS = ("return", "win", "loss", "draw")
BOOTSTRAP_REPS = 2000
Z95 = 1.96


# =============================================================================
# Games
# =============================================================================


class GameSpec(NamedTuple):
    name: str
    env_id: str  # bluffjax.make id
    units: str
    sides: Callable[[Any], tuple[Seating, list[str]]]  # env -> seating, side names
    mirroring: str


def _seats(env):
    return every_seat(env.num_agents), [f"seat {s}" for s in range(env.num_agents)]


def _kemps_teams(env):
    team_of_seat = np.arange(env.num_agents) % env.num_teams
    return team_sides(team_of_seat), [f"team {t}" for t in range(env.num_teams)]


def _werewolf_teams(env):
    return werewolf_sides(), ["werewolves", "humans"]


_TWO = "two players: each deal played twice with the seats swapped"


def _poker(name: str, env_id: str) -> GameSpec:
    return GameSpec(name, env_id, "chips per hand", _seats, _TWO)


GAMES: dict[str, GameSpec] = {
    "kuhn_poker": _poker("Kuhn Poker", "kuhn_poker"),
    "leduc_poker": _poker("Leduc Hold'em", "leduc_holdem"),
    "hul": _poker("Limit Hold'em", "texas_limit_holdem"),
    "hunl": _poker("No-Limit Hold'em", "texas_nolimit_holdem"),
    "five_card_draw": _poker("5-Card Draw", "five_card_draw"),
    "seven_card_stud": _poker("7-Card Stud", "seven_card_stud"),
    "goofspiel": GameSpec(
        "Goofspiel", "goofspiel", "points per game (own points minus the opponent's)", _seats, _TWO
    ),
    "bluff": GameSpec(
        "Bluff",
        "bluff",
        "env reward per game (1 - n x the seat's share of the cards left in hands: "
        "+1 going out, 0 an equal share or a game cut off at the horizon)",
        _seats,
        "n players: A in one seat and B in all the others, each deal played "
        "n times with A's seat rotated over every seat",
    ),
    "kemps": GameSpec(
        "Kemps",
        "kemps",
        "team reward per hand (+1 win, -1 loss, 0 no winner)",
        _kemps_teams,
        "teams of two: A plays both partners of one team and B the other "
        "team(s), each deal played once with A on every team",
    ),
    "werewolf": GameSpec(
        "Werewolf",
        "werewolf",
        "team reward per game (+10 win, -10 loss)",
        _werewolf_teams,
        "A controls every player of one team and B the other: each role deal "
        "played twice, A as the werewolves and A as the humans",
    ),
}


# =============================================================================
# Participants
# =============================================================================


class Participant(NamedTuple):
    name: str  # a METHODS name, a variant's name, "Heuristic" or "Random"
    checkpoints: list[dict]  # {run_dir, seed_index}; [{}] for the fixed ones
    policies: list[Policy]


def _run_config(run_dir: str) -> dict:
    return OmegaConf.to_container(
        OmegaConf.load(os.path.join(run_dir, "config.yaml")), resolve=True
    )


def _load_runs(name: str, method: Method, run_dirs: list[str], manifest: dict, env,
               stage: str) -> Participant:
    """The participant `name`: the checkpoints of `method` in run_dirs at one stage."""
    game, env_kwargs = manifest["game"], manifest.get("env_kwargs", {})
    checkpoints, policies = [], []
    for run_dir in run_dirs:
        config = _run_config(run_dir)
        if config["env_name"] != game or config.get("env_kwargs", {}) != env_kwargs:
            raise ValueError(
                f"{run_dir}: env {config['env_name']} {config.get('env_kwargs')} is not "
                f"the manifest's {game} {env_kwargs}"
            )
        if job_method(config["job_type"]) != method.job:
            raise ValueError(f"{run_dir}: job_type {config['job_type']} is not a {name} run")
        if config.get("sweep"):
            raise ValueError(f"{run_dir} is a sweep; give runs of one setting")
        for i in range(int(config["num_seeds"])):
            checkpoints.append({"run_dir": run_dir, "seed_index": i})
            policies.append(method.load(run_dir, config, env, stage, i))
    return Participant(name, checkpoints, policies)


def load_participants(manifest: dict, env, stage: str) -> list[Participant]:
    """The participants of the manifest at one stage, in table order."""
    runs, variants = manifest.get("runs", {}), manifest.get("variants", {})
    unknown = set(runs) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; known: {list(METHODS)}")
    taken = set(METHODS) | {"Heuristic", "Random"}
    for name, variant in variants.items():
        if name in taken:
            raise ValueError(f"variant {name!r} has the name of another participant")
        if variant["method"] not in METHODS:
            raise ValueError(
                f"variant {name!r}: unknown method {variant['method']!r}; known: {list(METHODS)}"
            )
    out = [
        _load_runs(name, method, runs[name], manifest, env, stage)
        for name, method in METHODS.items()
        if runs.get(name)
    ]
    out += [
        _load_runs(name, METHODS[variant["method"]], variant["runs"], manifest, env, stage)
        for name, variant in variants.items()
    ]
    out.append(Participant("Heuristic", [{}], [heuristic(GAMES[manifest["game"]].env_id, env)]))
    out.append(Participant("Random", [{}], [RANDOM]))
    return out


class Bank(NamedTuple):
    """Every checkpoint's policy, by kind: acts[k] plays kind k, whose
    checkpoints' params are stacked in stacks[k] (leading axis)."""

    acts: tuple
    stacks: tuple


def make_bank(policies: list[Policy]) -> tuple[Bank, np.ndarray]:
    """The bank of the policies and (N, 2) [kind, row in the kind's stack]
    of each."""
    kinds: dict = {}
    refs = []
    for p in policies:
        members = kinds.setdefault(p.kind, [])
        refs.append((list(kinds).index(p.kind), len(members)))
        members.append(p)
    acts = tuple(members[0].act for members in kinds.values())
    stacks = tuple(
        jax.tree_util.tree_map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]),
                               *[p.params for p in members])
        for members in kinds.values()
    )
    return Bank(acts, stacks), np.asarray(refs, dtype=np.int32)


def make_pairs(participants: list[Participant]) -> np.ndarray:
    """(P, 4) [row, col, a, b]: checkpoint a of participant row against
    checkpoint b of col, every pair of every cell (a != b on the diagonal
    when the participant has several checkpoints)."""
    pairs = []
    for r, pa in enumerate(participants):
        for c, pb in enumerate(participants):
            for a in range(len(pa.policies)):
                for b in range(len(pb.policies)):
                    if r == c and a == b and len(pa.policies) > 1:
                        continue
                    pairs.append((r, c, a, b))
    return np.asarray(pairs, dtype=np.int32)


# =============================================================================
# Playing
# =============================================================================


def _branch(act, k, params, obs, mask, key):
    return act(params[k], obs, mask, key)


def make_play_chunk(env, seating: Seating, acts: tuple, deals_per_unit: int) -> Callable:
    """jit(stacks, kind_a, kind_b, rows_a, rows_b, pair_keys, first_deals)
    -> (return, length), each (units, deals_per_unit, num_sides): unit u is
    deals first_deals[u] .. + deals_per_unit - 1 of the pair with key
    pair_keys[u], A the checkpoint at rows_a[u] of kind kind_a, B at
    rows_b[u] of kind kind_b. The kinds are scalars, the same for every unit
    of the chunk, so each decision runs only A's and B's networks."""
    parallel = is_parallel(env)
    n = env.num_agents
    branches = [functools.partial(_branch, act, k) for k, act in enumerate(acts)]

    def policy(kind, params, obs, mask, key):
        return lax.switch(kind, branches, params, obs, mask, key)

    def play_side(params_a, params_b, kind_a, kind_b, state0, obs0, env_key, side, action_key):
        a_seats = seating.controlled(state0, side)

        def body(carry):
            state, obs, _, returns, t = carry
            key_a, key_b = jax.random.split(jax.random.fold_in(action_key, t))
            mask = env.get_avail_actions(state)
            if parallel:  # every seat decides
                act_a = jax.vmap(lambda o, m, k: policy(kind_a, params_a, o, m, k))(
                    obs, mask, jax.random.split(key_a, n)
                )
                act_b = jax.vmap(lambda o, m, k: policy(kind_b, params_b, o, m, k))(
                    obs, mask, jax.random.split(key_b, n)
                )
                action = jnp.where(a_seats, act_a, act_b)
            else:  # the player to act
                act_a = policy(kind_a, params_a, obs, mask, key_a)
                act_b = policy(kind_b, params_b, obs, mask, key_b)
                action = jnp.where(a_seats[state.current_player_idx], act_a, act_b)
            state, obs, reward, _, done, _ = env.step_env(
                jax.random.fold_in(env_key, t), state, action
            )
            return state, obs, done, returns + reward, t + 1

        init = (state0, obs0, jnp.bool_(False), jnp.zeros((n,), jnp.float32), jnp.int32(0))
        _, _, _, returns, length = lax.while_loop(lambda c: ~c[2], body, init)
        a = a_seats.astype(jnp.float32)
        return (returns * a).sum() / a.sum(), length

    def play_deal(params_a, params_b, kind_a, kind_b, deal_key):
        reset_key, env_key, action_key = jax.random.split(deal_key, 3)
        state0, obs0 = env.reset(reset_key)
        sides = jnp.arange(seating.num_sides)
        return jax.vmap(
            lambda s: play_side(params_a, params_b, kind_a, kind_b, state0, obs0, env_key, s,
                                jax.random.fold_in(action_key, s))
        )(sides)

    def play_unit(stacks, kind_a, kind_b, row_a, row_b, pair_key, first_deal):
        def take(kind, row):
            return tuple(
                jax.tree_util.tree_map(lambda x: x[jnp.where(k == kind, row, 0)], stack)
                for k, stack in enumerate(stacks)
            )

        params_a, params_b = take(kind_a, row_a), take(kind_b, row_b)
        deals = first_deal + jnp.arange(deals_per_unit)
        keys = jax.vmap(lambda d: jax.random.fold_in(pair_key, d))(deals)
        return jax.vmap(lambda k: play_deal(params_a, params_b, kind_a, kind_b, k))(keys)

    return jax.jit(jax.vmap(play_unit, in_axes=(None, None, None, 0, 0, 0, 0)))


class Played(NamedTuple):
    ret: np.ndarray  # (P, deals, sides) A's return in every game
    length: np.ndarray  # (P, deals, sides) env steps
    seconds: float
    first_chunk_seconds: float  # compilation and the first chunk


def play_pairs(env, seating: Seating, bank: Bank, a_ref: np.ndarray, b_ref: np.ndarray,
               deals: int, seed: int, deals_per_unit: int, units_per_chunk: int,
               log=print) -> Played:
    """Plays `deals` deals of every pair p: A is a_ref[p] = [kind, row] of
    the bank, B b_ref[p]. Units (deals_per_unit deals of one pair) are
    batched units_per_chunk at a time, in chunks of one (kind of A, kind of
    B); the last chunk of a kind pair is padded with its last unit."""
    if deals % deals_per_unit:
        raise ValueError(f"deals {deals} is not a multiple of deals_per_unit {deals_per_unit}")
    play_chunk = make_play_chunk(env, seating, bank.acts, deals_per_unit)
    root = jax.random.PRNGKey(seed)
    num_units = deals // deals_per_unit
    num_pairs = len(a_ref)
    ret = np.zeros((num_pairs, deals, seating.num_sides), np.float32)
    length = np.zeros_like(ret, dtype=np.int32)
    groups: dict = {}
    for p in range(num_pairs):
        groups.setdefault((int(a_ref[p, 0]), int(b_ref[p, 0])), []).extend(
            (p, u) for u in range(num_units)
        )
    start, first_chunk_seconds = time.time(), None
    for (kind_a, kind_b), units in groups.items():
        for c in range(0, len(units), units_per_chunk):
            chunk = units[c : c + units_per_chunk]
            padded = chunk + [chunk[-1]] * (units_per_chunk - len(chunk))
            p_idx = np.array([p for p, _ in padded])
            t0 = time.time()
            r, l = play_chunk(
                bank.stacks,
                jnp.int32(kind_a),
                jnp.int32(kind_b),
                jnp.asarray(a_ref[p_idx, 1]),
                jnp.asarray(b_ref[p_idx, 1]),
                jax.vmap(lambda p: jax.random.fold_in(root, p))(jnp.asarray(p_idx)),
                jnp.asarray(np.array([u for _, u in padded]) * deals_per_unit, jnp.int32),
            )
            r, l = np.asarray(r), np.asarray(l)
            if first_chunk_seconds is None:
                first_chunk_seconds = time.time() - t0  # the first call compiles
            for k, (p, u) in enumerate(chunk):
                ret[p, u * deals_per_unit : (u + 1) * deals_per_unit] = r[k]
                length[p, u * deals_per_unit : (u + 1) * deals_per_unit] = l[k]
        log(f"  kinds ({kind_a}, {kind_b}): {len(units) // num_units} pairs, "
            f"{time.time() - start:.1f} s so far", flush=True)
    return Played(ret, length, time.time() - start, first_chunk_seconds)




# =============================================================================
# Statistics
# =============================================================================


def outcome_arrays(ret: np.ndarray) -> dict[str, np.ndarray]:
    """{metric: (P, deals, sides)} float64: A's return and win, loss, draw
    indicators of every game."""
    ret = ret.astype(np.float64)
    return {"return": ret, "win": (ret > 0) * 1.0, "loss": (ret < 0) * 1.0,
            "draw": (ret == 0) * 1.0}


def _mean_se(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard error over the last axis (independent draws)."""
    n = x.shape[-1]
    se = x.std(-1, ddof=1) / math.sqrt(n) if n > 1 else np.full(x.shape[:-1], np.nan)
    return x.mean(-1), se


def pair_stats(ret: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Per pair and metric: mean and se over the deals of the deal values
    (mean over the sides), and per side (P, sides) mean and se over the
    deals."""
    out = {}
    for name, x in outcome_arrays(ret).items():
        mean, se = _mean_se(x.mean(-1))
        side_mean, side_se = _mean_se(np.moveaxis(x, 1, -1))
        out[name] = {"mean": mean, "se": se, "side_mean": side_mean, "side_se": side_se}
    return out


def seed_bootstrap_se(grid: np.ndarray, same: bool, rng: np.random.Generator) -> float:
    """Bootstrap standard error of the mean of grid (n_a, n_b) of pair
    values (NaN where not played) over resamples of A's and B's
    checkpoints (independently; one resample for both when same). NaN when
    neither participant has several checkpoints."""
    n_a, n_b = grid.shape
    if n_a == 1 and n_b == 1:
        return float("nan")
    ia = rng.integers(0, n_a, (BOOTSTRAP_REPS, n_a))
    ib = ia if same else rng.integers(0, n_b, (BOOTSTRAP_REPS, n_b))
    sub = grid[ia[:, :, None], ib[:, None, :]].reshape(BOOTSTRAP_REPS, -1)
    played = np.isfinite(sub)
    # a resample of the diagonal can draw one checkpoint only: no pair, left out
    means = np.where(played, sub, 0.0).sum(1) / np.maximum(played.sum(1), 1)
    return float(np.std(means[played.any(1)], ddof=1))


def cell_stat(values: np.ndarray, ses: np.ndarray, grid_index: np.ndarray, shape: tuple,
              same: bool, rng) -> dict[str, float]:
    """{mean, ci95, ci95_games} of a cell from its pairs' values and game
    standard errors; grid_index (pairs, 2) the pairs' checkpoints (a, b)."""
    games_se = math.sqrt(np.sum(ses**2)) / len(values)
    grid = np.full(shape, np.nan)
    grid[grid_index[:, 0], grid_index[:, 1]] = values
    se = seed_bootstrap_se(grid, same, rng)
    return {
        "mean": float(values.mean()),
        # a bootstrap over few seeds can fall below the game noise it includes
        "ci95": Z95 * (max(se, games_se) if np.isfinite(se) else games_se),
        "ci95_games": Z95 * games_se,
    }


def make_cells(participants: list[Participant], pairs: np.ndarray, stats: dict,
               exact_pairs: dict[str, np.ndarray], seed: int, games_per_pair: int) -> list:
    rng = np.random.default_rng(seed)
    n = len(participants)
    num_sides = stats["return"]["side_mean"].shape[1]
    cells = [[None] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            sel = (pairs[:, 0] == r) & (pairs[:, 1] == c)
            shape = (len(participants[r].policies), len(participants[c].policies))
            index = pairs[sel][:, 2:]
            cell: dict[str, Any] = {"pairs": int(sel.sum()), "games": int(sel.sum()) * games_per_pair}
            by_side = {}
            for name in METRICS:
                st = stats[name]
                s = cell_stat(st["mean"][sel], st["se"][sel], index, shape, r == c, rng)
                cell[name] = s["mean"]
                cell[f"{name}_ci95"] = s["ci95"]
                cell[f"{name}_ci95_games"] = s["ci95_games"]
                by_side[name] = [
                    {k: v for k, v in cell_stat(st["side_mean"][sel, side], st["side_se"][sel, side],
                                                index, shape, r == c, rng).items()
                     if k != "ci95_games"}
                    for side in range(num_sides)
                ]
            cell["by_side"] = by_side
            for name, values in exact_pairs.items():
                cell[f"exact_{name}"] = float(values[sel].mean())
            cells[r][c] = cell
    return cells


def pair_records(pairs: np.ndarray, stats: dict, length: np.ndarray,
                 exact_pairs: dict[str, np.ndarray]) -> list[dict]:
    out = []
    for p, (r, c, a, b) in enumerate(pairs.tolist()):
        rec: dict[str, Any] = {"row": r, "col": c, "a": a, "b": b}
        for name in METRICS:
            rec[name] = float(stats[name]["mean"][p])
            rec[f"{name}_ci95"] = Z95 * float(stats[name]["se"][p])
        rec["mean_length"] = float(length[p].mean())
        rec["by_side"] = {name: stats[name]["side_mean"][p].tolist() for name in METRICS}
        for name, values in exact_pairs.items():
            rec[f"exact_{name}"] = float(values[p])
        out.append(rec)
    return out


def _z_summary(z: np.ndarray) -> dict[str, float]:
    z = np.abs(z[np.isfinite(z)])
    if not len(z):
        return {"count": 0}
    return {"count": int(len(z)), "mean_abs_z": float(z.mean()), "max_abs_z": float(z.max()),
            "share_abs_z_above_2": float((z > 2).mean()),
            "share_abs_z_above_3": float((z > 3).mean())}


def make_checks(participants: list[Participant], cells: list, stats: dict,
                exact_pairs: dict[str, np.ndarray], num_sides: int, games_per_pair: int) -> dict:
    """Random vs Random, the diagonal (z = return / ci95 * 1.96), the
    antisymmetry return(A, B) + return(B, A) of two-sided games (z in units
    of the cells' game noise) and sampled - exact per pair (z in units of
    the pair's se; of a rate, at least the binomial se of the exact rate
    over the pair's games, so that a rare event never seen is no outlier)."""
    n = len(participants)
    names = [p.name for p in participants]

    def z(x, ci):
        return x / (ci / Z95) if ci > 0 else float("nan")

    rr = cells[n - 1][n - 1]
    checks: dict[str, Any] = {
        "random_vs_random": {k: rr[k] for k in ("return", "return_ci95", "win", "loss", "draw")},
        "diagonal": [
            {"participant": names[r], "return": cells[r][r]["return"],
             "return_ci95": cells[r][r]["return_ci95"],
             "z_return": z(cells[r][r]["return"], cells[r][r]["return_ci95_games"]),
             "win_minus_loss": cells[r][r]["win"] - cells[r][r]["loss"]}
            for r in range(n)
        ],
    }
    if num_sides == 2:
        anti = []
        for r in range(n):
            for c in range(r + 1, n):
                x, y = cells[r][c], cells[c][r]
                ci = math.hypot(x["return_ci95_games"], y["return_ci95_games"])
                anti.append({"a": names[r], "b": names[c], "sum": x["return"] + y["return"],
                             "z": z(x["return"] + y["return"], ci)})
        checks["antisymmetry"] = {
            **_z_summary(np.array([v["z"] for v in anti])), "cells": anti
        }
    if exact_pairs:
        out = {}
        for name, values in exact_pairs.items():
            diff = stats[name]["mean"] - values
            se = stats[name]["se"]
            if name != "return":
                se = np.maximum(se, np.sqrt(np.clip(values * (1 - values), 0, None) / games_per_pair))
            total_se = math.sqrt(np.sum(se**2)) / len(diff)
            total = diff.mean() / total_se if total_se > 0 else float("nan")
            # a pair without noise (deterministic policies) must match exactly
            with np.errstate(divide="ignore", invalid="ignore"):
                pair_z = np.where(se > 0, diff / se, np.where(np.abs(diff) < 1e-6, 0.0, np.inf))
            out[name] = {**_z_summary(pair_z), "mean_diff": float(diff.mean()),
                         "z_mean_diff": float(total)}
        checks["exact"] = out
    return checks


# =============================================================================
# Exact values
# =============================================================================


def exact_pair_values(game: X.ExactGame | None, policies: list[Policy], a_glob, b_glob,
                      seed: int) -> tuple[dict[str, np.ndarray], int | None]:
    """{metric: (P,)} exact values of the pairs (empty without an exact
    evaluation) and the draws of estimated tables (None if none)."""
    if game is None:
        return {}, None
    draws = X.table_draws(len(game.obs))
    key = jax.random.PRNGKey(seed)
    tables = np.stack([
        X.policy_table(game, p, jax.random.fold_in(key, i), draws)
        for i, p in enumerate(policies)
    ])
    outcomes = game.outcomes(tables)
    estimated = any(p.probs is None for p in policies)
    return {k: v[a_glob, b_glob] for k, v in outcomes.items()}, (draws if estimated else None)


# =============================================================================
# Output
# =============================================================================


def _nan_to_none(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan_to_none(v) for v in x]
    return x


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(result: dict) -> str:
    """The tables of a result (rows A, columns B)."""
    names = [p["name"] for p in result["participants"]]
    cells = result["cells"]
    draws = any(cells[r][c]["draw"] > 0 for r in range(len(names)) for c in range(len(names)))
    lines = [
        f"# {result['name']} head-to-head, {result['stage']} checkpoints",
        "",
        f"Row A against column B, from A's point of view: mean return ({result['units']}) "
        f"± 95% CI over seeds, and A's win rate" + (" (W) and draw rate (D)" if draws else " (W)")
        + f". {result['deals_per_pair']} deals per checkpoint pair, {result['mirroring']}.",
        "",
    ]

    def table(value, ci, win, draw):
        out = ["| A \\ B | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for r, name in enumerate(names):
            row = []
            for c in range(len(names)):
                cell = f"{value(r, c):+.3f} ± {ci(r, c):.3f} (W {_pct(win(r, c))}"
                if draws:
                    cell += f", D {_pct(draw(r, c))}"
                row.append(cell + ")")
            out.append(f"| {name} | " + " | ".join(row) + " |")
        return out

    lines += table(lambda r, c: cells[r][c]["return"], lambda r, c: cells[r][c]["return_ci95"],
                   lambda r, c: cells[r][c]["win"], lambda r, c: cells[r][c]["draw"])
    if result["game"] == "werewolf":
        for side, label in enumerate(result["sides"]):
            side_of = lambda m: lambda r, c: cells[r][c]["by_side"][m][side]["mean"]  # noqa: E731
            lines += ["", f"## A as the {label}", ""]
            lines += table(side_of("return"),
                           lambda r, c: cells[r][c]["by_side"]["return"][side]["ci95"],
                           side_of("win"), side_of("draw"))
    return "\n".join(lines) + "\n"


def evaluate_stage(manifest: dict, stage: str, deals: int, seed: int, deals_per_unit: int,
                   units_per_chunk: int, log=print) -> tuple[dict, Played, np.ndarray]:
    """The head-to-head of one stage: (result as in the module docstring,
    the games played, the pairs)."""
    game = manifest["game"]
    spec = GAMES[game]
    env = make(spec.env_id, **manifest.get("env_kwargs", {}))
    seating, side_names = spec.sides(env)
    participants = load_participants(manifest, env, stage)
    policies = [p for part in participants for p in part.policies]
    offsets = np.cumsum([0] + [len(p.policies) for p in participants])
    pairs = make_pairs(participants)
    a_glob = offsets[pairs[:, 0]] + pairs[:, 2]
    b_glob = offsets[pairs[:, 1]] + pairs[:, 3]
    bank, refs = make_bank(policies)
    log(f"{spec.name} ({stage}): " + ", ".join(f"{p.name} x{len(p.policies)}" for p in participants)
        + f"; {len(bank.acts)} policy kinds, {len(pairs)} pairs x {deals} deals x "
        f"{seating.num_sides} sides", flush=True)
    played = play_pairs(env, seating, bank, refs[a_glob], refs[b_glob], deals, seed,
                        deals_per_unit, units_per_chunk, log)
    exact_pairs, draws = exact_pair_values(
        X.exact_game(spec.env_id, env), policies, a_glob, b_glob, seed
    )
    stats = pair_stats(played.ret)
    games_per_pair = deals * seating.num_sides
    cells = make_cells(participants, pairs, stats, exact_pairs, seed, games_per_pair)
    games = len(pairs) * games_per_pair
    result = {
        "game": game,
        "name": spec.name,
        "env_id": spec.env_id,
        "env_kwargs": manifest.get("env_kwargs", {}),
        "stage": stage,
        "units": spec.units,
        "sides": side_names,
        "mirroring": spec.mirroring,
        "deals_per_pair": deals,
        "games_per_pair": games_per_pair,
        "seed": seed,
        "participants": [{"name": p.name, "checkpoints": p.checkpoints} for p in participants],
        "pairs": pair_records(pairs, stats, played.length, exact_pairs),
        "cells": cells,
        "exact": {"available": bool(exact_pairs), "table_draws": draws},
        "checks": make_checks(participants, cells, stats, exact_pairs, seating.num_sides,
                              games_per_pair),
        "timing": {"seconds": played.seconds, "games": games,
                   "games_per_second": games / played.seconds,
                   "first_chunk_seconds": played.first_chunk_seconds},
        "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return _nan_to_none(result), played, pairs


def write_outputs(result: dict, played: Played, pairs: np.ndarray, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{result['game']}_{result['stage']}")
    with open(base + ".json", "w") as f:
        json.dump(result, f, indent=1, allow_nan=False)
    with open(base + ".md", "w") as f:
        f.write(markdown(result))
    np.savez_compressed(base + ".npz", ret=played.ret, length=played.length, pairs=pairs)
    return base


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifest", help="JSON: game, env_kwargs, runs {method: [run_dir]}")
    parser.add_argument("out_dir")
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    parser.add_argument("--deals", type=int, default=1000, help="deals per checkpoint pair")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deals-per-unit", type=int, default=125)
    parser.add_argument("--units-per-chunk", type=int, default=128)
    args = parser.parse_args(argv)
    with open(args.manifest) as f:
        manifest = json.load(f)
    for stage in args.stages:
        result, played, pairs = evaluate_stage(
            manifest, stage, args.deals, args.seed, args.deals_per_unit, args.units_per_chunk
        )
        base = write_outputs(result, played, pairs, args.out_dir)
        t = result["timing"]
        print(f"  {t['games']} games in {t['seconds']:.1f} s ({t['games_per_second']:.0f} games/s); "
              f"wrote {base}.{{json,md,npz}}", flush=True)
        rr = result["checks"]["random_vs_random"]
        print(f"  Random vs Random: return {rr['return']:+.4f} ± {rr['return_ci95']:.4f}, "
              f"W/L/D {rr['win']:.3f}/{rr['loss']:.3f}/{rr['draw']:.3f}", flush=True)
        for name, v in result["checks"].get("exact", {}).items():
            print(f"  sampled - exact {name}: {v}", flush=True)


if __name__ == "__main__":
    main()
