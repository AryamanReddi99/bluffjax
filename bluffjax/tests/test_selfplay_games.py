"""Self-play PPO, PQN and MMD (bluffjax/examples/{ppo,pqn,mmd}_common.py on
selfplay_common.py) on the games without an exact evaluation: Limit and
No-Limit Hold'em, 5-Card Draw, 7-Card Stud, Bluff, Werewolf (turn-based,
AECEnv) and Kemps (simultaneous moves, ParallelEnv).

- Every per-game script's config (config_{ppo,pqn,mmd}.yaml beside it), run
  with its game and algorithm through selfplay_common.run on a tiny budget:
  the run directory holds config.yaml, sweep.json, results.jsonl and exactly
  the documented half/ and full/ checkpoints, which load strictly and
  differ; one record per update and instance with env_steps and the game/
  metrics of the game; the evaluation against random exactly every
  compare_interval updates and after the last one. Bluff, cut off at a short
  horizon, logs truncated games.
- The configs: the method's Leduc Hold'em settings in every game, but for
  vf_clip, env_name, env_kwargs, job_type and save_dir.
- Team games: in self-play rollouts of Werewolf and Kemps, every decision of
  a game that ended is credited (GAE with gamma = lambda = 1 and zero values)
  with its player's team's reward, the same for all partners, dead Werewolf
  players included.
- The evaluation against random: the learner's seats (one rotating seat;
  Werewolf: one whole team, alternating) and its return.
- Every turn-based game draws its first player at random.
"""

import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples import selfplay_common as SC
from bluffjax.examples.bluff import bluff_mmd, bluff_ppo, bluff_pqn
from bluffjax.examples.five_card_draw import (
    five_card_draw_mmd,
    five_card_draw_ppo,
    five_card_draw_pqn,
)
from bluffjax.examples.HUL import hul_mmd, hul_ppo, hul_pqn
from bluffjax.examples.HUNL import hunl_mmd, hunl_ppo, hunl_pqn
from bluffjax.examples.kemps import kemps_mmd, kemps_ppo, kemps_pqn
from bluffjax.examples.mmd_common import MMD
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.run_utils import load_params, read_results
from bluffjax.examples.seven_card_stud import (
    seven_card_stud_mmd,
    seven_card_stud_ppo,
    seven_card_stud_pqn,
)
from bluffjax.examples.werewolf import werewolf_mmd, werewolf_ppo, werewolf_pqn
from bluffjax.utils.paths import register_resolvers

ALGOS = {"ppo": PPO, "pqn": PQN, "mmd": MMD}
# game: (example folder, Game constructor, its ppo, pqn and mmd scripts)
GAMES = {
    "hul": ("HUL", SC.hul_game, (hul_ppo, hul_pqn, hul_mmd)),
    "hunl": ("HUNL", SC.hunl_game, (hunl_ppo, hunl_pqn, hunl_mmd)),
    "five_card_draw": (
        "five_card_draw", SC.five_card_draw_game,
        (five_card_draw_ppo, five_card_draw_pqn, five_card_draw_mmd),
    ),
    "seven_card_stud": (
        "seven_card_stud", SC.seven_card_stud_game,
        (seven_card_stud_ppo, seven_card_stud_pqn, seven_card_stud_mmd),
    ),
    "bluff": ("bluff", SC.bluff_game, (bluff_ppo, bluff_pqn, bluff_mmd)),
    "kemps": ("kemps", SC.kemps_game, (kemps_ppo, kemps_pqn, kemps_mmd)),
    "werewolf": ("werewolf", SC.werewolf_game, (werewolf_ppo, werewolf_pqn, werewolf_mmd)),
}
PAIRS = [(g, a) for g in GAMES for a in ALGOS]
U, ENVS = 5, 8  # updates (half after 2), envs
# env steps per update: Werewolf games take up to ~130 steps
STEPS = {"werewolf": 32}
BLUFF_HORIZON = 12  # cuts off every Bluff game, in training and evaluation
COMPARE_UPDATES = {0, 2, 4}  # compare_interval 2 and the last update


def _config(folder: str, name: str):
    """config_{name}.yaml of an example folder, without its hydra section."""
    register_resolvers()
    path = os.path.join(os.path.dirname(SC.__file__), folder, f"config_{name}.yaml")
    config = OmegaConf.load(path)
    if "hydra" in config:
        del config["hydra"]
    return config


def _env(game: str):
    """The game's env with its script configs' env_kwargs."""
    env_kwargs = OmegaConf.to_container(_config(GAMES[game][0], "ppo")["env_kwargs"])
    return GAMES[game][1]({"env_kwargs": env_kwargs}).env


def _overrides(game: str, algo: str, tmp_path) -> list[str]:
    steps = STEPS.get(game, 8)
    out = [
        "wandb=false", "num_seeds=2", f"num_timesteps={U * ENVS * steps}",
        f"num_envs={ENVS}", f"num_steps_per_env_per_update={steps}", "num_epochs=1",
        "num_minibatches=2", "fc_dim_size=16", "compare=true", "compare_episodes=4",
        "compare_interval=2", f"save_dir={tmp_path}/runs", "save_checkpoints=true",
        "seed=0", "lr=3e-3",
    ]
    if game == "bluff":
        out.append(f"env_kwargs.horizon={BLUFF_HORIZON}")
    if algo == "pqn":
        out.append("optimizer=adam")
    if algo == "mmd":
        out += ["magnet=moving", "magnet_lr=0.5"]
    return out


def _max_diff(a, b) -> float:
    leaves = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in leaves)


@pytest.mark.parametrize("game, algo", PAIRS, ids=[f"{g}_{a}" for g, a in PAIRS])
def test_script_run(tmp_path, game, algo):
    folder, make_game, scripts = GAMES[game]
    mod = scripts[list(ALGOS).index(algo)]
    assert os.path.dirname(mod.__file__).endswith(folder)
    algorithm = ALGOS[algo]
    config = _config(folder, algo)
    config.merge_with_dotlist(_overrides(game, algo, tmp_path))
    run_dir = SC.run(OmegaConf.to_container(config, resolve=True), make_game, algorithm)
    prefix = os.path.basename(mod.__file__)[: -len(f"_{algo}.py")]
    assert glob.glob(f"{tmp_path}/runs/{prefix}_{algo}_*") == [run_dir]
    config = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "config.yaml")))
    assert (config["num_update_steps"], config["half_update_steps"]) == (U, 2)
    names = ["q_network"] if algo == "pqn" else ["policy"]
    if algo == "mmd":
        names.append("magnet")
    found = {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir) for f in files
    }
    assert found == {"config.yaml", "sweep.json", "results.jsonl"} | {
        f"{stage}/{n}_{i}.msgpack" for stage in ("half", "full") for n in names
        for i in range(2)
    }

    cfg = SC.prepare_config(dict(config))
    g = make_game(cfg)
    game_metrics = {f"game/{n}" for n in g.step_metrics.rate_names}
    records = read_results(run_dir)
    assert len(records) == 2 * U
    steps = config["num_steps_per_env_per_update"]
    for r in records:
        u = r["update_step"]
        assert r["env_steps"] == (u + 1) * ENVS * steps
        assert game_metrics <= set(r)
        assert not any(k.startswith("exploitability") for k in r)
        assert ("win_rate_vs_random" in r) == (u in COMPARE_UPDATES)
        if u in COMPARE_UPDATES:
            total = r["win_rate_vs_random"] + r["loss_rate_vs_random"] + r["draw_rate_vs_random"]
            assert total == pytest.approx(1.0)
            assert r["avg_episode_length_vs_random"] >= 1
            if game == "werewolf":
                assert r["learner_werewolf_frac_vs_random"] == 0.5
                assert r["draw_rate_vs_random"] == 0.0
                assert {"werewolf_win_rate_vs_random", "human_win_rate_vs_random"} <= set(r)
            if game == "bluff":  # every game cut off at the horizon: a draw
                assert r["draw_rate_vs_random"] == 1.0
                assert r["avg_episode_length_vs_random"] == BLUFF_HORIZON
    assert sum(r["episodes_completed"] for r in records) > 0
    truncated = [r["episodes_truncated_frac"] for r in records if r["episodes_completed"]]
    if game == "bluff":
        assert all(t == 1.0 for t in truncated)
    else:
        assert all(t == 0.0 for t in truncated)

    # checkpoints: strict loading, the half and full networks differ
    alg = algorithm(cfg, g.env)
    obs = jnp.zeros((g.env.obs_dim,))
    template = alg.network.init(jax.random.PRNGKey(3), obs)
    for i in range(2):
        for n in names:
            half, full = (
                load_params(os.path.join(run_dir, stage, f"{n}_{i}.msgpack"), template)
                for stage in ("half", "full")
            )
            assert _max_diff(half, full) > 1e-6
    with pytest.raises(ValueError):
        wrong = type(alg.network)(action_dim=g.env.num_actions, hidden_dim=8)
        load_params(os.path.join(run_dir, "full", f"{names[0]}_0.msgpack"),
                    wrong.init(jax.random.PRNGKey(0), obs))


@pytest.mark.parametrize("game", list(GAMES))
def test_configs_are_leducs(game):
    """The method's settings are Leduc Hold'em's; only the env, for PPO and
    MMD vf_clip, and the game's overrides of the frozen settings differ."""
    from bluffjax.benchmarking.tuning.freeze import GAME_OVERRIDES

    nfsp = _config(GAMES[game][0], "ppo_nfsp")
    for algo in ALGOS:
        mine = OmegaConf.to_container(_config(GAMES[game][0], algo), resolve=False)
        leduc = OmegaConf.to_container(_config("leduc", algo), resolve=False)
        differ = {k for k in set(mine) | set(leduc) if mine.get(k) != leduc.get(k)}
        expected = {"env_name", "env_kwargs", "job_type", "save_dir", "exact_eval_interval"}
        if algo != "pqn":
            expected.add("vf_clip")
        expected |= set(GAME_OVERRIDES.get((algo, GAMES[game][0]), {}))
        assert differ == expected, differ
        assert mine["env_kwargs"] == OmegaConf.to_container(nfsp["env_kwargs"])
        assert mine["num_timesteps"] == 1e9 and mine["wandb"] is False
    if game == "bluff":
        assert mine["env_kwargs"]["horizon"] == 5000


def _random_rollout(env, num_envs: int, num_steps: int, rng):
    """Self-play rollout of uniformly random legal play with env.step
    (auto-reset): the Transition fields the targets read, the states before
    every step and the state after the last."""
    parallel = SC.is_parallel(env)
    rng, rng_reset = jax.random.split(rng)
    state, _ = jax.vmap(env.reset)(jax.random.split(rng_reset, num_envs))

    def step(carry, unused):
        state, rng = carry
        rng, rng_act, rng_step = jax.random.split(rng, 3)
        mask = jax.vmap(env.get_avail_actions)(state)
        action = SC.sample_random_legal(mask, rng_act)
        next_state, _, reward, absorbing, done, _ = jax.vmap(env.step)(
            jax.random.split(rng_step, num_envs), state, action
        )
        tr = SC.Transition(
            obs=None, action_mask=None, action=None, aux={}, reward=reward, done=done,
            truncated=done[:, None] & ~absorbing,
            player=None if parallel else state.current_player_idx,
            game_return=None, game_length=None, game_counts={},
        )
        return (next_state, rng), (tr, state)

    (last, _), (tr, states) = jax.lax.scan(step, (state, rng), None, num_steps)
    return tr, states, last


@pytest.mark.parametrize("game", ["werewolf", "kemps"])
def test_team_reward_credit(game):
    """With gamma = lambda = 1 and zero values, the advantage of a decision
    is what its player collects until the game ends: its team's reward,
    paid alike to every partner (to dead Werewolf players too)."""
    num_envs, num_steps = 16, 300
    env = _env(game)
    parallel = SC.is_parallel(env)
    tr, states, last = _random_rollout(env, num_envs, num_steps, jax.random.PRNGKey(0))
    shape = tr.done.shape + ((env.num_agents,) if parallel else ())
    rollout = SC.Rollout(
        tr=tr, last_obs=None, last_mask=None,
        last_player=None if parallel else last.current_player_idx,
    )
    zeros = jnp.zeros(shape)
    adv, _, valid = SC.gae(parallel, rollout, zeros, zeros[0], 1.0, 1.0)
    adv, valid = np.asarray(adv), np.asarray(valid)
    reward, done = np.asarray(tr.reward), np.asarray(tr.done)
    truncated = np.asarray(tr.truncated).any(-1)
    if parallel:
        team = np.asarray(env.team)
    else:
        roles = np.asarray(states.roles)
        players = np.asarray(tr.player)
        alive = np.asarray(states.alive)
    checked = dead = 0
    for n in range(num_envs):
        ends = np.flatnonzero(done[:, n])
        for t in range(num_steps):
            later = ends[ends >= t]
            if len(later) == 0:  # the game goes on after the rollout
                continue
            end = later[0]
            ended = not truncated[end, n]
            final = reward[end, n]
            if parallel:
                for p in range(env.num_agents):
                    assert valid[t, n, p] == ended
                    if ended:
                        assert adv[t, n, p] == pytest.approx(final[p])
                        assert np.all(final[team == team[p]] == final[p])
                        checked += 1
            else:
                p = players[t, n]
                assert valid[t, n] and ended  # every Werewolf game has a winner
                assert adv[t, n] == pytest.approx(final[p])
                werewolf = roles[t, n] == WEREWOLF
                assert np.all(final[werewolf == werewolf[p]] == final[p])
                assert abs(final[p]) == 10.0
                checked += 1
                dead += int(not alive[end, n, p])  # p was dead when its team won or lost
    assert checked > 100
    if not parallel:
        assert dead > 0


def test_evaluation_seats():
    """one_seat_vs_random: one learner seat per game, rotating; Werewolf:
    every player of one team, alternating; the learner's return is its
    seats' (a team's members are paid alike)."""
    rng = jax.random.PRNGKey(1)
    hul = SC.hul_game({"env_kwargs": {"num_agents": 2}}).env
    bluff = SC.bluff_game({"env_kwargs": {"num_agents": 3, "horizon": 500}}).env
    for env in (hul, bluff):
        n = env.num_agents

        def sides(rng, states, n=n):
            return SC.rotating_seats(rng, states.current_player_idx.shape[0], n)

        games = SC.play_seat_games(
            env, SC._act_random, None, SC._act_random, None, sides, 12, rng
        )
        seat = np.asarray(games.seats).argmax(-1)
        assert np.all(np.asarray(games.seats).sum(-1) == 1)
        np.testing.assert_array_equal(seat, (seat[0] + np.arange(12)) % n)
        result = games.result()
        np.testing.assert_allclose(
            result.ret, np.asarray(games.returns)[np.arange(12), seat]
        )
        np.testing.assert_allclose(np.asarray(games.returns).sum(-1), 0.0, atol=1e-5)

    ww = SC.werewolf_game({"env_kwargs": {"num_agents": 8, "num_werewolves": 2}})
    metrics = jax.jit(lambda r: ww.vs_random(SC._act_random, None, 16, r))(rng)
    assert float(metrics["learner_werewolf_frac_vs_random"]) == 0.5
    assert float(metrics["draw_rate_vs_random"]) == 0.0
    assert abs(float(metrics["avg_return_vs_random"])) <= 10.0
    games = SC.play_seat_games(
        ww.env, SC._act_random, None, SC._act_random, None,
        lambda r, s: (s.roles == WEREWOLF) == (jnp.arange(16) % 2 == 0)[:, None],
        16, rng,
    )
    seats, returns = np.asarray(games.seats), np.asarray(games.returns)
    ret = np.asarray(games.result().ret)
    for g in range(16):  # the learner's team, paid alike: +10 or -10
        assert set(returns[g, seats[g]]) == {ret[g]}
        assert abs(ret[g]) == 10.0


@pytest.mark.parametrize(
    "game", ["hul", "hunl", "five_card_draw", "seven_card_stud", "bluff", "werewolf"]
)
def test_random_first_player(game):
    env = _env(game)
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 256))
    first = np.asarray(states.current_player_idx)
    if game == "werewolf":  # the first to act is the doctor, dealt at random
        assert len(set(first)) == env.num_agents
    else:
        assert set(first) == set(range(env.num_agents))
