"""Self-play PPO, PQN and MMD (bluffjax/examples/{ppo,pqn,mmd}_common.py on
selfplay_common.py) and their per-game scripts for Kuhn Poker, Leduc Hold'em
(turn-based, AECEnv) and Goofspiel (simultaneous moves, ParallelEnv).

- Every per-game script's config (config_{ppo,pqn,mmd}.yaml beside it), run
  with its game and algorithm through selfplay_common.run on a tiny budget: the
  run directory holds config.yaml, sweep.json, results.jsonl and exactly the
  documented half/ and full/ checkpoints, which load strictly; one record per
  update and instance with update_step, env_steps and the hp/ values; the
  evaluation against random exactly every compare_interval updates and after
  the last one, the exact evaluation exactly every exact_eval_interval
  updates and after the last one; the exploitability logged after update
  half_update_steps - 1 and after the last update is that of the half and
  full checkpoints; the same run stopped after half_update_steps updates has
  the half checkpoint's networks.
- Sweeps: the grid in product order with the seeds innermost, unknown keys
  refused; in a vmapped run of a 2-point grid x 2 seeds the swept value is
  the instance's (logged schedules), the same seed starts from the same
  rollout and training differs between grid points.
- per_player_gae / per_player_q_lambda_targets on a game cut off at the
  horizon: every player's last decision in it is invalid and the earlier
  decisions bootstrap from it without the trace.
- MMD: the uniform magnet's KL is log |A| - H, the moving magnet follows the
  policy at magnet_lr once per update, the sqrt schedule's coefficients.
"""

import glob
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from bluffjax.examples import selfplay_common as SC
from bluffjax.examples.goofspiel import goofspiel_mmd, goofspiel_ppo, goofspiel_pqn
from bluffjax.examples.kuhn import kuhn_mmd, kuhn_ppo, kuhn_pqn
from bluffjax.examples.leduc import leduc_mmd, leduc_ppo, leduc_pqn
from bluffjax.examples.mmd_common import MMD, masked_log_softmax
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.pqn_common import PQN
from bluffjax.examples.run_utils import ResultsLog, load_params, read_results
from bluffjax.utils.paths import register_resolvers

U, ENVS, STEPS = 5, 8, 8  # updates (half after 2), envs, steps per update
SCRIPTS = {
    ("kuhn", "ppo"): (kuhn_ppo, SC.kuhn_game, PPO),
    ("kuhn", "pqn"): (kuhn_pqn, SC.kuhn_game, PQN),
    ("kuhn", "mmd"): (kuhn_mmd, SC.kuhn_game, MMD),
    ("leduc", "ppo"): (leduc_ppo, SC.leduc_game, PPO),
    ("leduc", "pqn"): (leduc_pqn, SC.leduc_game, PQN),
    ("leduc", "mmd"): (leduc_mmd, SC.leduc_game, MMD),
    ("goofspiel", "ppo"): (goofspiel_ppo, SC.goofspiel_game, PPO),
    ("goofspiel", "pqn"): (goofspiel_pqn, SC.goofspiel_game, PQN),
    ("goofspiel", "mmd"): (goofspiel_mmd, SC.goofspiel_game, MMD),
}
EXACT_UPDATES = {0, 3, 4}  # exact_eval_interval 3 and the last update
COMPARE_UPDATES = {0, 2, 4}  # compare_interval 2 and the last update


def _overrides(game: str, algo: str, tmp_path) -> list[str]:
    out = [
        "wandb=false", "num_seeds=2", f"num_timesteps={U * ENVS * STEPS}",
        f"num_envs={ENVS}", f"num_steps_per_env_per_update={STEPS}", "num_epochs=1",
        "num_minibatches=2", "fc_dim_size=16", "exact_eval_interval=3",
        "compare=true", "compare_episodes=4", "compare_interval=2",
        f"save_dir={tmp_path}/runs",
        "save_checkpoints=true", "seed=0", "lr=3e-3", "lr_final_frac=0.5",
    ]
    if game == "goofspiel":
        out.append("env_kwargs.num_cards=4")
    if algo == "pqn":
        out.append("optimizer=adam")  # RAdam's warm-up barely moves the networks
    if algo == "mmd":
        out += ["magnet=moving", "magnet_lr=0.5"]
    return out


def _max_diff(a, b) -> float:
    leaves = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in leaves)


def _exploitability(game: SC.Game, algo: SC.Algorithm, params) -> float:
    obs, legal = game.exact.inputs(game.exact.tables)
    probs = algo.eval_probs(params, obs, legal)
    if game.exact.host_metrics is not None:
        return game.exact.host_metrics(np.asarray(probs, np.float64))["exploitability"]
    return float(game.exact.device_metrics(game.exact.tables, probs)["exploitability"])


@pytest.mark.parametrize("game, algo", list(SCRIPTS), ids=[f"{g}_{a}" for g, a in SCRIPTS])
def test_script_run(tmp_path, game, algo):
    mod, make_game, algorithm = SCRIPTS[game, algo]
    register_resolvers()
    path = os.path.join(os.path.dirname(mod.__file__), f"config_{algo}.yaml")
    config = OmegaConf.load(path)
    del config["hydra"]
    config.merge_with_dotlist(_overrides(game, algo, tmp_path))
    run_dir = SC.run(OmegaConf.to_container(config, resolve=True), make_game, algorithm)
    assert glob.glob(f"{tmp_path}/runs/{game}_{algo}_*") == [run_dir]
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
    insts = json.load(open(os.path.join(run_dir, "sweep.json")))
    assert [i["hp/seed"] for i in insts] == [0, 1]

    records = read_results(run_dir)
    assert len(records) == 2 * U
    for r in records:
        u = r["update_step"]
        assert r["env_steps"] == (u + 1) * ENVS * STEPS
        assert r["hp/lr"] == pytest.approx(3e-3)
        assert r["episodes_completed"] > 0 and r["ep_length_avg"] >= 1
        assert r["episodes_truncated_frac"] == 0.0
        assert ("exploitability" in r) == (u in EXACT_UPDATES)
        assert ("value_vs_random" in r) == (u in EXACT_UPDATES)
        assert ("magnet_exploitability" in r) == (algo == "mmd" and u in EXACT_UPDATES)
        assert ("win_rate_vs_random" in r) == (u in COMPARE_UPDATES)
        if u in COMPARE_UPDATES:
            total = r["win_rate_vs_random"] + r["loss_rate_vs_random"] + r["draw_rate_vs_random"]
            assert total == pytest.approx(1.0)
        if game == "goofspiel":
            assert "game/bid_entropy" in r
        else:  # the policy table's metrics, with the exact evaluation
            assert any(k.startswith("game/") for k in r) == (u in EXACT_UPDATES)
        # the learning rate after (u + 1) updates of 2 gradient steps
        left = 1 - (u + 1) * 2 / (U * 2)
        assert r["lr"] == pytest.approx(3e-3 * (0.5 + 0.5 * left), rel=1e-5)

    # checkpoints: strict loading; the logged exploitability is theirs
    cfg = SC.prepare_config(dict(config))
    g = make_game(cfg)
    alg = algorithm(cfg, g.env)
    obs = jnp.zeros((g.env.obs_dim,))
    template = alg.network.init(jax.random.PRNGKey(3), obs)
    loaded = {
        (stage, n, i): load_params(os.path.join(run_dir, stage, f"{n}_{i}.msgpack"), template)
        for stage in ("half", "full") for n in names for i in range(2)
    }
    with pytest.raises(ValueError):
        wrong = type(alg.network)(action_dim=g.env.num_actions, hidden_dim=8)
        load_params(os.path.join(run_dir, "full", f"{names[0]}_0.msgpack"),
                    wrong.init(jax.random.PRNGKey(0), obs))
    by_key = {(r["seed_index"], r["update_step"]): r for r in records}
    for i in range(2):
        # update 3 is the exact evaluation after the 4th update; the half
        # checkpoint is after update 1 (not evaluated), the full one after 4
        full = loaded["full", names[0], i]
        assert by_key[i, U - 1]["exploitability"] == pytest.approx(
            _exploitability(g, alg, full), abs=1e-4
        )
        if algo == "mmd":
            assert by_key[i, U - 1]["magnet_exploitability"] == pytest.approx(
                _exploitability(g, alg, loaded["full", "magnet", i]), abs=1e-4
            )
        assert _max_diff(loaded["half", names[0], i], full) > 1e-5

    # the same run stopped after half_update_steps updates: the half networks
    logs = SC.Logs()
    logs.results = ResultsLog(str(tmp_path))
    train = SC.make_train(cfg, g, alg, logs)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    tables = g.exact.tables
    state = jax.jit(
        jax.vmap(lambda r, s: train(r, s, {}, tables, num_updates=2))
    )(keys, jnp.arange(2))
    jax.effects_barrier()
    for i in range(2):
        nets = alg.checkpoints(
            jax.tree_util.tree_map(lambda x: x[i], state.train_state.params),
            jax.tree_util.tree_map(lambda x: x[i], state.extra),
        )
        for n in names:
            assert _max_diff(loaded["half", n, i], nets[n]) < 1e-6


def test_instances_grid():
    config = {"lr": 1e-3, "ent_coef": 0.1, "gamma": 1.0, "num_seeds": 2,
              "sweep": {"lr": [1e-4, 1e-3], "ent_coef": [0.0, 0.5, 1.0]}}
    insts = SC.instances(config, ("lr", "ent_coef", "gamma"))
    assert len(insts) == 2 * 3 * 2
    assert [(i["hp/lr"], i["hp/ent_coef"], i["hp/seed"]) for i in insts[:4]] == [
        (1e-4, 0.0, 0), (1e-4, 0.0, 1), (1e-4, 0.5, 0), (1e-4, 0.5, 1),
    ]
    assert insts[-1]["hp/grid_index"] == 5 and insts[-1]["hp/lr"] == 1e-3
    assert all(i["hp/gamma"] == 1.0 for i in insts)
    with pytest.raises(ValueError):
        SC.instances({**config, "sweep": {"num_epochs": [1, 2]}}, ("lr",))


def _goofspiel_config(**kw):
    config = dict(
        num_timesteps=4 * 16 * 4, num_envs=16, num_steps_per_env_per_update=4,
        num_epochs=2, num_minibatches=2, lr=1e-3, lr_final_frac=0.5, gamma=1.0,
        gae_lambda=0.95, clip_eps=0.2, vf_clip=4.0, ent_coef=0.1, ent_final_frac=0.0,
        vf_coef=1.0, max_grad_norm=0.5, fc_dim_size=16, sweep=None, num_seeds=2,
        seed=0, env_kwargs={"num_agents": 2, "num_cards": 4}, exact_eval_interval=3,
        compare=False, compare_episodes=4, compare_interval=1,
    )
    config.update(kw)
    return SC.prepare_config(config)


def _sweep_run(config, algorithm, tmp_path):
    game = SC.goofspiel_game(config)
    algo = algorithm(config, game.env)
    logs = SC.Logs()
    logs.instances = SC.instances(config, algo.SWEEPABLE)
    os.makedirs(tmp_path, exist_ok=True)
    logs.results = ResultsLog(str(tmp_path))
    train = SC.make_train(config, game, algo, logs)
    keys = jax.random.split(jax.random.PRNGKey(0), config["num_seeds"])
    rngs = keys[jnp.asarray([i["hp/seed"] for i in logs.instances])]
    final = jax.jit(jax.vmap(train, in_axes=(0, 0, 0, None)))(
        rngs, jnp.arange(len(logs.instances)), SC.swept_hparams(config, logs.instances),
        game.exact.tables,
    )
    jax.block_until_ready(final)
    jax.effects_barrier()
    rows = [json.loads(line) for line in open(os.path.join(tmp_path, "results.jsonl"))]
    return logs.instances, rows, final


def test_sweep_run(tmp_path):
    cfg = _goofspiel_config(sweep={"ent_coef": [0.0, 0.1]})
    insts, rows, final = _sweep_run(cfg, PPO, tmp_path)
    U_ = cfg["num_update_steps"]
    total = U_ * cfg["num_epochs"] * cfg["num_minibatches"]
    assert len(rows) == U_ * len(insts)
    for r in rows:
        inst = insts[r["seed_index"]]
        assert all(r[k] == pytest.approx(v) for k, v in inst.items())
        u = r["update_step"]
        # the entropy coefficient of update u (before its steps), to 0
        left_u = 1 - u * cfg["num_epochs"] * cfg["num_minibatches"] / total
        assert r["ent_coef"] == pytest.approx(inst["hp/ent_coef"] * left_u, abs=1e-7)
    # same seed, entropy 0 vs 0.1: same first rollout, different training
    first = {r["seed_index"]: r for r in rows if r["update_step"] == 0}
    assert first[0]["game/bid_entropy"] == pytest.approx(first[2]["game/bid_entropy"])
    p0, p2 = (jax.tree_util.tree_map(lambda x: x[i], final.train_state.params) for i in (0, 2))
    assert _max_diff(p0, p2) > 1e-6


def test_mmd_schedule_and_magnet(tmp_path):
    cfg = _goofspiel_config(
        mmd_temp=0.2, mmd_prox_coef=0.1, mmd_schedule="sqrt", magnet="moving",
        magnet_lr=0.25,
    )
    _, rows, final = _sweep_run(cfg, MMD, tmp_path)
    for r in rows:
        scale = np.sqrt(cfg["num_update_steps"] / (r["update_step"] + 1))
        assert r["mmd_temp"] == pytest.approx(0.2 * scale, rel=1e-6)
        assert r["mmd_prox_coef"] == pytest.approx(0.1 * scale, rel=1e-6)
        assert r["kl_to_magnet"] >= -1e-6 and r["kl_prox"] >= -1e-6

    # one update moves the magnet magnet_lr of the way to the policy
    cfg = _goofspiel_config(
        num_timesteps=16 * 4, mmd_temp=0.2, mmd_prox_coef=0.1, mmd_schedule="constant",
        magnet="moving", magnet_lr=0.25, num_seeds=1,
    )
    _, _, final = _sweep_run(cfg, MMD, tmp_path / "one")
    game = SC.goofspiel_game(cfg)
    algo = MMD(cfg, game.env)
    # the train function's init key: split(rng, 3)[2] of the instance's key
    key = jax.random.split(jax.random.PRNGKey(0), 1)[0]
    _, rng_reset, rng_init = jax.random.split(key, 3)
    _, obs0 = jax.vmap(game.env.reset)(jax.random.split(rng_reset, cfg["num_envs"]))
    init = algo.network.init(rng_init, obs0)
    theta = jax.tree_util.tree_map(lambda x: x[0], final.train_state.params)
    phi = jax.tree_util.tree_map(lambda x: x[0], final.extra)
    want = jax.tree_util.tree_map(lambda m, p: m + 0.25 * (p - m), init, theta)
    assert _max_diff(phi, want) < 1e-6


def test_uniform_magnet_kl_is_negative_entropy():
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.normal(size=(32, 5)), jnp.float32)
    mask = jnp.asarray(rng.random((32, 5)) < 0.7).at[:, 0].set(True)
    cfg = _goofspiel_config(
        env_kwargs={"num_agents": 2, "num_cards": 5}, exact_eval_interval=0,
        mmd_temp=1.0, mmd_prox_coef=0.0, mmd_schedule="constant", magnet="uniform",
        magnet_lr=0.0,
    )
    algo = MMD(cfg, SC.goofspiel_game(cfg).env)
    masked = jnp.where(mask, logits, -jnp.inf)
    lp = masked_log_softmax(logits, mask)
    minibatch = (None, mask, None, {"log_probs": lp}, None, None, None)
    weight = jnp.ones((32,))
    coefs = {"mmd_temp": 1.0, "mmd_prox_coef": 0.0}
    term, stats = algo.regulariser(masked, None, minibatch, weight, coefs, ())
    p = np.exp(np.asarray(lp)) * np.asarray(mask)
    entropy = -(p * np.asarray(lp)).sum(-1)
    want = np.mean(np.log(np.asarray(mask).sum(-1)) - entropy)
    assert float(term) == pytest.approx(want, abs=1e-5)
    assert float(stats["kl_prox"]) == pytest.approx(0.0, abs=1e-6)


def test_cut_off_game_targets():
    """Two players alternate; the game is cut off at step 2 (done without
    absorbing), a new game starts at step 3 and the rollout ends at step 4."""
    players = np.array([[0], [1], [0], [1], [0]])
    rewards = np.zeros((5, 1, 2), np.float32)
    rewards[2, 0] = [5.0, -5.0]  # paid on the cut: no known outcome
    dones = np.array([[0], [0], [1], [0], [0]], bool)
    truncated = np.zeros((5, 1, 2), bool)
    truncated[2, 0] = True
    values = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]], np.float32)
    args = [jnp.asarray(x) for x in (values, rewards, dones, truncated, players)]
    adv, targets, valid = SC.per_player_gae(
        *args, jnp.array([6.0]), jnp.array([1]), 1.0, 1.0
    )
    # the last decision of each player in the cut game (steps 1 and 2) is
    # invalid; player 0's step 0 bootstraps from its value at step 2. In the
    # new game player 1 (to act next) bootstraps from last_value, player 0's
    # decision has no known outcome yet.
    np.testing.assert_array_equal(np.asarray(valid)[:, 0], [1, 0, 0, 1, 0])
    assert float(adv[0, 0]) == pytest.approx(3.0 - 1.0)
    assert float(adv[3, 0]) == pytest.approx(6.0 - 4.0)
    q, qvalid = SC.per_player_q_lambda_targets(
        jnp.asarray(values[:, 0][:, None]), *args[1:5], jnp.full((5, 1), 0.9),
        jnp.array([6.0]), jnp.array([1]), 1.0,
    )
    np.testing.assert_array_equal(np.asarray(qvalid), np.asarray(valid))
    assert float(q[0, 0]) == pytest.approx(3.0)  # q_max at step 2, no trace
