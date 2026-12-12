"""NFSP with a PPO or PQN best response (bluffjax/examples/nfsp_common.py on
selfplay_common.py) and its 20 per-game scripts.

- Every per-game script's config (config_{ppo,pqn}_nfsp.yaml beside it), run
  with its game through selfplay_common.run on a tiny budget: the run
  directory holds config.yaml, sweep.json, results.jsonl and exactly the
  documented avg_policy and br checkpoints at half and full budget, which
  load strictly; one record per update and instance with the NFSP metrics;
  the evaluation against random of the average policy and of the BR
  ({stat}_br_vs_random) exactly every compare_interval updates and after the
  last one; where the game has one, the exact evaluation exactly every
  exact_eval_interval updates and after the last one, the logged
  exploitability and br_exploitability those of the full checkpoints (and
  Leduc's log_br_gap metrics); elsewhere the step-based game metrics split
  into game/ (average policy) and game_br/ (BR). For a turn-based and a
  simultaneous-move game, the same run stopped after half_update_steps
  updates has the half checkpoints' networks.
- The configs: the same method settings in every game; only the env, the
  evaluation and, for PPO-NFSP, vf_clip (the self-play config's) differ.
- reservoir_append is Algorithm R item by item, and keeps every item of a
  stream with the same probability capacity / items (vmapped reservoirs);
  every game's sl_obs_dtype stores the observations of its play exactly.
- draw_br_modes and act_in_game: a player's policy is drawn at the first
  step of a game and kept for the whole game; the action is the BR's or the
  average policy's accordingly; the reservoir target of every sl_target.
- Training: with anticipatory_eta = 0 the PPO BR never changes (it trains on
  its own decisions only) and the reservoir stays empty, while the PQN BR
  learns from the average policy's decisions; PQN's trace is cut at the
  average policy's decisions; target_kl stops the epochs; the entropy and SL
  learning-rate schedules are the documented ones.
"""

import glob
import importlib
import json
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from bluffjax.examples import nfsp_common as N
from bluffjax.examples import selfplay_common as SC
from bluffjax.examples.run_utils import ResultsLog, load_params, read_results
from bluffjax.networks.mlp import ActorDiscreteMLP
from bluffjax.utils.paths import register_resolvers

# game: (example folder, script prefix, Game constructor)
GAMES = {
    "kuhn": ("kuhn", "kuhn", SC.kuhn_game),
    "leduc": ("leduc", "leduc", SC.leduc_game),
    "goofspiel": ("goofspiel", "goofspiel", SC.goofspiel_game),
    "hul": ("HUL", "hul", SC.hul_game),
    "hunl": ("HUNL", "hunl", SC.hunl_game),
    "five_card_draw": ("five_card_draw", "five_card_draw", SC.five_card_draw_game),
    "seven_card_stud": ("seven_card_stud", "seven_card_stud", SC.seven_card_stud_game),
    "bluff": ("bluff", "bluff", SC.bluff_game),
    "kemps": ("kemps", "kemps", SC.kemps_game),
    "werewolf": ("werewolf", "werewolf", SC.werewolf_game),
}
METHODS = {"ppo": N.PPONFSP, "pqn": N.PQNNFSP}
EXACT_GAMES = ("kuhn", "leduc", "goofspiel")
PAIRS = [(g, m) for g in GAMES for m in METHODS]
U, ENVS = 5, 8  # updates (half after 2), envs
STEPS = {"werewolf": 32}  # env steps per update (Werewolf games are long)
EXACT_UPDATES = {0, 3, 4}  # exact_eval_interval 3 and the last update
COMPARE_UPDATES = {0, 2, 4}  # compare_interval 2 and the last update
NFSP_METRICS = {
    "sl_loss", "sl_acc", "sl_grad_norm", "sl_lr", "sl_buffer_size", "sl_buffer_seen",
    "br_decision_frac", "sl_target_differs_frac", "avg_policy_return_per_episode",
    "br_return_per_episode",
}
BR_GAP = {f"{k}_vs_{o}" for k in ("br_value", "learned_value", "br_gap") for o in ("avg", "mix")}


def _config(folder: str, name: str):
    """config_{name}.yaml of an example folder, without its hydra section."""
    register_resolvers()
    path = os.path.join(os.path.dirname(SC.__file__), folder, f"config_{name}.yaml")
    config = OmegaConf.load(path)
    if "hydra" in config:
        del config["hydra"]
    return config


def _overrides(game: str, method: str, tmp_path) -> list[str]:
    steps = STEPS.get(game, 8)
    out = [
        "wandb=false", "num_seeds=2", f"num_timesteps={U * ENVS * steps}",
        f"num_envs={ENVS}", f"num_steps_per_env_per_update={steps}", "num_epochs=1",
        "num_minibatches=2", "fc_dim_size=16", "compare=true", "compare_episodes=4",
        "compare_interval=2", f"save_dir={tmp_path}/runs", "save_checkpoints=true",
        "seed=0", "lr=3e-3", "anticipatory_eta=0.5", "sl_reservoir_capacity=64",
        "sl_batch_size=8", "sl_num_steps_per_update=2", "sl_lr=3e-3",
    ]
    if game in EXACT_GAMES:
        out.append("exact_eval_interval=3")
    if game == "goofspiel":
        out.append("env_kwargs.num_cards=4")
    if game == "bluff":
        out.append("env_kwargs.horizon=12")
    if method == "pqn":
        out.append("optimizer=adam")  # RAdam's warm-up barely moves the networks
    return out


def _max_diff(a, b) -> float:
    leaves = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in leaves)


def _exploitability(game: SC.Game, probs_fn, params) -> float:
    obs, legal = game.exact.inputs(game.exact.tables)
    probs = probs_fn(params, obs, legal)
    if game.exact.host_metrics is not None:
        return game.exact.host_metrics(np.asarray(probs, np.float64))["exploitability"]
    return float(game.exact.device_metrics(game.exact.tables, probs)["exploitability"])


@pytest.mark.parametrize("game, method", PAIRS, ids=[f"{g}_{m}" for g, m in PAIRS])
def test_script_run(tmp_path, game, method):
    folder, prefix, make_game = GAMES[game]
    mod = importlib.import_module(f"bluffjax.examples.{folder}.{prefix}_{method}_nfsp")
    assert os.path.exists(os.path.join(os.path.dirname(mod.__file__), f"config_{method}_nfsp.yaml"))
    algorithm = METHODS[method]
    config = _config(folder, f"{method}_nfsp")
    config.merge_with_dotlist(_overrides(game, method, tmp_path))
    run_dir = SC.run(OmegaConf.to_container(config, resolve=True), make_game, algorithm)
    assert glob.glob(f"{tmp_path}/runs/{prefix}_{method}_nfsp_*") == [run_dir]
    config = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "config.yaml")))
    assert (config["num_update_steps"], config["half_update_steps"]) == (U, 2)
    found = {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir) for f in files
    }
    names = ("avg_policy", "br")
    assert found == {"config.yaml", "sweep.json", "results.jsonl"} | {
        f"{stage}/{n}_{i}.msgpack" for stage in ("half", "full") for n in names
        for i in range(2)
    }

    cfg = SC.prepare_config(dict(config))
    g = make_game(cfg)
    alg = algorithm(cfg, g.env)
    records = read_results(run_dir)
    assert len(records) == 2 * U
    steps = config["num_steps_per_env_per_update"]
    for r in records:
        u = r["update_step"]
        assert r["env_steps"] == (u + 1) * ENVS * steps
        assert NFSP_METRICS <= set(r)
        assert 0.0 < r["br_decision_frac"] < 1.0
        assert r["sl_buffer_size"] == min(64, r["sl_buffer_seen"]) > 0
        assert ("win_rate_vs_random" in r) == (u in COMPARE_UPDATES)
        assert ("win_rate_br_vs_random" in r) == (u in COMPARE_UPDATES)
        if u in COMPARE_UPDATES:
            for name in ("", "br_"):
                total = sum(r[f"{s}_rate_{name}vs_random"] for s in ("win", "loss", "draw"))
                assert total == pytest.approx(1.0)
        if game in EXACT_GAMES:
            exact = {"exploitability", "br_exploitability", "value_vs_random"}
            assert all((k in r) == (u in EXACT_UPDATES) for k in exact)
            assert all((k in r) == (game == "leduc" and u in EXACT_UPDATES) for k in BR_GAP)
            if game == "leduc" and u in EXACT_UPDATES:
                assert r["br_value_vs_avg"] == pytest.approx(r["exploitability"], abs=1e-9)
                assert r["br_gap_vs_avg"] >= -1e-9 and r["br_gap_vs_mix"] >= -1e-9
        else:
            rates = set(g.step_metrics.rate_names)
            assert {f"game/{n}" for n in rates} <= set(r)
            assert {f"game_br/{n}" for n in rates} <= set(r)
            assert not any(k.startswith("exploitability") for k in r)

    # checkpoints: strict loading; the logged exploitabilities are theirs
    obs = jnp.zeros((g.env.obs_dim,))
    templates = {
        "avg_policy": ActorDiscreteMLP(
            action_dim=g.env.num_actions, hidden_dim=16
        ).init(jax.random.PRNGKey(3), obs),
        "br": alg.network.init(jax.random.PRNGKey(3), obs),
    }
    loaded = {
        (stage, n, i): load_params(os.path.join(run_dir, stage, f"{n}_{i}.msgpack"), templates[n])
        for stage in ("half", "full") for n in names for i in range(2)
    }
    for n in names:
        with pytest.raises(ValueError):
            wrong = type(alg.network if n == "br" else alg.avg_network)(
                action_dim=g.env.num_actions, hidden_dim=8
            )
            load_params(os.path.join(run_dir, "full", f"{n}_0.msgpack"),
                        wrong.init(jax.random.PRNGKey(0), obs))
    by_key = {(r["seed_index"], r["update_step"]): r for r in records}
    for i in range(2):
        for n in names:
            assert _max_diff(loaded["half", n, i], loaded["full", n, i]) > 1e-6
        if game in EXACT_GAMES:
            last = by_key[i, U - 1]
            assert last["exploitability"] == pytest.approx(
                _exploitability(g, alg.eval_probs, loaded["full", "avg_policy", i]), abs=1e-4
            )
            assert last["br_exploitability"] == pytest.approx(
                _exploitability(g, alg.br.eval_probs, loaded["full", "br", i]), abs=1e-4
            )

    if game not in ("goofspiel", "kemps", "kuhn", "bluff"):
        return
    # the same run stopped after half_update_steps updates: the half networks
    logs = SC.Logs()
    logs.results = ResultsLog(str(tmp_path))
    train = SC.make_train(cfg, g, alg, logs)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    tables = None if g.exact is None else g.exact.tables
    state = jax.jit(
        jax.vmap(lambda r, s: train(r, s, {}, tables, num_updates=2))
    )(keys, jnp.arange(2))
    jax.effects_barrier()
    for i in range(2):
        nets = alg.checkpoints(
            jax.tree_util.tree_map(lambda x: x[i], state.train_state.params),
            jax.tree_util.tree_map(lambda x: x[i], state.extra),
        )
        assert set(nets) == set(names)
        for n in names:
            assert _max_diff(loaded["half", n, i], nets[n]) < 1e-6


# Keys a game's NFSP config sets for itself: the env, the evaluation, the
# run's bookkeeping
GAME_KEYS = {
    "env_name", "env_kwargs", "job_type", "save_dir", "exact_eval_interval",
    "log_br_gap", "compare", "compare_episodes", "compare_interval",
    "max_vmap_instances", "sl_obs_dtype", "project", "wandb", "seed", "num_seeds",
    "save_checkpoints", "sweep",
}


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("game", list(GAMES))
def test_configs_share_the_method(game, method):
    """Every game's config_{method}_nfsp.yaml has Leduc Hold'em's method
    settings (and no others); the game part is the self-play config's."""
    folder = GAMES[game][0]
    mine = OmegaConf.to_container(_config(folder, f"{method}_nfsp"), resolve=False)
    leduc = OmegaConf.to_container(_config("leduc", f"{method}_nfsp"), resolve=False)
    selfplay = OmegaConf.to_container(_config(folder, method), resolve=False)
    method_keys = set(leduc) - GAME_KEYS - {"vf_clip"}
    assert set(mine) - GAME_KEYS - {"vf_clip"} == method_keys
    assert {k: mine[k] for k in method_keys} == {k: leduc[k] for k in method_keys}
    assert ("vf_clip" in mine) == (method == "ppo")
    if method == "ppo":
        assert mine["vf_clip"] == selfplay["vf_clip"]
    for k in ("env_name", "env_kwargs", "save_dir", "compare_episodes", "compare_interval"):
        assert mine[k] == selfplay[k], k
    assert mine.get("exact_eval_interval") == selfplay.get("exact_eval_interval")
    assert ("log_br_gap" in mine) == (game == "leduc")
    assert mine["job_type"] == selfplay["job_type"] + "_nfsp"
    assert mine["wandb"] is False and mine["num_timesteps"] == 1e8
    assert mine["br_mode_scheme"] == "anticipatory"


def _sequential_reservoir(capacity, items, js):
    """Algorithm R, one item at a time: the k-th item (from 0) goes to slot
    k while the buffer fills, then replaces slot js[k] if js[k] < capacity."""
    slots = [None] * capacity
    for k, item in enumerate(items):
        if k < capacity:
            slots[k] = item
        elif js[k] < capacity:
            slots[js[k]] = item
    return slots


def test_reservoir_is_algorithm_r():
    capacity, rng = 5, jax.random.PRNGKey(0)
    buffer = N.init_reservoir(capacity, 1, 2, jnp.float32)
    stream, js = [], []
    for b in range(6):
        rng, rng_valid, rng_append = jax.random.split(rng, 3)
        n = 7
        ids = jnp.arange(100 * b, 100 * b + n)
        valid = jax.random.bernoulli(rng_valid, 0.6, (n,))
        # the slots draw reservoir_append makes
        valid_i = valid.astype(jnp.int32)
        k = buffer.seen + jnp.cumsum(valid_i) - valid_i
        j = jax.random.randint(rng_append, k.shape, 0, k + 1, dtype=jnp.int32)
        buffer = N.reservoir_append(
            buffer, ids[:, None].astype(jnp.float32), jnp.ones((n, 2), bool), ids,
            valid, rng_append,
        )
        stream += [int(x) for x, v in zip(ids, valid) if v]
        js += [int(x) for x, v in zip(j, valid) if v]
    want = _sequential_reservoir(capacity, stream, js)
    assert int(buffer.seen) == len(stream) and int(buffer.size) == capacity
    assert [int(a) for a in buffer.action] == want
    assert np.array_equal(np.asarray(buffer.obs[:, 0]), np.asarray(want, np.float32))


def test_reservoir_keeps_every_item_equally_often():
    capacity, batch, batches, num = 8, 16, 4, 4000
    items = batch * batches

    def fill(rng):
        buffer = N.init_reservoir(capacity, 1, 2, jnp.float32)
        for b in range(batches):
            ids = jnp.arange(b * batch, (b + 1) * batch)
            buffer = N.reservoir_append(
                buffer, jnp.zeros((batch, 1)), jnp.ones((batch, 2), bool), ids,
                jnp.ones(batch, bool), jax.random.fold_in(rng, b),
            )
        return buffer.action

    kept = jax.jit(jax.vmap(fill))(jax.random.split(jax.random.PRNGKey(1), num))
    counts = np.bincount(np.asarray(kept).ravel(), minlength=items)
    assert counts.sum() == num * capacity  # no duplicates, every slot filled
    p = capacity / items
    # every item within 5 standard deviations of num * p
    assert np.all(np.abs(counts - num * p) < 5 * np.sqrt(num * p * (1 - p)))


@pytest.mark.parametrize("game", list(GAMES))
def test_sl_obs_dtype_is_exact(game):
    """The reservoir's dtype of every game's config holds the observations of
    random play exactly, and the samples are float32 again."""
    folder, _, make_game = GAMES[game]
    config = OmegaConf.to_container(_config(folder, "pqn_nfsp"), resolve=True)
    env = make_game(config).env
    dtype = N.SL_OBS_DTYPES[config["sl_obs_dtype"]]
    n = 64
    state, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    step, avail = jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.get_avail_actions))
    rng = jax.random.PRNGKey(1)
    rows = obs.size // env.obs_dim  # every player's observation (Goofspiel, Kemps)
    buffer = N.init_reservoir(rows * 41, env.obs_dim, env.num_actions, dtype)
    seen = []
    for _ in range(41):
        flat = obs.reshape(rows, env.obs_dim)
        buffer = N.reservoir_append(
            buffer, flat, jnp.ones((rows, env.num_actions), bool),
            jnp.zeros(rows, jnp.int32), jnp.ones(rows, bool), rng,
        )
        seen.append(np.asarray(flat))
        rng, rng_act, rng_step = jax.random.split(rng, 3)
        action = SC.sample_random_legal(avail(state), rng_act)
        state, obs, *_ = step(jax.random.split(rng_step, n), state, action)
    assert np.array_equal(np.asarray(buffer.obs, np.float32), np.concatenate(seen))
    sample, _, _ = N.sample_reservoir(rng, buffer, 8)
    assert sample.dtype == jnp.float32


def test_draw_br_modes():
    rng = jax.random.PRNGKey(0)
    modes = N.draw_br_modes(rng, (20000, 3), "anticipatory", 0.2)
    assert float(modes.mean()) == pytest.approx(0.2, abs=0.01)
    seats = N.draw_br_modes(rng, (20000, 3), "learner_seat", 0.2)
    assert np.all(np.asarray(seats).sum(-1) == 1)
    assert np.allclose(np.asarray(seats).mean(0), 1 / 3, atol=0.02)


def _algo(game: str, method: str, **kw):
    folder = GAMES[game][0]
    config = OmegaConf.to_container(_config(folder, f"{method}_nfsp"), resolve=True)
    config.update({"num_timesteps": 4 * 8 * 8, "num_envs": 8,
                   "num_steps_per_env_per_update": 8, "fc_dim_size": 16, **kw})
    if game == "goofspiel":
        config["env_kwargs"] = {**config["env_kwargs"], "num_cards": 4}
    config = SC.prepare_config(config)
    g = GAMES[game][2](config)
    return config, g, METHODS[method](config, g.env)


@pytest.mark.parametrize("game", ["leduc", "goofspiel"])
@pytest.mark.parametrize("method", list(METHODS))
def test_act_in_game(game, method):
    """The drawn policies hold for the whole game; the action is the BR's
    for players following it and the average policy's otherwise."""
    config, g, alg = _algo(game, method, anticipatory_eta=0.5)
    h = SC.HParams(config, {})
    n = 64
    state, obs = jax.vmap(g.env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    mask = jax.vmap(g.env.get_avail_actions)(state)
    params = alg.network.init(jax.random.PRNGKey(1), obs)
    extra = alg.init_extra(params, obs, jax.random.PRNGKey(2), h)
    player = None if alg.parallel else state.current_player_idx
    keys = jax.random.split(jax.random.PRNGKey(3), alg.num_act_keys)
    act_state = alg.init_act_state(n)
    new = jnp.ones(n, bool)
    u = jnp.int32(0)
    action, aux, probs, modes = alg.act_in_game(
        params, extra, act_state, obs, mask, player, new, keys, u, h
    )
    assert modes.shape == (n, g.env.num_agents) and 0 < float(modes.mean()) < 1
    is_br = modes if alg.parallel else modes[jnp.arange(n), player]
    assert np.array_equal(np.asarray(aux["is_br"]), np.asarray(is_br))
    nb = alg.br.num_act_keys
    br_action, _, br_probs, _ = alg.br.act_and_logits(params, obs, mask, keys[:nb], u, h)
    avg_logits = jnp.where(mask, alg.avg_network.apply(extra.avg.params, obs), -jnp.inf)
    avg_action = jax.random.categorical(keys[nb], avg_logits)
    assert np.array_equal(np.asarray(action), np.asarray(jnp.where(is_br, br_action, avg_action)))
    want = jnp.where(is_br[..., None], br_probs, jax.nn.softmax(avg_logits, axis=-1))
    assert np.allclose(np.asarray(probs), np.asarray(want))
    # later steps of the same games keep the policies, new games redraw them
    keys2 = jax.random.split(jax.random.PRNGKey(4), alg.num_act_keys)
    _, _, _, kept = alg.act_in_game(
        params, extra, modes, obs, mask, player, jnp.zeros(n, bool), keys2, u, h
    )
    assert np.array_equal(np.asarray(kept), np.asarray(modes))
    _, _, _, redrawn = alg.act_in_game(
        params, extra, modes, obs, mask, player, new, keys2, u, h
    )
    assert not np.array_equal(np.asarray(redrawn), np.asarray(modes))


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("target", N.SL_TARGETS)
def test_sl_target(method, target):
    config, g, alg = _algo(
        "leduc", method, anticipatory_eta=1.0, sl_target=target, sl_target_temperature=1e-4
    )
    h = SC.HParams(config, {})
    n = 256
    state, obs = jax.vmap(g.env.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    mask = jax.vmap(g.env.get_avail_actions)(state)
    params = alg.network.init(jax.random.PRNGKey(1), obs)
    extra = alg.init_extra(params, obs, jax.random.PRNGKey(2), h)
    keys = jax.random.split(jax.random.PRNGKey(3), alg.num_act_keys)
    action, aux, _, _ = alg.act_in_game(
        params, extra, alg.init_act_state(n), obs, mask, state.current_player_idx,
        jnp.ones(n, bool), keys, jnp.int32(0), h,
    )
    _, _, _, logits = alg.br.act_and_logits(
        params, obs, mask, keys[: alg.br.num_act_keys], jnp.int32(0), h
    )
    if target == "sampled":
        assert np.array_equal(np.asarray(aux["sl_action"]), np.asarray(action))
    else:  # greedy, or sharpened at a near-zero temperature
        assert np.array_equal(np.asarray(aux["sl_action"]), np.asarray(jnp.argmax(logits, -1)))
    assert np.all(np.asarray(mask)[np.arange(n), np.asarray(aux["sl_action"])])


def _train(config, g, alg, tmp_path, num_updates=None):
    """train() of one instance; its final RunnerState and records."""
    logs = SC.Logs()
    logs.instances = SC.instances(config, alg.SWEEPABLE)[:1]
    os.makedirs(tmp_path, exist_ok=True)
    logs.results = ResultsLog(str(tmp_path))
    train = SC.make_train(config, g, alg, logs)
    tables = None if g.exact is None else g.exact.tables
    state = jax.jit(lambda r: train(r, 0, {}, tables, num_updates=num_updates))(
        jax.random.PRNGKey(0)
    )
    jax.block_until_ready(state)
    jax.effects_barrier()
    path = os.path.join(tmp_path, "results.jsonl")
    rows = [json.loads(line) for line in open(path)] if num_updates != 0 else []
    return state, rows


@pytest.mark.parametrize("method", list(METHODS))
def test_average_policy_only(tmp_path, method):
    """anticipatory_eta = 0: no BR decision. The PPO BR, trained on its own
    decisions only, keeps its initial networks; the PQN BR learns from the
    average policy's decisions (one-step targets); the reservoir stays
    empty and the average policy unchanged."""
    kw = dict(anticipatory_eta=0.0, compare=False, exact_eval_interval=0, num_epochs=1,
              num_minibatches=2)
    config, g, alg = _algo("leduc", method, **kw)
    init, _ = _train(config, g, alg, tmp_path / "init", num_updates=0)
    final, rows = _train(config, g, alg, tmp_path / "run")
    assert all(r["br_decision_frac"] == 0 and r["sl_buffer_seen"] == 0 for r in rows)
    assert _max_diff(init.extra.avg.params, final.extra.avg.params) == 0
    moved = _max_diff(init.train_state.params, final.train_state.params)
    assert (moved == 0) if method == "ppo" else (moved > 1e-6)


def test_pqn_trace_cut_at_average_policy():
    config, _, alg = _algo("leduc", "pqn")
    is_br = jnp.array([[True, False], [False, True], [True, True]])
    rollout = SimpleNamespace(tr=SimpleNamespace(aux={"is_br": is_br}))
    traces = alg.br.traces(rollout, SC.HParams(config, {}))
    assert np.allclose(np.asarray(traces), config["q_lambda"] * np.asarray(is_br, np.float32))


@pytest.mark.parametrize("target_kl, epochs", [(0.0, 1), (float("inf"), 3)])
def test_target_kl(tmp_path, target_kl, epochs):
    config, g, alg = _algo(
        "leduc", "ppo", target_kl=target_kl, num_epochs=3, anticipatory_eta=0.5,
        compare=False, exact_eval_interval=0,
    )
    _, rows = _train(config, g, alg, tmp_path)
    assert [r["epochs_run"] for r in rows] == [epochs] * config["num_update_steps"]


def test_schedules(tmp_path):
    """The BR's entropy coefficient: ent_coef until ent_decay_start x
    num_update_steps updates, then linear to ent_coef x ent_final_frac at the
    last update. The SL learning rate after each update (of the next step):
    linear from sl_lr to sl_lr x sl_lr_final_frac over all SL steps."""
    config, g, alg = _algo(
        "leduc", "ppo", num_timesteps=6 * 8 * 8, ent_coef=0.2, ent_final_frac=0.25,
        ent_decay_start=0.5, sl_lr=1e-3, sl_lr_final_frac=0.1, sl_num_steps_per_update=3,
        anticipatory_eta=1.0, compare=False, exact_eval_interval=0,
    )
    num = config["num_update_steps"]
    assert num == 6
    _, rows = _train(config, g, alg, tmp_path)
    for r in rows:
        u = r["update_step"]
        frac = min(max((u - 3) / 2, 0.0), 1.0)  # starts after 3 updates, ends at the last
        assert r["ent_coef"] == pytest.approx(0.2 * (1 - 0.75 * frac), rel=1e-6)
        done = (u + 1) * 3 / (num * 3)
        assert r["sl_lr"] == pytest.approx(1e-3 * (0.1 + 0.9 * (1 - done)), abs=1e-9)


def test_log_br_gap_needs_leduc():
    config = SC.prepare_config(
        OmegaConf.to_container(_config("kuhn", "ppo_nfsp"), resolve=True) | {"log_br_gap": True}
    )
    g = SC.kuhn_game(config)
    with pytest.raises(ValueError, match="log_br_gap"):
        N.PPONFSP(config, g.env).check_game(g)
    with pytest.raises(ValueError, match="log_br_gap"):
        _algo("leduc", "pqn", br_mode_scheme="learner_seat")
