"""Short real runs of the Hold'em training scripts (CPU):

- PPO-NFSP and PQN-NFSP for Limit and No-Limit (bluffjax/examples/HUL,
  HUNL, through selfplay_common.run): results.jsonl holds every update of
  every instance with the game/ and game_br/ metrics (split by the policy
  the credited player follows; every hand that ended is counted in one of
  them), the evaluation against random only when evaluated, and half/ and
  full/ hold avg_policy_{i} and br_{i}, which load strictly into the
  documented networks; with every player on the average policy (eta 0)
  game_br/ is empty, with every player on the BR (eta 1) game/;
- holdem_rebel.agent.play_hands: exactly num_hands complete hands, every
  deal from both seats;
- ReBeL (bluffjax/examples/holdem_rebel/train.py) with a tiny budget: run
  directory, results.jsonl with the evaluation (avg_return_vs_<opp>,
  avg_return_se_vs_<opp>, final/...) and the self-play game metrics at every
  evaluation, half/value_net_0 and full/value_net_0 value networks with
  their metadata;
- holdem_rebel/eval_nfsp.py plays the average policies of an NFSP run
  directory against a ReBeL value network file.
"""

import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.metrics import make_metrics

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
KEY = jax.random.PRNGKey(0)
NAMES = ["hul_ppo_nfsp", "hul_pqn_nfsp", "hunl_ppo_nfsp", "hunl_pqn_nfsp"]
ENV_IDS = {"hul": "texas_limit_holdem", "hunl": "texas_nolimit_holdem"}


@pytest.fixture(scope="module", autouse=True)
def _baselines():
    """The training code needs the `baselines` extra (distrax, optax, hydra)."""
    for module in ("distrax", "optax", "hydra", "wandb"):
        pytest.importorskip(module)


def tiny_config(name, save_dir, **extra):
    """The script's config file with a tiny budget (5 updates of 8 envs x 6
    steps, half after 2)."""
    folder = "HUL" if name.startswith("hul") else "HUNL"
    algo = name.split("_")[1]
    config = OmegaConf.to_container(
        OmegaConf.load(os.path.join(EXAMPLES, folder, f"config_{algo}_nfsp.yaml"))
    )
    del config["hydra"]
    config.update(
        num_timesteps=5 * 8 * 6, num_envs=8, num_steps_per_env_per_update=6,
        num_epochs=1, num_minibatches=2, fc_dim_size=16, sl_reservoir_capacity=256,
        sl_batch_size=16, sl_num_steps_per_update=2, anticipatory_eta=0.4,
        num_seeds=2, compare=True, compare_episodes=4, compare_interval=3,
        save_dir=str(save_dir), wandb=False,
    )
    config.update(extra)
    return config


def run(name, config):
    """selfplay_common.run of the script's game and algorithm; the run dir."""
    from bluffjax.examples import nfsp_common
    from bluffjax.examples import selfplay_common as SC

    game = SC.hul_game if name.startswith("hul") else SC.hunl_game
    algo = nfsp_common.PPONFSP if "ppo" in name else nfsp_common.PQNNFSP
    return SC.run(config, game, algo)


def networks(name, env, hidden):
    """The (average policy, BR) networks nfsp_common documents."""
    from bluffjax.networks.mlp import ActorCriticDiscreteMLP, ActorDiscreteMLP, QNetworkDiscreteMLP

    A = env.num_actions
    br = ActorCriticDiscreteMLP(A, hidden) if "ppo" in name else QNetworkDiscreteMLP(A, hidden)
    return ActorDiscreteMLP(A, hidden), br


@pytest.mark.parametrize("name", NAMES)
def test_nfsp_run_log_metrics_and_checkpoints(name, tmp_path):
    from bluffjax.examples.run_utils import checkpoint_path, load_params, read_results

    config = tiny_config(name, tmp_path)
    run_dir = run(name, config)
    U = config["num_update_steps"]
    assert U == 5 and config["half_update_steps"] == 2
    env = make(ENV_IDS[name.split("_")[0]], **config["env_kwargs"])
    gm = make_metrics(ENV_IDS[name.split("_")[0]], env)

    # results.jsonl: every update of every instance, with the game metrics
    rows = read_results(run_dir)
    assert sorted((r["seed_index"], r["update_step"]) for r in rows) == [
        (i, u) for i in range(2) for u in range(U)
    ]
    T, N = config["num_steps_per_env_per_update"], config["num_envs"]
    for r in rows:
        assert r["env_steps"] == (r["update_step"] + 1) * T * N
        # every compare_interval updates (0, 3) and after the last one (4)
        evaluated = r["update_step"] in (0, 3, 4)
        assert ("win_rate_vs_random" in r) == ("win_rate_br_vs_random" in r) == evaluated
        for prefix in ("game", "game_br"):
            for rate in gm.rate_names:
                v = r[f"{prefix}/{rate}"]
                assert math.isnan(v) or 0.0 <= v <= 1.0, (prefix, rate, v)
            for k, v in r.items():
                if k.startswith(f"{prefix}/n_"):
                    assert v >= 0 and v == int(v), (k, v)
    # every hand that ended is in game/ or game_br/ (credited to both players,
    # by the policy each follows)
    if name.startswith("hul"):
        for r in rows:
            assert r["game/n_hands"] + r["game_br/n_hands"] == 2 * r["episodes_completed"]
            assert r["game/n_hands_sb"] + r["game_br/n_hands_sb"] == r["episodes_completed"]
    assert sum(r["game/n_aggressive"] + r["game_br/n_aggressive"] for r in rows) > 0
    assert sum(r["game_br/n_aggressive"] for r in rows) > 0

    # half/ and full/ files, loaded strictly into the documented networks
    found = {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir) for f in files
    }
    assert found == {"config.yaml", "results.jsonl", "sweep.json"} | {
        f"{stage}/{net}_{i}.msgpack"
        for stage in ("half", "full") for net in ("avg_policy", "br") for i in range(2)
    }
    obs = jnp.zeros((env.obs_dim,))
    loaded = {}
    for net, file in zip(networks(name, env, config["fc_dim_size"]), ("avg_policy", "br")):
        for stage in ("half", "full"):
            loaded[stage, file] = load_params(
                checkpoint_path(run_dir, stage, file, 0), net.init(KEY, obs)
            )
    for file in ("avg_policy", "br"):  # the half checkpoint is an earlier network
        diff = jax.tree_util.tree_map(
            lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max()),
            loaded["half", file], loaded["full", file],
        )
        assert max(jax.tree_util.tree_leaves(diff)) > 1e-6, file
    wider = networks(name, env, 2 * config["fc_dim_size"])
    for file, net in (("avg_policy", wider[0]), ("br", wider[1])):
        with pytest.raises(ValueError):  # strict: another network doesn't load
            load_params(checkpoint_path(run_dir, "full", file, 0), net.init(KEY, obs))


@pytest.mark.parametrize("name", ["hul_ppo_nfsp", "hunl_pqn_nfsp"])
def test_nfsp_game_metrics_follow_the_policy(name, tmp_path):
    """With every player on the average policy (eta 0) game_br/ has no
    events, with every player on the BR (eta 1) game/ has none."""
    from bluffjax.examples.run_utils import read_results

    # PQN: a fixed epsilon, so that an untrained greedy BR still folds in
    # every update
    explore = {"start_e": 0.3, "end_e": 0.3} if "pqn" in name else {}
    for eta, empty, full in ((0.0, "game_br", "game"), (1.0, "game", "game_br")):
        config = tiny_config(name, tmp_path / str(eta), anticipatory_eta=eta, compare=False,
                             num_timesteps=2 * 8 * 6, save_checkpoints=False, **explore)
        for r in read_results(run(name, config)):
            ns = [k for k in r if k.startswith(f"{empty}/n_")]
            assert ns and all(r[k] == 0 for k in ns)
            rates = [k for k in r if k.startswith(f"{empty}/") and not k.startswith(f"{empty}/n_")]
            assert all(math.isnan(r[k]) for k in rates)
            assert r[f"{full}/n_aggressive"] > 0 and r[f"{full}/n_folds"] > 0


def check_eval_hands(records, num_hands):
    """Every evaluation played exactly num_hands complete hands, hands 2k and
    2k + 1 being one deal with the learner in each seat."""
    for h in records:
        assert h.rewards.shape == h.hand_length.shape == (num_hands,)
        assert h.finished.all() and (h.hand_length >= 1).all()
        np.testing.assert_array_equal(h.deal, np.arange(num_hands) // 2)
        np.testing.assert_array_equal(h.seat_a, (h.seat_a[0] + np.arange(num_hands)) % 2)


# =============================================================================
# In-training evaluation
# =============================================================================


@pytest.mark.parametrize("game_name", ["hul", "hunl"])
def test_play_hands_exact_count_and_mirrored_deals(game_name):
    """play_hands plays exactly num_hands complete hands; hands 2k and 2k + 1
    are one deal from both seats: two copies of a deterministic player get
    exactly opposite results in them."""
    from bluffjax.examples.holdem_rebel.agent import heuristic_players, play_hands
    from bluffjax.examples.holdem_rebel.game import make_game

    game = make_game(game_name)
    env = make(game.env_id, num_agents=2)
    players = heuristic_players(game)
    for n in (1, 6, 7):
        for a, b in (("always_call", "always_call"), ("random", "always_raise")):
            hands = jax.jit(
                lambda k: play_hands(env, game, players[a], None, players[b], None, n, k)
            )(jax.random.PRNGKey(n))
            hands = jax.tree_util.tree_map(np.asarray, hands)
            check_eval_hands([hands], n)
            if a == b:  # the same deal and the same actions from the other seat
                pairs = hands.rewards[: 2 * (n // 2)].reshape(-1, 2)
                np.testing.assert_array_equal(pairs[:, 0], -pairs[:, 1])
                lengths = hands.hand_length[: 2 * (n // 2)].reshape(-1, 2)
                np.testing.assert_array_equal(lengths[:, 0], lengths[:, 1])
    # the seat of a pair's first hand (and of an odd count's last deal) is random
    first_seat = jax.jit(
        lambda k: play_hands(env, game, players["random"], None, players["random"], None,
                             1, k).seat_a[0]
    )
    assert {int(first_seat(jax.random.PRNGKey(i))) for i in range(16)} == {0, 1}


def tiny_rebel_checkpoint(game_name, path):
    """A ReBeL value network file (random weights, 2 CFR iterations)."""
    from bluffjax.examples.holdem_rebel.agent import save_checkpoint
    from bluffjax.examples.holdem_rebel.cards import NUM_HANDS
    from bluffjax.examples.holdem_rebel.game import PUBLIC_DIM, make_game
    from bluffjax.examples.holdem_rebel.solver import ValueNetwork

    game = make_game(game_name)
    params = ValueNetwork(16, 1).init(KEY, jnp.zeros((PUBLIC_DIM,)), jnp.zeros((2, NUM_HANDS)))
    return save_checkpoint(
        str(path), params,
        {"game": game.name, "max_raises": game.max_raises, "value_hidden_dim": 16,
         "value_num_layers": 1, "cfr_iters": 2, "samples": 0, "seed": 0},
    )



# =============================================================================
# ReBeL
# =============================================================================


def rebel_config(game_name, save_dir):
    folder = "HUL" if game_name == "hul" else "HUNL"
    config = OmegaConf.to_container(
        OmegaConf.load(os.path.join(EXAMPLES, folder, "config_rebel.yaml"))
    )
    del config["hydra"]
    config.update(
        num_samples=120, num_games=2, cfr_iters=2, chance_flops=2, solve_chunk=2,
        steps_per_chunk=1, value_hidden_dim=16, value_num_layers=1, batch_size=8,
        replay_capacity=256, eval_every=50, eval_deals=1, final_eval_deals=1,
        eval_batch_deals=2, metric_deals=2, log_every_chunks=1000,
        save_dir=str(save_dir), wandb=False,
    )
    return config


@pytest.mark.parametrize("game_name", ["hul", pytest.param("hunl", marks=pytest.mark.slow)])
def test_rebel_run_log_metrics_and_checkpoints(game_name, monkeypatch, tmp_path):
    import re

    from bluffjax.examples.holdem_rebel import train as rebel_train
    from bluffjax.examples.holdem_rebel.agent import heuristic_switch, load_rebel
    from bluffjax.examples.holdem_rebel.cards import NUM_HANDS
    from bluffjax.examples.holdem_rebel.game import PUBLIC_DIM, make_game
    from bluffjax.examples.holdem_rebel.solver import ValueNetwork
    from bluffjax.examples.holdem_rebel.train import run_training
    from bluffjax.examples.run_utils import checkpoint_path, load_params, read_results

    cfg = rebel_config(game_name, tmp_path)
    assert "max_grad_norm" in cfg and "grad_clip" not in cfg
    game = make_game(game_name, cfg.get("max_raises"))
    wandb_inits, real_init = [], rebel_train.wandb.init
    monkeypatch.setattr(
        rebel_train.wandb, "init", lambda **kw: wandb_inits.append(kw) or real_init(**kw)
    )
    run_dir = run_training(game, cfg)
    rows = read_results(run_dir)
    # wandb names as in every other script, seed index 0
    (kw,) = wandb_inits
    assert re.fullmatch(rf"{game_name}_\d{{4}}(-\d\d){{2}}_\d\d(-\d\d){{2}}", kw["group"])
    assert kw["job_type"] == f"{game_name}_rebel_{game_name}"
    assert kw["name"] == f"{cfg['seed']}_0"
    opponents = heuristic_switch(game)[1]
    assert opponents == ["random", "always_call", "always_raise"] + (
        [] if game.is_limit else ["always_allin"]
    )
    eval_keys = {f"avg_return{se}_vs_{o}" for se in ("", "_se") for o in opponents}
    assert not any(k.startswith("eval/") for r in rows for k in r)
    assert all("samples" in r and r["seed_index"] == 0 for r in rows)
    samples = [r["samples"] for r in rows if "value_loss" in r]
    assert samples == sorted(samples) and samples[-1] >= cfg["num_samples"]
    gm = make_metrics(game.env_id, make(game.env_id, num_agents=2))
    evals = [r for r in rows if any(k.startswith("game/") for k in r)]
    # every eval_every samples and at the end
    assert len(evals) >= 2 and evals[-1]["samples"] == samples[-1]
    for r in evals:
        assert {k for k in r if "_vs_" in k} == eval_keys and r["game_eval_seconds"] > 0
        assert all(math.isfinite(r[k]) for k in eval_keys)
        for rate in gm.rate_names:
            v = r[f"game/{rate}"]
            assert math.isnan(v) or 0.0 <= v <= 1.0, (rate, v)
        if game_name == "hul":  # 2 deals from both seats, every hand counted
            hands = 2 * cfg["metric_deals"] - r["game_eval_unfinished"]
            assert r["game/n_hands"] == 2 * hands  # credited to both players
    # the final evaluation: one record after the last training record
    assert set(rows[-1]) == {"seed_index", "wall_time", "samples"} | {
        f"final/{k}" for k in eval_keys
    }
    assert rows[-1]["samples"] == samples[-1]
    assert all(not any(k.startswith("final/") for k in r) for r in rows[:-1])

    # half/ (when the samples first reach num_samples // 2) and full/, as
    # value_net_{i} with seed index i = 0 (one seed per process)
    template = ValueNetwork(cfg["value_hidden_dim"], cfg["value_num_layers"]).init(
        KEY, jnp.zeros((PUBLIC_DIM,)), jnp.zeros((2, NUM_HANDS))
    )
    metas = {}
    for stage in ("half", "full"):
        assert sorted(os.listdir(os.path.join(run_dir, stage))) == [
            "value_net_0.json", "value_net_0.msgpack"
        ]
        path = checkpoint_path(run_dir, stage, "value_net", 0)
        assert path == os.path.join(run_dir, stage, "value_net_0.msgpack")
        load_params(path, template)
        _, _, metas[stage] = load_rebel(path, solve_chunk=1)
        assert metas[stage]["game"] == game_name
        assert metas[stage]["seed"] == cfg["seed"]
    first_half = min(s for s in samples if s >= cfg["num_samples"] // 2)
    assert metas["half"]["samples"] == first_half
    assert metas["full"]["samples"] == samples[-1]
    assert sorted(os.listdir(run_dir)) == ["config.yaml", "full", "half", "results.jsonl"]


@pytest.mark.parametrize("name", ["hul_pqn_nfsp", "hunl_ppo_nfsp"])
def test_eval_nfsp_reads_the_run_directory(name, tmp_path):
    """holdem_rebel/eval_nfsp.py plays the average policies of half/ or
    full/ against a ReBeL value network file with its metadata."""
    import json

    from bluffjax.examples.holdem_rebel import eval_nfsp

    config = tiny_config(name, tmp_path, num_timesteps=2 * 8 * 6, compare=False)
    run_dir = run(name, config)
    rebel_path = tiny_rebel_checkpoint(
        name.split("_")[0], tmp_path / "rebel" / "full" / "value_net_0.msgpack"
    )
    for stage in ("half", "full"):
        eval_nfsp.main(run_dir, rebel_path, 2, 2, stage)
        with open(os.path.join(run_dir, f"eval_vs_rebel_{stage}.json")) as f:
            summary = json.load(f)
        assert summary["stage"] == stage and len(summary["per_seed"]) == 2
        assert all(r["hands"] == 4 and r["unfinished"] == 0 for r in summary["per_seed"])
    with pytest.raises(ValueError):
        eval_nfsp.main(run_dir, rebel_path, 2, 2, "quarter")
