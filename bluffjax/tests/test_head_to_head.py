"""Head-to-head evaluation (bluffjax/examples/head_to_head/evaluate.py,
participants.py, exact.py).

Checked here:
- mirroring: two copies of one deterministic policy cancel exactly in every
  deal of every game (the deal, its first player and the env's step
  randomness are shared by the sides, and the sides together are every
  seat, team or role);
- routing and keys: A's and B's seats and the env keys of every game match
  a plain Python rollout of the same deal (A on the seat, team or role
  group of its side, B everywhere else);
- Random vs Random: return 0 and win = loss within 4 SE (Bluff, one seat
  against two: a win, holding less than an equal share of the cards at the
  end, between a third and two thirds of the decided games), in each of the
  ten games, through the full pipeline with the Heuristic;
- exact vs sampled (Kuhn, Leduc, 4-card Goofspiel): checkpoints of every
  method (random-initialised networks in fake run directories, loaded by
  the adapters) agree with the exact expectations within sampling noise
  (pairs without noise exactly); the output files;
- the adapters' checks of the runs, a manifest's variants, policy kinds, the
  Heuristic's sampled table, the seed bootstrap and the pairs of a cell.
"""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.examples.head_to_head import evaluate as E
from bluffjax.examples.head_to_head import exact as X
from bluffjax.examples.head_to_head import participants as P
from bluffjax.examples.run_utils import save_params
from bluffjax.examples.rnad_common import RNaDNetwork
from bluffjax.networks.mlp import ActorDiscreteMLP, QNetworkDiscreteMLP
from bluffjax.utils.game_utils import kuhn_exploitability as KE

ENV_KWARGS = {
    "kuhn_poker": {},
    "leduc_poker": {},
    "hul": {},
    "hunl": {},
    "five_card_draw": {},
    "seven_card_stud": {},
    "goofspiel": {"num_cards": 4},
    "bluff": {"horizon": 300},
    "kemps": {},
    "werewolf": {},
}
HIDDEN = 16


def _env(game):
    return make(E.GAMES[game].env_id, **ENV_KWARGS[game])


def greedy_policy(env, seed: int) -> P.Policy:
    """Greedy over the legal actions of a random-initialised Q-network of
    the observation: deterministic, and different in every state."""
    net = QNetworkDiscreteMLP(action_dim=P.num_actions(env), hidden_dim=HIDDEN)
    params = net.init(jax.random.PRNGKey(seed), P.one_observation(env))

    def act(p, obs, mask, key):
        return jnp.argmax(jnp.where(mask, net.apply(p, obs), -jnp.inf)).astype(jnp.int32)

    return P.Policy(("greedy", net), act, None, params)


def first_legal(p, obs, mask, key):
    return jnp.argmax(mask).astype(jnp.int32)


FIRST_LEGAL = P.Policy("first", first_legal, None, ())


def play(game, policies, a, b, deals=8, seed=0, deals_per_unit=4, units_per_chunk=2):
    """(ret, length) (pairs, deals, sides) of pairs (a[p], b[p]) of policies."""
    env = _env(game)
    seating, _ = E.GAMES[game].sides(env)
    bank, refs = E.make_bank(policies)
    played = E.play_pairs(env, seating, bank, refs[np.asarray(a)], refs[np.asarray(b)], deals,
                          seed, deals_per_unit, units_per_chunk, log=lambda *x, **k: None)
    return played.ret, played.length


# =============================================================================
# Mirroring
# =============================================================================


@pytest.mark.parametrize("game", list(E.GAMES))
def test_identical_deterministic_policies_cancel_in_every_deal(game):
    env = _env(game)
    # Bluff's Heuristic is deterministic and finishes games (greedy play
    # would mostly reach the horizon); network 5 calls in most Kemps hands
    # (network 1 in none)
    if game == "bluff":
        policy = P.heuristic("bluff", env)
    else:
        policy = greedy_policy(env, 5 if game == "kemps" else 1)
    ret, length = play(game, [policy], [0], [0], deals=8)
    np.testing.assert_allclose(ret.mean(-1), 0.0, atol=1e-5)
    # games with an outcome (in Goofspiel both copies bid alike: every round a tie)
    assert (np.abs(ret).max() > 0) == (game != "goofspiel")
    # every side of a deal is the same game, so it has the same length
    assert (length == length[..., :1]).all()


def _reference_rollout(game, env, policies, deal_key, side):
    """A's return in one deal from one side, A = policies[0] on the seats
    of its side and B = policies[1] elsewhere, stepping env by hand with
    the deal's keys (deterministic policies: the action keys don't
    matter)."""
    reset_key, env_key, _ = jax.random.split(deal_key, 3)
    state, obs = env.reset(reset_key)
    seats = np.arange(env.num_agents)
    if game == "kemps":
        a_seats = seats % env.num_teams == side
    elif game == "werewolf":
        a_seats = (np.asarray(state.roles) == WEREWOLF) == (side == 0)
    else:
        a_seats = seats == side
    step = jax.jit(env.step_env)
    acts = [jax.jit(p.act) for p in policies]
    key = jax.random.PRNGKey(0)
    returns, t, done = np.zeros(env.num_agents), 0, False
    while not done:
        mask = env.get_avail_actions(state)
        if E.is_parallel(env):
            action = jnp.array([
                acts[0 if a_seats[i] else 1](policies[0 if a_seats[i] else 1].params,
                                             obs[i], mask[i], key)
                for i in seats
            ])
        else:
            i = int(state.current_player_idx)
            k = 0 if a_seats[i] else 1
            action = acts[k](policies[k].params, obs, mask, key)
        state, obs, reward, _, done, _ = step(jax.random.fold_in(env_key, t), state, action)
        returns += np.asarray(reward)
        t += 1
    return returns[a_seats].mean(), t


@pytest.mark.parametrize("game", ["hul", "goofspiel", "bluff", "kemps", "werewolf"])
def test_seats_and_keys_match_a_reference_rollout(game):
    env = _env(game)
    b = P.heuristic("bluff", env) if game == "bluff" else greedy_policy(env, 2)
    policies = [FIRST_LEGAL, b]
    seed, deals = 3, 2
    ret, length = play(game, policies, [0, 1], [1, 0], deals=deals, seed=seed, deals_per_unit=2)
    for p, order in enumerate(([0, 1], [1, 0])):
        pair_key = jax.random.fold_in(jax.random.PRNGKey(seed), p)
        for d in range(deals):
            deal_key = jax.random.fold_in(pair_key, d)
            for side in range(ret.shape[-1]):
                want = _reference_rollout(game, env, [policies[i] for i in order], deal_key, side)
                assert ret[p, d, side] == pytest.approx(want[0], abs=1e-5), (p, d, side)
                assert length[p, d, side] == want[1]


# =============================================================================
# Random vs Random, the Heuristic, the whole pipeline
# =============================================================================


@pytest.mark.parametrize("game", list(E.GAMES))
def test_random_vs_random_is_symmetric(game):
    deals = 400
    result, played, pairs = E.evaluate_stage(
        {"game": game, "env_kwargs": ENV_KWARGS[game]}, "full", deals, 0, 100, 2,
        log=lambda *x, **k: None,
    )
    assert [p["name"] for p in result["participants"]] == ["Heuristic", "Random"]
    assert played.ret.shape == (4, deals, len(result["sides"]))
    rr = result["cells"][1][1]
    se = rr["return_ci95"] / E.Z95
    assert abs(rr["return"]) < 4 * se
    assert rr["games"] == deals * len(result["sides"])
    w, lo, d = rr["win"], rr["loss"], rr["draw"]
    assert w + lo + d == pytest.approx(1.0)
    n_decided = deals * len(result["sides"]) * (1 - d)
    if game == "bluff":
        # Three like players, each with the same chance of a positive return;
        # every game has one or two of them: a third to two thirds.
        low, high = 1 / env_players(game), 1 - 1 / env_players(game)
    else:
        low = high = 0.5  # A's share of the decided games
    slack = 4 * np.sqrt(0.25 / n_decided)
    assert low - slack < w / (w + lo) < high + slack
    rows = [line for line in E.markdown(result).splitlines() if line.startswith("| Random |")]
    assert len(rows) == (3 if game == "werewolf" else 1)  # Werewolf: also by side


def env_players(game):
    return _env(game).num_agents


# =============================================================================
# Exact vs sampled, adapters, output
# =============================================================================


def _base_config(game, job):
    return {
        "env_name": game, "env_kwargs": ENV_KWARGS[game], "job_type": f"{game}_{job}",
        "num_seeds": 2, "fc_dim_size": HIDDEN, "num_update_steps": 4, "num_epochs": 1,
        "num_minibatches": 1, "optimizer": "adam", "magnet": "uniform",
        "mmd_schedule": "constant", "policy_network_layers": [HIDDEN, HIDDEN], "sweep": {},
    }


def nfsp_network(config, env):
    """The average policy of both NFSP methods (nfsp_common.py)."""
    return ActorDiscreteMLP(action_dim=P.num_actions(env), hidden_dim=config["fc_dim_size"])


def write_fake_run(root, game, method, seed=0, **overrides):
    """A run directory of `method` with random-initialised networks at both
    stages, as its training script saves them."""
    env = _env(game)
    job = P.METHODS[method].job
    config = {**_base_config(game, job), **overrides}
    run_dir = os.path.join(root, f"{game}_{job}_{seed}")
    os.makedirs(run_dir)
    OmegaConf.save(OmegaConf.create(config), os.path.join(run_dir, "config.yaml"))
    name, network = {
        "PPO-NFSP": ("avg_policy", lambda: nfsp_network(config, env)),
        "PQN-NFSP": ("avg_policy", lambda: nfsp_network(config, env)),
        "PPO": ("policy", lambda: P.PPO(config, env).network),
        "PQN": ("q_network", lambda: P.PQN(config, env).network),
        "MMD": ("policy", lambda: P.MMD(config, env).network),
        "R-NaD": ("policy", lambda: RNaDNetwork(P.num_actions(env),
                                                tuple(config["policy_network_layers"]))),
    }[method]
    net = network()
    for s, stage in enumerate(E.STAGES):
        for i in range(config["num_seeds"]):
            key = jax.random.PRNGKey(1000 * seed + 100 * s + 10 * i + len(method))
            params = net.init(key, P.one_observation(env))
            # sharper policies than the initialisation, so pairs differ
            params = jax.tree_util.tree_map(lambda x: 4.0 * x, params)
            save_params(run_dir, stage, name, params, i)
    return run_dir


@pytest.mark.parametrize("game", ["kuhn_poker", "leduc_poker", "goofspiel"])
def test_exact_matches_sampled(tmp_path, game):
    runs = {m: [write_fake_run(str(tmp_path / "runs"), game, m)] for m in P.METHODS}
    manifest = {"game": game, "env_kwargs": ENV_KWARGS[game], "runs": runs}
    deals = 200
    result, played, pairs = E.evaluate_stage(manifest, "half", deals, 1, 50, 16,
                                             log=lambda *x, **k: None)
    names = [p["name"] for p in result["participants"]]
    assert names == list(P.METHODS) + ["Heuristic", "Random"]
    assert result["exact"]["available"]
    exact = result["checks"]["exact"]
    metrics = ["return"] if game == "goofspiel" else list(E.METRICS)
    assert sorted(exact) == sorted(metrics)
    for name in metrics:
        assert exact[name]["count"] == len(pairs)
        assert exact[name]["max_abs_z"] < 5.0, (name, exact[name])
        assert exact[name]["share_abs_z_above_3"] < 0.05, (name, exact[name])
        if exact[name]["z_mean_diff"] is not None:
            assert abs(exact[name]["z_mean_diff"]) < 4.0, (name, exact[name])
    # cells: pairs and games, i == j left out on the diagonal
    for r, row in enumerate(result["cells"]):
        for c, cell in enumerate(row):
            n_a = len(result["participants"][r]["checkpoints"])
            n_b = len(result["participants"][c]["checkpoints"])
            want = n_a * (n_a - 1) if (r == c and n_a > 1) else n_a * n_b
            assert cell["pairs"] == want and cell["games"] == want * 2 * deals
            assert cell["return_ci95"] >= cell["return_ci95_games"] > 0 or cell["return_ci95"] == 0
    base = E.write_outputs(result, played, pairs, str(tmp_path / "out"))
    with open(base + ".json") as f:
        assert json.load(f)["cells"] == json.loads(json.dumps(result["cells"]))
    with open(base + ".md") as f:
        assert f.read().count("\n| ") == len(names) + 1
    with np.load(base + ".npz") as z:
        assert z["ret"].shape == (len(pairs), deals, 2)
        np.testing.assert_array_equal(z["pairs"], pairs)


def test_runs_are_checked(tmp_path):
    root = str(tmp_path)
    game = "kuhn_poker"
    run = write_fake_run(root, game, "PPO")
    env = _env(game)

    def manifest(runs, **kw):
        return {"game": game, "env_kwargs": {}, "runs": runs, **kw}

    with pytest.raises(ValueError, match="not a MMD run"):
        E.load_participants(manifest({"MMD": [run]}), env, "full")
    with pytest.raises(ValueError, match="unknown methods"):
        E.load_participants(manifest({"CFR": [run]}), env, "full")
    with pytest.raises(ValueError, match="is not the manifest's"):
        E.load_participants({"game": "leduc_poker", "runs": {"PPO": [run]}}, _env("leduc_poker"),
                            "full")
    sweep = write_fake_run(root, game, "PPO", seed=1, sweep={"lr": [1e-3, 3e-4]})
    with pytest.raises(ValueError, match="sweep"):
        E.load_participants(manifest({"PPO": [sweep]}), env, "full")
    # PQN's checkpoint is not an actor-critic
    pqn = write_fake_run(root, game, "PQN", seed=2)
    os.rename(pqn, pqn.replace("_pqn_", "_mmd_"))
    cfg = os.path.join(pqn.replace("_pqn_", "_mmd_"), "config.yaml")
    OmegaConf.save(OmegaConf.merge(OmegaConf.load(cfg), {"job_type": f"{game}_mmd"}), cfg)
    with pytest.raises(FileNotFoundError):
        E.load_participants(manifest({"MMD": [pqn.replace("_pqn_", "_mmd_")]}), env, "full")
    # two runs of one method: their seeds in turn; PPO and MMD share a kind
    mmd = write_fake_run(root, game, "MMD", seed=3)
    parts = E.load_participants(manifest({"PPO": [run, write_fake_run(root, game, "PPO", seed=4)],
                                          "MMD": [mmd]}), env, "half")
    assert [(p.name, len(p.policies)) for p in parts] == [
        ("PPO", 4), ("MMD", 2), ("Heuristic", 1), ("Random", 1)
    ]
    assert [c["seed_index"] for c in parts[0].checkpoints] == [0, 1, 0, 1]
    bank, refs = E.make_bank([q for p in parts for q in p.policies])
    assert len(bank.acts) == 3
    np.testing.assert_array_equal(refs[:, 0], [0] * 6 + [1, 2])
    np.testing.assert_array_equal(refs[:, 1], [0, 1, 2, 3, 4, 5, 0, 0])
    # a variant: runs of a method under a name of its own, after the methods
    other = write_fake_run(root, game, "PPO", seed=5)
    variant = {"Curriculum-PPO": {"method": "PPO", "runs": [other]}}
    parts = E.load_participants(manifest({"PPO": [run]}, variants=variant), env, "full")
    assert [(p.name, len(p.policies)) for p in parts] == [
        ("PPO", 2), ("Curriculum-PPO", 2), ("Heuristic", 1), ("Random", 1)
    ]
    assert parts[1].checkpoints == [{"run_dir": other, "seed_index": i} for i in range(2)]
    with pytest.raises(ValueError, match="name of another participant"):
        E.load_participants(manifest({}, variants={"Random": variant["Curriculum-PPO"]}), env,
                            "full")
    with pytest.raises(ValueError, match="unknown method"):
        E.load_participants(manifest({}, variants={"X": {"method": "CFR", "runs": [other]}}),
                            env, "full")
    with pytest.raises(ValueError, match="not a Curriculum-PPO run"):
        E.load_participants(manifest({}, variants={"Curriculum-PPO": {"method": "PPO",
                                                                      "runs": [mmd]}}), env, "full")


def test_heuristic_table_is_estimated():
    env = _env("kuhn_poker")
    game = X.exact_game("kuhn_poker", env)
    table = X.policy_table(game, P.heuristic("kuhn_poker", env), jax.random.PRNGKey(0), 2**14)
    # bet probability: open with K 0.7, J 0.33, Q never; facing a bet call K always, Q 0.35, J never
    want = {"2": 0.7, "0": 0.33, "1": 0.0, "2pb": 1.0, "1pb": 0.35, "0pb": 0.0,
            "2b": 1.0, "1b": 0.35, "0b": 0.0, "2p": 0.7, "0p": 0.33, "1p": 0.0}
    for key, bet in want.items():
        assert table[KE.INFOSETS.index(key), 1] == pytest.approx(bet, abs=0.02), key


def test_make_pairs_and_seed_bootstrap():
    parts = [E.Participant("PPO", [{}] * 3, [None] * 3), E.Participant("Random", [{}], [None])]
    pairs = E.make_pairs(parts)
    assert [tuple(p[2:]) for p in pairs if p[0] == p[1] == 0] == [
        (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)
    ]
    assert [tuple(p[2:]) for p in pairs if p[0] == p[1] == 1] == [(0, 0)]
    rng = np.random.default_rng(0)
    assert E.seed_bootstrap_se(np.ones((3, 4)), False, rng) == 0.0
    assert np.isnan(E.seed_bootstrap_se(np.ones((1, 1)), False, rng))
    grid = np.where(np.eye(10, dtype=bool), np.nan, np.arange(10.0)[:, None])
    se = E.seed_bootstrap_se(grid, True, rng)  # rows = A's seeds
    assert se == pytest.approx(np.std(np.arange(10.0)) / np.sqrt(10), rel=0.25)
