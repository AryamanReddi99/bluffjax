"""Checks for R-NaD (bluffjax/examples/rnad_common.py).

Against OpenSpiel's reference implementation,
open_spiel/python/algorithms/rnad/rnad.py (shipped with OpenSpiel up to 1.5;
needs dm-haiku and chex; skipped without it), on random inputs:
- the regularisation schedule (iteration starts, alpha, update flag) equals
  EntropySchedule for several schedules, inside and past the listed ones;
- legal_policy and legal_log_policy equal _legal_policy and legal_log_policy;
- v_trace gives OpenSpiel's v-targets and q-values for every player on
  OpenSpiel's layout (episodes padded with invalid steps) and, with the
  episodes packed back to back and separated by done, the same values at the
  same steps (the rollout layout of rnad_common);
- the network equals OpenSpiel's for the same weights, and the loss and its
  gradient equal RNaDSolver.loss in both layouts, with distinct target and
  regularisation networks and with the advantage clip and the NeuRD threshold
  active;
- several learner steps (Adam, update clipping, Polyak target, the roll of
  the regularisation networks) leave the four networks equal to those of
  RNaDSolver.update_parameters.
Without OpenSpiel:
- complete_episode_mask marks every step of an env's stream exactly once over
  consecutive windows, in the window in which its episode ends, and each
  window holds all steps of the episodes it marks;
- a short Kuhn run logs the training statistics, the evaluation against
  random and the policy tables of the exact evaluation at every
  eval_interval learner steps.
The other games, more players, teams, simultaneous moves and truncation:
test_rnad_games.py.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.examples import rnad_common as rc
from bluffjax.examples.kuhn.kuhn_rnad import KUHN
from bluffjax.examples.selfplay_common import kuhn_game

ATOL = 1e-5
RTOL = 1e-5


@pytest.fixture(scope="module")
def osr():
    return pytest.importorskip("open_spiel.python.algorithms.rnad.rnad")


# =============================================================================
# Helpers
# =============================================================================


def random_legal(rng: np.random.Generator, shape, num_actions: int) -> np.ndarray:
    """Random 0/1 legal masks with at least one legal action."""
    legal = rng.random(shape + (num_actions,)) < 0.6
    first = rng.integers(0, num_actions, shape)
    return legal | (np.arange(num_actions) == first[..., None])


def random_policy(rng: np.random.Generator, legal: np.ndarray) -> np.ndarray:
    p = rng.random(legal.shape) * legal + 1e-3 * legal
    return (p / p.sum(-1, keepdims=True)).astype(np.float32)


def random_trajectories(
    rng: np.random.Generator,
    T: int,
    B: int,
    num_actions: int,
    num_players: int,
    obs_dim: int,
):
    """OpenSpiel layout: trajectory b has lengths[b] valid steps, then invalid
    padding (random contents)."""
    lengths = rng.integers(1, T + 1, B)
    valid = np.arange(T)[:, None] < lengths[None]
    legal = random_legal(rng, (T, B), num_actions)
    mu = random_policy(rng, legal)
    actions = np.array(
        [
            [rng.choice(num_actions, p=mu[t, b] / mu[t, b].sum()) for b in range(B)]
            for t in range(T)
        ]
    )
    return dict(
        lengths=lengths,
        valid=valid,
        legal=legal,
        mu=mu,
        pi=random_policy(rng, legal),
        log_reg=(rng.normal(size=(T, B, num_actions)) * legal).astype(np.float32),
        actions=actions,
        actions_oh=np.eye(num_actions, dtype=np.float32)[actions],
        player=rng.integers(0, num_players, (T, B)),
        reward=rng.normal(size=(T, B, num_players)).astype(np.float32),
        v=rng.normal(size=(T, B)).astype(np.float32),
        obs=rng.normal(size=(T, B, obs_dim)).astype(np.float32),
    )


def pack(data: dict, num_envs: int):
    """Packs the valid steps of the B trajectories back to back into
    num_envs streams (trajectory b into stream b % num_envs), done at the
    last step of every episode, then invalid padding. Returns the packed
    arrays and index[b] = (stream, start)."""
    T, B = data["valid"].shape
    streams = [[] for _ in range(num_envs)]
    index = {}
    for b in range(B):
        e = b % num_envs
        index[b] = (e, len(streams[e]))
        streams[e].extend((t, b) for t in range(data["lengths"][b]))
    length = max(len(s) for s in streams) + 2
    out = {}
    for key in (
        "legal",
        "mu",
        "pi",
        "log_reg",
        "actions",
        "actions_oh",
        "player",
        "reward",
        "v",
        "obs",
    ):
        x = data[key]
        packed = np.zeros((length, num_envs) + x.shape[2:], dtype=x.dtype)
        # padding: copies of the first step, so that it is well defined
        packed[:] = x[0, 0]
        for e, s in enumerate(streams):
            for i, (t, b) in enumerate(s):
                packed[i, e] = x[t, b]
        out[key] = packed
    out["valid"] = np.zeros((length, num_envs), dtype=bool)
    out["done"] = np.zeros((length, num_envs), dtype=bool)
    for e, s in enumerate(streams):
        out["valid"][: len(s), e] = True
    for b in range(B):
        e, start = index[b]
        out["done"][start + data["lengths"][b] - 1, e] = True
    return out, index


def haiku_to_flax(hk_params: dict, num_layers: int) -> dict:
    names = [f"mlp/~/linear_{i}" for i in range(num_layers)]
    flax = {f"torso_{i}": hk_params[n] for i, n in enumerate(names)}
    flax["policy"] = hk_params["mlp_1/~/linear_0"]
    flax["value"] = hk_params["mlp_2/~/linear_0"]
    return {
        "params": {
            k: {"kernel": jnp.asarray(v["w"]), "bias": jnp.asarray(v["b"])}
            for k, v in flax.items()
        }
    }


def perturbed(rng: np.random.Generator, params, scale: float = 0.3):
    return jax.tree_util.tree_map(
        lambda x: x + scale * rng.normal(size=x.shape).astype(np.float32) * np.std(x),
        params,
    )


def assert_trees_close(a, b, atol=ATOL, rtol=RTOL):
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=atol, rtol=rtol)


# =============================================================================
# Schedule and policies
# =============================================================================


@pytest.mark.parametrize(
    "sizes,repeats",
    [((20_000,), (1,)), ((3, 5, 10), (2, 4, 1)), ((2,), (1,)), ((7, 4), (3, 1))],
)
def test_schedule_matches_openspiel(osr, sizes, repeats):
    reference = osr.EntropySchedule(sizes=sizes, repeats=repeats)
    starts = rc.regularisation_schedule(sizes, repeats)
    np.testing.assert_array_equal(starts, reference.schedule)
    ours = jax.jit(lambda s: rc.schedule_step(s, starts))
    steps = list(range(0, 4 * int(starts[-1]) + 3))
    steps += [int(starts[-1]) + k for k in (-1, 0, 1)] + [10**6 + 1, 123_457]
    for step in steps:
        alpha, update = ours(jnp.int32(step))
        ref_alpha, ref_update = reference(step)
        np.testing.assert_allclose(
            float(alpha), float(ref_alpha), rtol=1e-6, err_msg=str(step)
        )
        assert bool(update) == bool(ref_update), step


def test_policies_match_openspiel(osr):
    rng = np.random.default_rng(0)
    legal = random_legal(rng, (64, 5), 4).astype(np.float32)
    logits = (rng.normal(size=(64, 5, 4)) * 5).astype(np.float32)
    np.testing.assert_allclose(
        rc.legal_policy(logits, legal), osr._legal_policy(logits, legal), atol=1e-7
    )
    np.testing.assert_allclose(
        rc.legal_log_policy(logits, legal),
        osr.legal_log_policy(logits, legal),
        atol=1e-6,
    )


# =============================================================================
# v-trace
# =============================================================================


def reference_v_trace(osr, data, player, eta, c, lambda_=1.0, rho=np.inf):
    valid = data["valid"].astype(np.float32)
    player_id = data["player"].astype(np.float32)
    v_target, _, q = osr.v_trace(
        data["v"][..., None],
        valid,
        player_id,
        data["mu"],
        data["pi"],
        data["log_reg"],
        osr._player_others(player_id, valid, player),
        data["actions_oh"],
        data["reward"][..., player],
        player,
        eta=eta,
        lambda_=lambda_,
        c=c,
        rho=rho,
    )
    return np.asarray(v_target)[..., 0], np.asarray(q)


def our_v_trace(data, done, player, eta, c, lambda_=1.0, rho=np.inf):
    # OpenSpiel's _player_others: +1 at the player's steps, -1 at the others'
    player_others = np.where(data["player"] == player, 1.0, -1.0) * data["valid"]
    v_target, q = rc.v_trace(
        jnp.asarray(data["v"]),
        jnp.asarray(data["valid"]),
        jnp.asarray(done),
        jnp.zeros_like(jnp.asarray(done)),
        jnp.asarray(data["player"]),
        jnp.asarray(data["mu"]),
        jnp.asarray(data["pi"]),
        jnp.asarray(data["log_reg"]),
        jnp.asarray(player_others.astype(np.float32)),
        jnp.asarray(data["actions_oh"]),
        jnp.asarray(data["reward"][..., player]),
        player,
        eta=eta,
        lambda_=lambda_,
        c=c,
        rho=rho,
    )
    return np.asarray(v_target), np.asarray(q)


@pytest.mark.parametrize(
    "num_players,eta,c,lambda_,rho",
    [(2, 0.2, 1.0, 1.0, np.inf), (2, 0.5, 0.7, 0.9, 1.5), (3, 0.1, 1.0, 1.0, np.inf)],
)
def test_v_trace_matches_openspiel(osr, num_players, eta, c, lambda_, rho):
    rng = np.random.default_rng(num_players + int(10 * eta))
    data = random_trajectories(
        rng, T=9, B=40, num_actions=3, num_players=num_players, obs_dim=4
    )
    packed, index = pack(data, num_envs=6)
    no_done = np.zeros_like(data["valid"])
    for player in range(num_players):
        ref_v, ref_q = reference_v_trace(osr, data, player, eta, c, lambda_, rho)
        # OpenSpiel's layout: the padding restarts v-trace, no done needed
        v, q = our_v_trace(data, no_done, player, eta, c, lambda_, rho)
        np.testing.assert_allclose(v, ref_v, atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose(q, ref_q, atol=ATOL, rtol=RTOL)
        # packed episodes separated by done
        v, q = our_v_trace(packed, packed["done"], player, eta, c, lambda_, rho)
        for b, (e, start) in index.items():
            n = data["lengths"][b]
            np.testing.assert_allclose(
                v[start : start + n, e], ref_v[:n, b], atol=ATOL, rtol=RTOL
            )
            np.testing.assert_allclose(
                q[start : start + n, e], ref_q[:n, b], atol=ATOL, rtol=RTOL
            )
        assert not v[~packed["valid"]].any() and not q[~packed["valid"]].any()
    assert data["valid"].sum() > data["valid"].shape[1]  # episodes have several steps


# =============================================================================
# Network, loss and learner step against RNaDSolver
# =============================================================================


LOSS_CONFIG = dict(
    eta_reward_transform=0.3,
    c_vtrace=0.8,
    nerd_beta=0.3,  # active: the random logits leave [-beta, beta]
    nerd_clip=0.5,  # active: advantages exceed it
)


def make_solver(osr, layers, **overrides):
    config = osr.RNaDConfig(
        game_name="kuhn_poker",
        policy_network_layers=layers,
        eta_reward_transform=LOSS_CONFIG["eta_reward_transform"],
        c_vtrace=LOSS_CONFIG["c_vtrace"],
        nerd=osr.NerdConfig(
            beta=LOSS_CONFIG["nerd_beta"], clip=LOSS_CONFIG["nerd_clip"]
        ),
        **overrides,
    )
    return osr.RNaDSolver(config)


def timestep(osr, data):
    """RNaDSolver's TimeStep for OpenSpiel-layout data."""
    return osr.TimeStep(
        env=osr.EnvStep(
            obs=jnp.asarray(data["obs"]),
            legal=jnp.asarray(data["legal"].astype(np.int8)),
            player_id=jnp.asarray(data["player"].astype(np.float32)),
            valid=jnp.asarray(data["valid"].astype(np.float32)),
            rewards=jnp.zeros_like(jnp.asarray(data["reward"])),
        ),
        actor=osr.ActorStep(
            action_oh=jnp.asarray(data["actions_oh"]),
            policy=jnp.asarray(data["mu"]),
            rewards=jnp.asarray(data["reward"]),
        ),
    )


def our_batch(data, done) -> rc.Batch:
    """Every player a team of its own (OpenSpiel's +1 / -1 regularisation
    weights), no truncation."""
    num_players = data["reward"].shape[-1]
    reg_weight = jax.vmap(
        jax.vmap(lambda acting: rc.regularisation_weights(
            jnp.arange(num_players), acting, num_players
        ))
    )(jnp.asarray(data["player"]))
    return rc.Batch(
        obs=jnp.asarray(data["obs"]),
        legal=jnp.asarray(data["legal"]),
        player_id=jnp.asarray(data["player"].astype(np.int32)),
        action=jnp.asarray(data["actions"].astype(np.int32)),
        policy=jnp.asarray(data["mu"]),
        reward=jnp.asarray(data["reward"]),
        done=jnp.asarray(done),
        truncated=jnp.zeros(data["reward"].shape, dtype=bool),
        reg_weight=reg_weight,
        valid=jnp.asarray(data["valid"]),
    )


def kuhn_data(rng, T=3, B=32, num_players=2):
    data = random_trajectories(
        rng, T=T, B=B, num_actions=2, num_players=num_players, obs_dim=11
    )
    return data


def test_network_matches_openspiel(osr):
    layers = (32, 16)
    solver = make_solver(osr, layers)
    network = rc.RNaDNetwork(num_actions=2, hidden_sizes=layers)
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(50, 11)).astype(np.float32)
    legal = np.ones((50, 2), dtype=np.int8)
    pi, v, log_pi, logit = solver.network.apply(
        solver.params, osr.EnvStep(obs=obs, legal=legal)
    )
    logits, value = network.apply(haiku_to_flax(solver.params, len(layers)), obs)
    np.testing.assert_allclose(logits, logit, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(value, v[:, 0], atol=1e-6, rtol=1e-6)
    # Haiku's initialisation: same tree, truncated normal 1 / sqrt(fan_in)
    ours = network.init(jax.random.PRNGKey(0), obs[0])
    for name, size in (("torso_0", 11), ("torso_1", 32), ("policy", 16)):
        kernel = np.asarray(ours["params"][name]["kernel"])
        assert np.abs(kernel).max() <= 2 / np.sqrt(size) + 1e-6
        assert not ours["params"][name]["bias"].any()


@pytest.mark.parametrize("alpha", [0.0, 0.37, 1.0])
def test_loss_and_gradient_match_openspiel(osr, alpha):
    layers = (32, 16)
    solver = make_solver(osr, layers)
    network = rc.RNaDNetwork(num_actions=2, hidden_sizes=layers)
    rng = np.random.default_rng(int(alpha * 100))
    hk_params = [perturbed(rng, solver.params, scale) for scale in (0.0, 0.5, 1.0, 1.5)]
    # Large logits so that the NeuRD threshold and the clip are active
    hk_params[0] = jax.tree_util.tree_map(lambda x: 3 * x, hk_params[0])
    data = kuhn_data(rng)
    ref_loss, ref_grad = solver._loss_and_grad(
        *hk_params, timestep(osr, data), alpha, 0
    )

    flax_params = [haiku_to_flax(p, len(layers)) for p in hk_params]
    ref_grad = haiku_to_flax(ref_grad, len(layers))

    def loss(batch):
        return jax.value_and_grad(rc.rnad_loss, has_aux=True)(
            *flax_params, batch, alpha, network.apply, LOSS_CONFIG
        )

    (value, _), grad = loss(our_batch(data, np.zeros_like(data["valid"])))
    np.testing.assert_allclose(value, ref_loss, atol=ATOL, rtol=RTOL)
    assert_trees_close(grad, ref_grad)

    packed, _ = pack(data, num_envs=5)
    (value, stats), grad = loss(our_batch(packed, packed["done"]))
    np.testing.assert_allclose(value, ref_loss, atol=ATOL, rtol=RTOL)
    assert_trees_close(grad, ref_grad)
    assert float(stats["loss_nerd"]) != 0.0


def test_learner_steps_match_openspiel(osr):
    layers = (32, 16)
    sizes, repeats = (2, 3), (2, 1)  # regularisation updates at steps 1, 3, 6
    overrides = dict(
        learning_rate=3e-3,
        adam=osr.AdamConfig(b1=0.5, b2=0.99, eps=1e-6),
        clip_gradient=2e-3,  # active: Adam steps are ~learning_rate
        target_network_avg=0.2,
        entropy_schedule_size=sizes,
        entropy_schedule_repeats=repeats,
    )
    solver = make_solver(osr, layers, **overrides)
    config = dict(
        LOSS_CONFIG,
        learning_rate=3e-3,
        adam_b1=0.5,
        adam_b2=0.99,
        adam_eps=1e-6,
        clip_gradient=2e-3,
        target_network_avg=0.2,
    )
    network = rc.RNaDNetwork(num_actions=2, hidden_sizes=layers)
    optimizer = rc.make_optimizer(config)
    starts = rc.regularisation_schedule(sizes, repeats)
    learner = rc.init_learner(haiku_to_flax(solver.params, len(layers)), optimizer)
    update = jax.jit(
        lambda learner, batch: rc.learner_update(
            learner, batch, starts, network.apply, optimizer, config
        )
    )
    rng = np.random.default_rng(3)
    reg_updates = []
    for _ in range(8):
        data = kuhn_data(rng)
        alpha, update_reg = solver._entropy_schedule(solver.learner_steps)
        (
            solver.params,
            solver.params_target,
            solver.params_prev,
            solver.params_prev_,
            solver.optimizer,
            solver.optimizer_target,
        ), logs = solver.update_parameters(
            solver.params,
            solver.params_target,
            solver.params_prev,
            solver.params_prev_,
            solver.optimizer,
            solver.optimizer_target,
            timestep(osr, data),
            alpha,
            solver.learner_steps,
            update_reg,
        )
        solver.learner_steps += 1
        packed, _ = pack(data, num_envs=7)
        learner, stats = update(learner, our_batch(packed, packed["done"]))
        reg_updates.append(bool(stats["reg_update"]))
        np.testing.assert_allclose(stats["loss"], logs["loss"], atol=ATOL, rtol=RTOL)
        for ours, ref in (
            (learner.params, solver.params),
            (learner.params_target, solver.params_target),
            (learner.params_prev, solver.params_prev),
            (learner.params_prev_, solver.params_prev_),
        ):
            assert_trees_close(
                ours, haiku_to_flax(ref, len(layers)), atol=1e-6, rtol=1e-5
            )
    assert reg_updates == [False, True, False, True, False, False, True, False]
    assert int(learner.learner_step) == solver.learner_steps


# =============================================================================
# Rollout windows and a short run (no OpenSpiel)
# =============================================================================


@pytest.mark.parametrize("num_steps", [1, 3, 8])
def test_windows_train_every_step_once(num_steps):
    """Episodes of 1..max_len steps in one env's stream, windows of
    context = max_len - 1 old steps and num_steps new ones."""
    rng = np.random.default_rng(num_steps)
    max_len = 5
    context = max_len - 1
    lengths = rng.integers(1, max_len + 1, 200)
    episode = np.repeat(np.arange(len(lengths)), lengths)
    done = np.zeros(len(episode), dtype=bool)
    done[np.cumsum(lengths) - 1] = True
    trained = np.zeros(len(episode), dtype=int)
    # the stream is preceded by `context` dummy steps that each end an episode
    stream_done = np.concatenate([np.ones(context, dtype=bool), done])
    num_windows = len(episode) // num_steps
    for k in range(num_windows):
        lo = k * num_steps  # window = stream steps lo .. lo + context + num_steps
        window = stream_done[lo : lo + context + num_steps]
        mask = np.asarray(
            rc.complete_episode_mask(jnp.asarray(window[:, None]), context)
        )[:, 0]
        index = np.arange(lo, lo + context + num_steps) - context  # in `episode`
        assert not mask[index < 0].any()
        trained[index[mask]] += 1
        # every marked episode lies entirely in the window
        for e in np.unique(episode[index[mask]]):
            assert set(np.flatnonzero(episode == e)) <= set(index[mask])
    # trained once iff the episode's last step was among the new steps
    processed = num_windows * num_steps
    episode_end = (np.cumsum(lengths) - 1)[episode]
    np.testing.assert_array_equal(trained, (episode_end < processed).astype(int))


def test_short_kuhn_run():
    config = dict(
        num_update_steps=6,
        num_envs=8,
        num_steps_per_env_per_update=3,
        policy_network_layers=[16, 16],
        learning_rate=5e-5,
        adam_b1=0.0,
        adam_b2=0.999,
        adam_eps=1e-7,
        clip_gradient=10_000,
        target_network_avg=0.001,
        entropy_schedule_size=[4],
        entropy_schedule_repeats=[1],
        eta_reward_transform=0.2,
        nerd_beta=2.0,
        nerd_clip=10_000,
        c_vtrace=1.0,
        eval_interval=3,
        exact_eval_interval=3,
        compare_episodes=8,
        env_kwargs={},
    )
    calls = []

    def log_fn(seed, learner_steps, metrics, exact_tables):
        calls.append(
            (int(seed), int(learner_steps), {k: float(v) for k, v in metrics.items()})
        )
        assert np.asarray(exact_tables["target"]).shape == (12, 2)
        np.testing.assert_allclose(
            np.asarray(exact_tables["online"]).sum(-1), 1.0, rtol=1e-5
        )

    game = kuhn_game(config)
    train = jax.jit(rc.make_train(config, KUHN, game, log_fn))
    final = train(jax.random.PRNGKey(0), 0, game.exact.tables)
    jax.effects_barrier()
    assert [c[1] for c in calls] == [3, 6]
    for _, _, stats in calls:
        assert np.isfinite(stats["loss"])
        assert 1.0 <= stats["ep_length_avg"] <= 3.0
        assert stats["trained_steps"] > 0
        assert stats["exact_due"] == 1.0
        assert 0.0 <= stats["win_rate_vs_random"] <= 1.0
    assert calls[0][2]["reg_update"] == 0 and calls[1][2]["reg_update"] == 1  # step 3
    assert int(final.learner.learner_step) == 6
    assert final.context.done.shape == (KUHN.max_episode_length(game.env) - 1, 8)
