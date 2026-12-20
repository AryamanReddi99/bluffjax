"""Checks for R-NaD beyond two-player turn-based games, in all ten games
(bluffjax/examples/rnad_common.py and the <game>_rnad.py scripts; the
OpenSpiel comparisons are in test_rnad.py):

- v-trace with more players, teams and truncation, and with simultaneous
  moves made turn-based by `interleave`, equals a slow plain-NumPy reference
  that computes every decision's targets from its segment of the episode
  (the rewards and regularisation terms up to the player's next decision);
  known_outcome leaves out exactly the last decision of every player in a
  truncated episode;
- the regularisation weights keep the transformed game zero-sum over the
  teams, and the teams given to R-NaD are the env's: partners are paid alike
  and the teams' payoffs sum to zero (Bluff, Kemps, Werewolf);
- every episode of random and raise-heavy play fits in the window
  (RNaDGame.max_episode_length bounds it);
- every game trains end to end for a few learner steps: results per
  eval_interval with the evaluation against random, the game metrics and
  the exact metrics where the game has them, truncations in Bluff, and half
  and full checkpoints that load back, through the head-to-head adapter and
  the exploiter's frozen policy too.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import pytest

from bluffjax.examples import exploiter_common as EC
from bluffjax.examples import rnad_common as rc
from bluffjax.examples.HUL.hul_rnad import HUL
from bluffjax.examples.HUNL.hunl_rnad import HUNL
from bluffjax.examples.bluff.bluff_rnad import BLUFF
from bluffjax.examples.five_card_draw.five_card_draw_rnad import FIVE_CARD_DRAW
from bluffjax.examples.goofspiel.goofspiel_rnad import GOOFSPIEL
from bluffjax.examples.head_to_head import participants as P
from bluffjax.examples.kemps.kemps_rnad import KEMPS
from bluffjax.examples.kuhn.kuhn_rnad import KUHN
from bluffjax.examples.leduc.leduc_rnad import LEDUC
from bluffjax.examples.run_utils import checkpoint_path, load_params, read_results
from bluffjax.examples.selfplay_common import is_parallel
from bluffjax.examples.seven_card_stud.seven_card_stud_rnad import SEVEN_CARD_STUD
from bluffjax.examples.werewolf.werewolf_rnad import WEREWOLF_GAME
from bluffjax.utils.paths import register_resolvers

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
# game -> (script directory, RNaDGame)
GAMES = {
    "kuhn": ("kuhn", KUHN),
    "leduc": ("leduc", LEDUC),
    "goofspiel": ("goofspiel", GOOFSPIEL),
    "hul": ("HUL", HUL),
    "hunl": ("HUNL", HUNL),
    "five_card_draw": ("five_card_draw", FIVE_CARD_DRAW),
    "seven_card_stud": ("seven_card_stud", SEVEN_CARD_STUD),
    "bluff": ("bluff", BLUFF),
    "kemps": ("kemps", KEMPS),
    "werewolf": ("werewolf", WEREWOLF_GAME),
}
ATOL = 1e-5
RTOL = 1e-5


def game_config(game: str, **overrides) -> dict:
    """The game's config_rnad.yaml, resolved (without Hydra's section)."""
    directory, _ = GAMES[game]
    config = OmegaConf.load(os.path.join(EXAMPLES, directory, "config_rnad.yaml"))
    del config["hydra"]
    register_resolvers()
    config = OmegaConf.to_container(config, resolve=True)
    config.update(overrides)
    return config


# =============================================================================
# v-trace: a plain-NumPy reference
# =============================================================================


def reference_targets(turns: list[dict], player: int, eta: float, c: float):
    """v-targets and q-values of `player`'s decisions in one env's stream of
    turns (dicts: player, valid, done, truncated (for `player`), v, mu, pi,
    log_reg, action, reward and reg_weight (`player`'s)). Episodes are the
    valid turns up to a done; lambda = 1, rho = inf.

    For the player's decision k at turn t_k, the turns after it up to its
    next decision (or the end of the episode) are o_1 .. o_j, with
    cs = pi(a) / mu(a) and e = -eta <pi, log_reg> * reg_weight:
        R_unc = sum over t_k, o_1 .. o_j of (r + e),
        R = r_{t_k} + sum_i (prod_{l<i} cs_{o_l}) e_{o_i}
                    + (prod_{l<=i} cs_{o_l}) r_{o_i},
        IS = prod_i cs_{o_i}, times 0 if the episode ends truncated after k,
        v_target_k = v + cs_k IS (R_unc + v_{k+1} - v)
                       + min(c, cs_k IS) (v_target_{k+1} - v_{k+1}),
        q_k = v - eta log_reg + onehot(a) / mu(a) (R + IS v_target_{k+1} - v),
    with v_{k+1} = v_target_{k+1} = 0 after the last decision. Returns
    {turn index: (v_target, q)}."""
    out = {}
    episode: list[int] = []
    for i, turn in enumerate(turns):
        if not turn["valid"]:
            episode = []
            continue
        episode.append(i)
        if not turn["done"]:
            continue
        own = [t for t in episode if turns[t]["player"] == player]
        end = episode[-1]
        next_v, next_vt = 0.0, 0.0
        for k in reversed(range(len(own))):
            t = own[k]
            stop = own[k + 1] if k + 1 < len(own) else end + 1
            after = [o for o in episode if t < o < stop]

            def cs(o):
                a = turns[o]["action"]
                return turns[o]["pi"][a] / turns[o]["mu"][a]

            def ent(o):
                tr = turns[o]
                return -eta * np.sum(tr["pi"] * tr["log_reg"]) * tr["reg_weight"]

            r_unc = sum(turns[o]["reward"] + ent(o) for o in [t] + after)
            r_cor, prod = turns[t]["reward"], 1.0
            for o in after:
                r_cor += prod * ent(o)
                prod *= cs(o)
                r_cor += prod * turns[o]["reward"]
            is_ = prod
            if k + 1 == len(own):
                next_v = next_vt = 0.0
                if turns[end]["truncated"]:
                    is_ = 0.0
            v = turns[t]["v"]
            weight = cs(t) * is_
            v_target = v + weight * (r_unc + next_v - v) + min(c, weight) * (
                next_vt - next_v
            )
            a = turns[t]["action"]
            q = v - eta * turns[t]["log_reg"]
            q[a] += (r_cor + is_ * next_vt - v) / turns[t]["mu"][a]
            out[t] = (v_target, q)
            next_v, next_vt = v, v_target
        episode = []
    return out


def random_streams(rng, T, B, num_players, num_actions, num_teams, turn_based=True):
    """B streams of episodes (lengths 1..6 steps, each episode truncated with
    probability 0.4, teams dealt per episode), the last incomplete episode
    invalid. Turn-based: one random player per step, fields (T, B, ...);
    simultaneous: every player at every step, decision fields (T, B, N, ...)."""
    dec = (T, B) if turn_based else (T, B, num_players)
    done = np.zeros((T, B), dtype=bool)
    valid = np.zeros((T, B), dtype=bool)
    trunc = np.zeros((T, B), dtype=bool)
    team = np.zeros((T, B, num_players), dtype=np.int32)
    for b in range(B):
        t = 0
        while True:
            n = int(rng.integers(1, 7))
            if t + n > T:
                break
            done[t + n - 1, b] = True
            valid[t : t + n, b] = True
            trunc[t + n - 1, b] = rng.random() < 0.4
            # every team gets a player, the rest at random
            assign = np.concatenate(
                [np.arange(num_teams), rng.integers(0, num_teams, num_players - num_teams)]
            )
            team[t : t + n, b] = rng.permutation(assign)
            t += n
    legal = rng.random(dec + (num_actions,)) < 0.7
    legal[..., 0] = True
    mu = rng.random(dec + (num_actions,)) * legal + 1e-2 * legal
    mu = (mu / mu.sum(-1, keepdims=True)).astype(np.float32)
    pi = rng.random(dec + (num_actions,)) * legal + 1e-2 * legal
    pi = (pi / pi.sum(-1, keepdims=True)).astype(np.float32)
    action = np.zeros(dec, dtype=np.int32)
    for idx in np.ndindex(*dec):
        action[idx] = rng.choice(num_actions, p=mu[idx] / mu[idx].sum())
    player = (
        rng.integers(0, num_players, dec)
        if turn_based
        else np.broadcast_to(np.arange(num_players), dec)
    ).astype(np.int32)
    reg_weight = jax.vmap(
        jax.vmap(lambda tm, p: rc.regularisation_weights(tm, p, num_teams))
    )(jnp.asarray(team), jnp.asarray(player))
    return dict(
        done=done,
        valid=valid,
        truncated=np.broadcast_to(trunc[..., None], (T, B, num_players)) & done[..., None],
        team=team,
        legal=legal,
        mu=mu,
        pi=pi,
        log_reg=(rng.normal(size=dec + (num_actions,)) * legal).astype(np.float32),
        action=action,
        player=player,
        reward=rng.normal(size=(T, B, num_players)).astype(np.float32),
        reg_weight=np.asarray(reg_weight),
        v=rng.normal(size=dec).astype(np.float32),
    )


def as_batch(d) -> rc.Batch:
    return rc.Batch(
        obs=jnp.zeros(d["player"].shape + (1,)),
        legal=jnp.asarray(d["legal"]),
        player_id=jnp.asarray(d["player"]),
        action=jnp.asarray(d["action"]),
        policy=jnp.asarray(d["mu"]),
        reward=jnp.asarray(d["reward"]),
        done=jnp.asarray(d["done"]),
        truncated=jnp.asarray(d["truncated"]),
        reg_weight=jnp.asarray(d["reg_weight"]),
        valid=jnp.asarray(d["valid"]),
    )


def our_targets(batch: rc.Batch, extra, player, eta, c):
    """rc.v_trace and rc.known_outcome of `player` on a turn-based batch;
    extra: (v, pi, log_reg) in the batch's layout."""
    v, pi, log_reg = (jnp.asarray(x) for x in extra)
    v_target, q = rc.v_trace(
        v,
        batch.valid,
        batch.done,
        batch.truncated[..., player],
        batch.player_id,
        batch.policy,
        pi,
        log_reg,
        jnp.where(batch.valid, batch.reg_weight[..., player], 0.0),
        jax.nn.one_hot(batch.action, pi.shape[-1]),
        batch.reward[..., player],
        player,
        eta=eta,
        lambda_=1.0,
        c=c,
        rho=np.inf,
    )
    known = rc.known_outcome(
        batch.done, batch.truncated[..., player], batch.player_id, player
    )
    return np.asarray(v_target), np.asarray(q), np.asarray(known)


def check_against_reference(batch: rc.Batch, extra, num_players, eta, c):
    b_np = jax.tree_util.tree_map(np.asarray, batch)
    v, pi, log_reg = (np.asarray(x) for x in extra)
    T, B = b_np.done.shape
    checked = 0
    for p in range(num_players):
        v_target, q, known = our_targets(batch, extra, p, eta, c)
        for b in range(B):
            turns = [
                dict(
                    player=b_np.player_id[t, b],
                    valid=b_np.valid[t, b],
                    done=b_np.done[t, b],
                    truncated=b_np.truncated[t, b, p],
                    v=float(v[t, b]),
                    mu=b_np.policy[t, b].astype(np.float64),
                    pi=pi[t, b].astype(np.float64),
                    log_reg=log_reg[t, b].astype(np.float64),
                    action=int(b_np.action[t, b]),
                    reward=float(b_np.reward[t, b, p]),
                    reg_weight=float(b_np.reg_weight[t, b, p]),
                )
                for t in range(T)
            ]
            ref = reference_targets(turns, p, eta, c)
            own = b_np.valid[:, b] & (b_np.player_id[:, b] == p)
            assert set(ref) == set(np.flatnonzero(own))
            for t, (ref_v, ref_q) in ref.items():
                np.testing.assert_allclose(v_target[t, b], ref_v, atol=ATOL, rtol=RTOL)
                np.testing.assert_allclose(q[t, b], ref_q, atol=ATOL, rtol=RTOL)
            assert not v_target[~own, b].any() and not q[~own, b].any()
            # unknown: the player's last decision in a truncated episode
            for t in np.flatnonzero(own):
                ends = np.flatnonzero(b_np.done[t:, b])[0] + t
                later = own[t + 1 : ends + 1].any()
                assert known[t, b] == (later or not b_np.truncated[ends, b, p])
            checked += len(ref)
    assert checked > 50


@pytest.mark.parametrize("num_players,num_teams", [(3, 3), (4, 2), (5, 2)])
def test_v_trace_n_players_teams_truncation_matches_reference(num_players, num_teams):
    rng = np.random.default_rng(10 * num_players + num_teams)
    d = random_streams(rng, T=30, B=5, num_players=num_players, num_actions=4,
                       num_teams=num_teams)
    assert d["truncated"].any() and (d["done"] & ~d["truncated"][..., 0]).any()
    check_against_reference(
        as_batch(d), (d["v"], d["pi"], d["log_reg"]), num_players, eta=0.3, c=0.8
    )


@pytest.mark.parametrize("num_players,num_teams", [(2, 2), (4, 2)])
def test_simultaneous_v_trace_matches_reference(num_players, num_teams):
    """interleave's turns: player 0 first, the step's rewards, done and
    truncation with the last turn; the reference builds them with loops."""
    rng = np.random.default_rng(num_players)
    T, B, N = 12, 4, num_players
    d = random_streams(rng, T=T, B=B, num_players=N, num_actions=3,
                       num_teams=num_teams, turn_based=False)
    batch = rc.interleave(as_batch(d))
    # The same turns by loops: (t, n) -> turn t * N + n.
    for t in range(T):
        for n in range(N):
            i = t * N + n
            last = n == N - 1
            assert int(batch.player_id[i, 0]) == n
            np.testing.assert_array_equal(batch.action[i], d["action"][t, :, n])
            np.testing.assert_array_equal(batch.policy[i], d["mu"][t, :, n])
            np.testing.assert_array_equal(batch.reg_weight[i], d["reg_weight"][t, :, n])
            np.testing.assert_array_equal(batch.done[i], d["done"][t] & last)
            np.testing.assert_array_equal(batch.valid[i], d["valid"][t])
            np.testing.assert_array_equal(
                batch.reward[i], d["reward"][t] * last
            )
            np.testing.assert_array_equal(
                batch.truncated[i], d["truncated"][t] & last
            )
    extra = tuple(
        jnp.swapaxes(jnp.asarray(d[k]), 1, 2).reshape((T * N, B) + d[k].shape[3:])
        for k in ("v", "pi", "log_reg")
    )
    check_against_reference(batch, extra, N, eta=0.2, c=1.0)


# =============================================================================
# Teams
# =============================================================================


@pytest.mark.parametrize("num_teams,num_players", [(2, 2), (3, 3), (2, 4), (2, 8), (4, 8)])
def test_regularisation_weights_zero_sum_over_teams(num_teams, num_players):
    rng = np.random.default_rng(num_players)
    team = jnp.asarray(rng.permutation(np.arange(num_players) % num_teams))
    for acting in range(num_players):
        w = np.asarray(rc.regularisation_weights(team, jnp.int32(acting), num_teams))
        assert w[acting] == 1.0
        np.testing.assert_array_equal(w[np.asarray(team) == int(team[acting])], 1.0)
        # one member per team: the teams' transformed rewards sum to zero
        first = [int(np.flatnonzero(np.asarray(team) == k)[0]) for k in range(num_teams)]
        np.testing.assert_allclose(w[first].sum(), 0.0, atol=1e-6)
    np.testing.assert_array_equal(
        rc.regularisation_weights(jnp.arange(2), jnp.int32(0), 2), [1.0, -1.0]
    )


@pytest.mark.parametrize("game", ["bluff", "kemps", "werewolf"])
def test_teams_are_the_envs(game):
    """In complete games of random play, players of one team (RNaDGame.teams,
    or every player its own) are paid alike and the teams' payoffs sum to
    zero, as R-NaD's reward transformation assumes."""
    config = game_config(game, exact_eval_interval=0)
    spec = GAMES[game][1]
    env = spec.make_game(config).env
    if spec.teams is None:
        num_teams, team_of = env.num_agents, lambda s: jnp.arange(env.num_agents)
    else:
        num_teams, team_of = spec.teams(env)
    num = 64
    states, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), num))
    teams = np.asarray(jax.vmap(team_of)(states))

    def body(carry):
        states, finished, returns, cut, rng = carry
        rng, k_act, k_step = jax.random.split(rng, 3)
        mask = jax.vmap(env.get_avail_actions)(states)
        action = jax.random.categorical(k_act, jnp.where(mask, 0.0, -jnp.inf))
        nxt, _, reward, absorbing, done, _ = jax.vmap(env.step_env)(
            jax.random.split(k_step, num), states, action
        )
        live = ~finished
        states = jax.tree_util.tree_map(
            lambda n, o: jnp.where(live.reshape((-1,) + (1,) * (n.ndim - 1)), n, o),
            nxt,
            states,
        )
        returns = returns + jnp.where(live[:, None], reward, 0.0)
        cut = cut | (live & done & ~absorbing.all(-1))
        return states, finished | done, returns, cut, rng

    init = (states, jnp.zeros(num, bool), jnp.zeros((num, env.num_agents)),
            jnp.zeros(num, bool), jax.random.PRNGKey(1))
    _, _, returns, cut, _ = jax.lax.while_loop(lambda c: ~c[1].all(), body, init)
    returns, cut = np.asarray(returns), np.asarray(cut)
    decided = 0
    for g in range(num):
        team_return = {}
        for p in range(env.num_agents):
            team_return.setdefault(int(teams[g, p]), set()).add(round(float(returns[g, p]), 5))
        assert all(len(v) == 1 for v in team_return.values()), (g, team_return)
        assert len(team_return) == num_teams
        first_of_team = [list(teams[g]).index(t) for t in team_return]
        np.testing.assert_allclose(returns[g, first_of_team].sum(), 0.0, atol=1e-5)
        if cut[g]:
            np.testing.assert_array_equal(returns[g], 0.0)  # no outcome
        else:
            decided += 1
    assert decided > 0


# =============================================================================
# Episode lengths
# =============================================================================


@pytest.mark.parametrize("game", list(GAMES))
def test_episodes_fit_the_window(game):
    """Random play, and play that raises whenever action 1 (the raise of the
    poker envs) is legal with probability 0.5 or 0.9, never exceeds
    RNaDGame.max_episode_length."""
    config = game_config(game, exact_eval_interval=0)
    spec = GAMES[game][1]
    env = spec.make_game(config).env
    bound = min(spec.max_episode_length(env), env.horizon)
    parallel = is_parallel(env)
    num = 512

    def lengths(rng, raise_prob):
        states, _ = jax.vmap(env.reset)(jax.random.split(rng, num))

        def body(carry):
            states, finished, length, rng = carry
            rng, k_act, k_raise, k_step = jax.random.split(rng, 4)
            mask = jax.vmap(env.get_avail_actions)(states)
            action = jax.random.categorical(k_act, jnp.where(mask, 0.0, -jnp.inf))
            if not parallel:
                raise_ = (jax.random.uniform(k_raise, (num,)) < raise_prob) & mask[:, 1]
                action = jnp.where(raise_, 1, action)
            nxt, _, _, _, done, _ = jax.vmap(env.step_env)(
                jax.random.split(k_step, num), states, action
            )
            live = ~finished
            states = jax.tree_util.tree_map(
                lambda n, o: jnp.where(live.reshape((-1,) + (1,) * (n.ndim - 1)), n, o),
                nxt,
                states,
            )
            return states, finished | done, length + live, rng

        init = (states, jnp.zeros(num, bool), jnp.zeros(num, jnp.int32), rng)
        return jax.lax.while_loop(lambda c: ~c[1].all(), body, init)[2]

    for i, raise_prob in enumerate((0.0,) if parallel else (0.0, 0.5, 0.9)):
        length = np.asarray(jax.jit(lengths, static_argnums=1)(
            jax.random.PRNGKey(i), raise_prob
        ))
        assert length.max() <= bound, (game, raise_prob, length.max(), bound)


def test_poker_bounds():
    assert rc.no_limit_raises_bound(2, 100) == 12  # pots 3, 4, 6, ..., 141; 2 all-ins
    assert rc.betting_steps_bound(2, 4, 16) == 24  # e.g. x r r r r c on every street
    config = game_config("hul")
    assert HUL.max_episode_length(HUL.make_game(config).env) == 24


# =============================================================================
# End to end
# =============================================================================

TINY = dict(
    num_update_steps=4,
    eval_interval=2,
    num_envs=4,
    num_steps_per_env_per_update=3,
    num_seeds=2,
    compare_episodes=4,
    policy_network_layers=[16],
    wandb=False,
)
# Werewolf: games of up to 16 steps end within the tiny run
TINY_STEPS = {"werewolf": 40}
# env settings that keep a tiny CPU run small, or exercise a feature
TINY_ENV = {
    "goofspiel": {"num_agents": 2, "num_cards": 4},  # exact evaluation
    "bluff": {"num_agents": 3, "num_ranks": 13, "num_suits": 4, "num_decks": 1,
              "horizon": 8},  # most games truncated
}


def tiny_run(game: str, tmp_path) -> tuple[str, dict]:
    overrides = dict(TINY, save_dir=str(tmp_path))
    if game in TINY_STEPS:
        overrides["num_steps_per_env_per_update"] = TINY_STEPS[game]
    if game in TINY_ENV:
        overrides["env_kwargs"] = TINY_ENV[game]
    if "exact_eval_interval" in game_config(game):
        overrides["exact_eval_interval"] = 2
    config = game_config(game, **overrides)
    run_dir = rc.run(dict(config), GAMES[game][1])
    return run_dir, config


@pytest.mark.parametrize("game", list(GAMES))
def test_tiny_run(game, tmp_path):
    run_dir, config = tiny_run(game, tmp_path)
    spec = GAMES[game][1]
    gm_game = spec.make_game(config)
    env = gm_game.env
    saved = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    assert saved["half_update_steps"] == 2

    records = read_results(run_dir)
    assert sorted((r["seed_index"], r["update_step"]) for r in records) == [
        (0, 2), (0, 4), (1, 2), (1, 4)
    ]
    per_step = config["num_envs"] * config["num_steps_per_env_per_update"]
    for seed in range(config["num_seeds"]):
        assert sum(r["trained_steps"] for r in records if r["seed_index"] == seed) > 0
    for r in records:
        assert r["env_steps"] == r["update_step"] * per_step
        for key in ("loss", "loss_v", "loss_nerd", "grad_norm", "alpha",
                    "trained_steps", "ep_length_avg"):
            assert np.isfinite(r[key]), key
        for key in ("win_rate_vs_random", "loss_rate_vs_random", "draw_rate_vs_random",
                    "avg_return_vs_random", "avg_episode_length_vs_random"):
            assert key in r, key
        assert r["win_rate_vs_random"] + r["loss_rate_vs_random"] + r[
            "draw_rate_vs_random"] == pytest.approx(1.0)
        if gm_game.step_metrics is not None:
            names = {f"game/{n}" for n in gm_game.step_metrics.rate_names}
            assert names <= set(r), names - set(r)
        if gm_game.exact is not None:
            for key in ("exploitability", "exploitability_online", "value_vs_random"):
                assert np.isfinite(r[key]), key
            assert r["exploitability"] >= -1e-6
    assert (gm_game.exact is not None) == (game in ("kuhn", "leduc", "goofspiel"))
    if game == "bluff":
        assert max(r["episodes_truncated_frac"] for r in records) > 0.5
    else:
        assert all(r["episodes_truncated_frac"] == 0.0 for r in records)

    # checkpoints: params_target at half and full, loading back strictly
    network = rc.RNaDNetwork(env.num_actions, tuple(config["policy_network_layers"]))
    template = network.init(jax.random.PRNGKey(0), P.one_observation(env))
    for i in range(config["num_seeds"]):
        half, full = (
            load_params(checkpoint_path(run_dir, stage, "policy", i), template)
            for stage in ("half", "full")
        )
        leaves = zip(jax.tree_util.tree_leaves(half), jax.tree_util.tree_leaves(full))
        assert any(not np.array_equal(a, b) for a, b in leaves)


@pytest.mark.parametrize("game", ["leduc", "kemps"])
def test_rnad_checkpoint_in_head_to_head(game, tmp_path):
    """participants' R-NaD adapter plays the checkpoint's softmax policy."""
    run_dir, config = tiny_run(game, tmp_path)
    env = GAMES[game][1].make_game(config).env
    policy = P.METHODS["R-NaD"].load(run_dir, config, env, "full", 1)
    network = rc.RNaDNetwork(env.num_actions, tuple(config["policy_network_layers"]))
    params = load_params(
        checkpoint_path(run_dir, "full", "policy", 1),
        network.init(jax.random.PRNGKey(0), P.one_observation(env)),
    )
    states, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(2), 8))
    legal = jax.vmap(env.get_avail_actions)(states)
    want = jax.nn.softmax(
        jnp.where(legal, network.apply(params, obs)[0], -jnp.inf), axis=-1
    )
    np.testing.assert_allclose(policy.probs(policy.params, obs, legal), want, atol=1e-6)
    action = policy.act(policy.params, P.one_observation(env), legal.reshape(
        (-1, legal.shape[-1]))[0], jax.random.PRNGKey(3))
    assert bool(legal.reshape((-1, legal.shape[-1]))[0][action])


@pytest.mark.parametrize("game", ["kuhn", "goofspiel"])
def test_rnad_checkpoint_as_frozen_policy(game, tmp_path):
    """exploiter_common.load_frozen's rnad entry gives the checkpoint's
    softmax policy over the legal actions."""
    run_dir, config = tiny_run(game, tmp_path)
    env = GAMES[game][1].make_game(config).env
    env_id = {"kuhn": "kuhn_poker", "goofspiel": "goofspiel"}[game]
    frozen = EC.load_frozen(
        {"method": "rnad", "run_dir": run_dir, "stage": "half", "seed_index": 0}, env, env_id
    )
    network = rc.RNaDNetwork(env.num_actions, tuple(config["policy_network_layers"]))
    params = load_params(
        checkpoint_path(run_dir, "half", "policy", 0),
        network.init(jax.random.PRNGKey(0), EC.one_observation(env)),
    )
    states, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(4), 8))
    legal = jax.vmap(env.get_avail_actions)(states)
    got = np.asarray(frozen.probs(frozen.params, obs, legal))
    want = jax.nn.softmax(
        jnp.where(legal, network.apply(params, obs)[0], -jnp.inf), axis=-1
    )
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert np.all(got[~np.asarray(legal)] == 0.0)
