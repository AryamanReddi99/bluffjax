"""PPO-NFSP and PQN-NFSP (bluffjax/examples/nfsp_common.py) in the games
without an exact evaluation, and those games' evaluation against random
(selfplay_common's Game.vs_random).

The evaluation of the turn-based games (Bluff, 5-Card Draw, 7-Card Stud,
Werewolf):
- it plays exactly num_games games, each until it is over: with an env that
  pays every player 1 on the step that ends the game (done) and 0
  otherwise, the learner's return is 1 in every game;
- the learner's seat rotates (game g: seat (offset + g) % num_agents) from a
  random offset, so the seats are used equally up to one game; in Werewolf
  the learner plays every player of one team, the werewolves and the
  village alternating from a random start;
- a uniformly random learner against random opponents gets the symmetric
  values: as many wins as losses with two players, a third to two thirds
  of the decided three-player Bluff games, a mean return of 0 in the
  zero-sum games (poker);
- a rate with no games behind it is NaN: the win rate of the decided games
  when every game is a draw, Werewolf's win rate as a team the learner
  didn't play.

A tiny run of every game's config_{ppo,pqn}_nfsp.yaml (also Goofspiel and
Kemps, simultaneous moves) through selfplay_common.run, two seeds vmapped:
- the evaluation runs after updates 0 and 2 only (compare_interval 2, the
  last update 2), for both seeds and both policies (the average policy,
  {stat}_vs_random, and the BR, {stat}_br_vs_random), each playing
  compare_episodes complete games (counted as above) with the learner's seat
  rotating over all num_agents seats (Bluff's config plays 3);
- the step-based game metrics are split by the policy the credited player
  follows in its game: per update, the game/ and game_br/ decisions add up
  to the rollout's and the BR's share is br_decision_frac, every game that
  ended is credited once to each player, with its length, and the metric
  carry persists across updates (hands spanning two rollouts);
- every rate of the game's metrics is NaN exactly when its count is 0 and
  otherwise a share of whole events (5-Card Draw and 7-Card Stud: of the
  documented denominators), for both policies, which both see events.
"""

import copy
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import WEREWOLF
from bluffjax.metrics import credit, masked_totals

KEY = jax.random.PRNGKey(0)
TURN_BASED = ("bluff", "five_card_draw", "seven_card_stud", "werewolf")
ENV_KWARGS = {
    "bluff": dict(num_agents=2, horizon=200),
    "five_card_draw": dict(num_agents=2),
    "seven_card_stud": dict(num_agents=2),
    "werewolf": dict(num_agents=6),
}
EVAL_STATS = (
    "win_rate",
    "loss_rate",
    "draw_rate",
    "win_rate_decided",
    "avg_return",
    "avg_episode_length",
)
WEREWOLF_STATS = ("werewolf_win_rate", "human_win_rate", "learner_werewolf_frac")


@pytest.fixture(scope="module")
def sc():
    """The training code needs the `baselines` extra (distrax, optax, hydra)."""
    for module in ("distrax", "optax", "hydra"):
        pytest.importorskip(module)
    from bluffjax.examples import selfplay_common

    return selfplay_common


def _game(sc, game, **env_kwargs):
    return getattr(sc, f"{game}_game")({"env_kwargs": env_kwargs})


def counting_env(env):
    """A copy of env whose step_env pays every player 1 on a step with done
    (the game ended or reached the horizon) and 0 otherwise, so a player's
    return counts the ends of its game."""
    base = type(env)

    class CountingEnv(base):
        def step_env(self, rng, state, action):
            state, obs, reward, absorbing, done, info = base.step_env(
                self, rng, state, action
            )
            reward = jnp.where(done, 1.0, 0.0) * jnp.ones_like(reward)
            return state, obs, reward, absorbing, done, info

    counting = copy.copy(env)
    counting.__class__ = CountingEnv
    return counting


def _games_of(sc, monkeypatch, vs_random, num_games):
    """rng -> the SeatGames the evaluation vs_random plays (random learner)."""
    real = sc.play_seat_games

    def run(rng):
        played = []

        def spy(*args):
            played.append(real(*args))
            return played[-1]

        monkeypatch.setattr(sc, "play_seat_games", spy)
        vs_random(sc._act_random, None, num_games, rng)
        monkeypatch.setattr(sc, "play_seat_games", real)
        return played[0]

    return run


def _np(tree):
    return jax.tree_util.tree_map(np.asarray, tree)


# =============================================================================
# The evaluation of the turn-based games
# =============================================================================


@pytest.mark.parametrize("game", TURN_BASED)
def test_plays_exactly_num_games_complete_games(sc, monkeypatch, game):
    env = counting_env(make(game, **ENV_KWARGS[game]))
    builder = sc.werewolf_vs_random if game == "werewolf" else sc.one_seat_vs_random
    vs_random = builder(env)
    for num_games in (1, 10, 37):
        play = _games_of(sc, monkeypatch, vs_random, num_games)
        games = jax.jit(play)(jax.random.PRNGKey(num_games))
        result = _np(games.result())
        assert result.ret.shape == result.length.shape == (num_games,)
        # every game ended exactly once (and nothing was counted after its end)
        np.testing.assert_array_equal(result.ret, np.ones(num_games))
        assert (result.length >= 1).all() and (result.length <= env.horizon).all()
        np.testing.assert_array_equal(result.win + result.loss + result.draw, 1.0)
        metrics = jax.jit(lambda k: vs_random(sc._act_random, None, num_games, k))(KEY)
        assert float(metrics["avg_return_vs_random"]) == 1.0


@pytest.mark.parametrize("game", [g for g in TURN_BASED if g != "werewolf"])
def test_learner_seat_rotates(sc, monkeypatch, game):
    g = _game(sc, game, **dict(ENV_KWARGS[game], num_agents=3))
    play = _games_of(sc, monkeypatch, g.vs_random, 10)
    seats = np.asarray(jax.jit(jax.vmap(lambda k: play(k).seats))(jax.random.split(KEY, 60)))
    assert (seats.sum(-1) == 1).all()
    seats = seats.argmax(-1)
    for row in seats:
        np.testing.assert_array_equal(row, (row[0] + np.arange(10)) % 3)
    assert set(seats[:, 0]) == {0, 1, 2}  # random start seat


def test_werewolf_learner_plays_one_team(sc, monkeypatch):
    g = _game(sc, "werewolf", **ENV_KWARGS["werewolf"])
    play = _games_of(sc, monkeypatch, g.vs_random, 10)
    games = jax.jit(jax.vmap(play))(jax.random.split(KEY, 40))
    seats, roles = np.asarray(games.seats), np.asarray(games.states.roles)
    werewolves = roles == WEREWOLF
    side = (seats & werewolves).any(-1)  # the learner plays the werewolves
    np.testing.assert_array_equal(seats, werewolves == side[..., None])
    for row in side:
        np.testing.assert_array_equal(row, (row[0] + np.arange(10)) % 2)
    assert set(side[:, 0]) == {False, True}  # random start


@pytest.mark.parametrize("game", [g for g in TURN_BASED if g != "werewolf"])
@pytest.mark.parametrize("num_agents", [2, 3])
def test_random_learner_against_random_is_symmetric(sc, monkeypatch, game, num_agents):
    """Uniformly random play against itself, the seats used equally: with two
    players a win of one seat is a loss of the other, so wins and losses are
    equally likely; a three-player Bluff game leaves one or two players with
    less than an equal share of the cards (a win), so the learner wins a
    third to two thirds of the decided games; poker is zero-sum, so the mean
    return is 0."""
    from bluffjax.examples.eval_common import eval_metrics

    kwargs = dict(ENV_KWARGS[game], num_agents=num_agents)
    if game == "bluff":
        kwargs["horizon"] = 4000  # nearly every random game ends
    g = _game(sc, game, **kwargs)
    num_games = 1200 if game == "bluff" else 3000  # multiples of 2 and 3
    games = jax.jit(_games_of(sc, monkeypatch, g.vs_random, num_games))(jax.random.PRNGKey(7))
    result = _np(games.result())
    seat = np.asarray(games.seats).argmax(-1)
    np.testing.assert_array_equal(np.bincount(seat), num_games // num_agents)
    win, loss, draw = result.win.sum(), result.loss.sum(), result.draw.sum()
    assert win + loss + draw == num_games
    if num_agents == 2:
        assert abs(win - loss) < 5 * np.sqrt(win + loss), (win, loss)
        assert draw <= 0.05 * num_games  # Bluff: equal hands or the horizon; poker: split pots
    elif game == "bluff":
        rate = win / (win + loss)
        slack = 5 * np.sqrt(0.25 / (win + loss))
        assert 1 / 3 - slack < rate < 2 / 3 + slack, rate
    if game == "bluff":
        assert draw <= 0.05 * num_games
    else:
        se = result.ret.std() / np.sqrt(num_games)
        assert abs(result.ret.mean()) < 5 * se, (result.ret.mean(), se)
    metrics = _np(eval_metrics("x", games.result()))
    assert set(metrics) == {f"{stat}_x" for stat in EVAL_STATS}
    np.testing.assert_allclose(metrics["win_rate_x"], win / num_games, rtol=1e-6)
    np.testing.assert_allclose(metrics["win_rate_decided_x"], win / (win + loss), rtol=1e-6)
    np.testing.assert_allclose(metrics["avg_return_x"], result.ret.mean(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(metrics["avg_episode_length_x"], result.length.mean(), rtol=1e-6)


def test_rates_without_games_are_nan(sc):
    from bluffjax.examples.eval_common import EvalResult, eval_metrics

    zeros, ones = jnp.zeros(4), jnp.ones(4)
    draws = EvalResult(win=zeros, loss=zeros, draw=ones, ret=zeros, length=ones)
    metrics = _np(eval_metrics("br_vs_random", draws))
    assert np.isnan(metrics["win_rate_decided_br_vs_random"])
    assert metrics["draw_rate_br_vs_random"] == 1.0
    assert metrics["win_rate_br_vs_random"] == metrics["loss_rate_br_vs_random"] == 0.0
    decided = draws._replace(
        win=jnp.array([1.0, 0.0, 1.0, 1.0]), loss=jnp.array([0.0, 1.0, 0.0, 0.0]),
        draw=zeros,
    )
    metrics = _np(eval_metrics("vs_random", decided))
    np.testing.assert_allclose(metrics["win_rate_decided_vs_random"], 0.75)
    # Werewolf, one game: the learner played one team only
    g = _game(sc, "werewolf", **ENV_KWARGS["werewolf"])
    for seed in range(4):
        metrics = _np(g.vs_random(sc._act_random, None, 1, jax.random.PRNGKey(seed)))
        werewolf = metrics["learner_werewolf_frac_vs_random"] == 1.0
        played, other = ("werewolf", "human") if werewolf else ("human", "werewolf")
        assert metrics[f"{played}_win_rate_vs_random"] == metrics["win_rate_vs_random"]
        assert np.isnan(metrics[f"{other}_win_rate_vs_random"])


# =============================================================================
# Tiny NFSP runs
# =============================================================================

NUM_ENVS, NUM_STEPS, U = 8, 16, 3  # evaluations after updates 0 and 2
E = 4  # compare_episodes
# example folder, extra settings: games that end within the rollouts
RUNS = {
    "bluff": ("bluff", {"env_kwargs.horizon": 12}),
    "five_card_draw": ("five_card_draw", {}),
    "seven_card_stud": ("seven_card_stud", {}),
    "werewolf": ("werewolf", {"env_kwargs.num_agents": 5, "env_kwargs.num_werewolves": 1}),
    "goofspiel": ("goofspiel", {}),
    "kemps": ("kemps", {}),
}
RUN_PAIRS = [(g, a) for g in RUNS for a in ("ppo", "pqn")]
# The denominator (logged as n_<name>) of every rate of a game.
DENOMINATORS = {
    "five_card_draw": {
        "cards_drawn": "n_draws",
        "draw_improve_rate": "n_draws_known",
        "snow_rate": "n_high_card_draws",
        "snow_success": "n_snows",
        "postdraw_bluff_rate": "n_postdraw_aggressive",
        "postdraw_bluff_success": "n_postdraw_bluffs",
        "postdraw_correct_fold_rate": "n_postdraw_folds",
    },
    "seven_card_stud": {
        "bluff_rate": "n_aggressive",
        "bluff_success": "n_bluffs",
        "correct_fold_rate": "n_folds",
        "bluff_rate_board_ahead": "n_aggressive_board_ahead",
        "bluff_success_board_ahead": "n_bluffs_board_ahead",
        "bluff_rate_board_not_ahead": "n_aggressive_board_not_ahead",
        "bluff_success_board_not_ahead": "n_bluffs_board_not_ahead",
        "steal_success": "n_steals",
        **{f"fold_street_{k}": "n_hands" for k in range(3, 8)},
        "showdown_rate": "n_hands",
    },
    "bluff": {"lie_rate": "n_plays"},
    "werewolf": {
        "villager_vote_accuracy": "n_villager_votes",
        "seer_report_rate": "n_seer_claim_turns",
    },
}


def probed(gm, rollout_steps: int, parallel: bool):
    """The game metrics gm, also counting under probe_: every decision for its
    player and, at the end of a game, the game and its length (from the
    carry) for every player, and as probe_spanning the games that started
    before the current rollout (the carry also holds the env's step count
    since training started)."""

    class Probed(type(gm)):
        def init_carry(self):
            return (gm.init_carry(), jnp.int32(0), jnp.int32(0))

        def step(self, carry, state, action, next_state, reward, done, info, probs=None):
            inner, length, t = carry
            inner, counts = gm.step(inner, state, action, next_state, reward, done, info, probs)
            length = length + 1
            everyone = jnp.ones(self.num_agents, jnp.float32) * done
            if parallel:
                decisions = jnp.ones(self.num_agents, jnp.float32)
            else:
                decisions = credit(self.num_agents, state.current_player_idx)
            counts = {
                **counts,
                "probe_decisions": decisions,
                "probe_games": everyone,
                "probe_length": everyone * length,
                "probe_spanning": everyone * (length > t % rollout_steps + 1),
            }
            return (inner, jnp.where(done, 0, length), t + 1), counts

        def summarize(self, totals):
            probe = {k: v for k, v in totals.items() if k.startswith("probe_")}
            rest = {k: v for k, v in totals.items() if not k.startswith("probe_")}
            return {**gm.summarize(rest), **probe}

    out = copy.copy(gm)
    out.__class__ = Probed
    return out


def _metric_keys(game: str, env) -> set[str]:
    """Every key the game's metrics log, from one step of the env."""
    from bluffjax.metrics import make_metrics

    gm = make_metrics(game, env)
    state, _ = env.reset(KEY)
    mask = env.get_avail_actions(state)
    action = jnp.argmax(mask, axis=-1)
    next_state, _, reward, _, done, info = env.step(KEY, state, action)
    if game == "kemps":
        info = {**info, "order": env.step_order(KEY)}
    probs = mask / mask.sum(-1, keepdims=True)
    if probs.ndim == 1:
        probs = jnp.broadcast_to(probs, (env.num_agents,) + probs.shape)
    _, counts = gm.step(gm.init_carry(), state, action, next_state, reward, done, info, probs)
    keys = gm.summarize(masked_totals(counts, jnp.ones(env.num_agents, bool)))
    assert set(gm.rate_names) <= set(keys)
    return set(keys)


def _check_game_metrics(game: str, keys: set[str], records: list[dict]) -> None:
    """Each rate of DENOMINATORS is NaN exactly when its denominator is 0 and
    otherwise in [0, 1] (cards_drawn in [0, 5]), its numerator (rate x
    denominator) a whole number of events at most the denominator; every
    count is a whole number; both policies see events."""
    denominators = DENOMINATORS.get(game, {})
    if game in ("five_card_draw", "seven_card_stud"):
        assert {k for k in keys if not k.startswith("n_")} == set(denominators)
    for row in records:
        for prefix in ("game", "game_br"):
            for key in keys:
                value = row[f"{prefix}/{key}"]
                if key.startswith("n_"):
                    assert value >= 0 and value == int(value), (prefix, key, value)
                elif key not in denominators:
                    assert math.isnan(value) or np.isfinite(value), (prefix, key, value)
                    continue
                else:
                    n = row[f"{prefix}/{denominators[key]}"]
                    assert math.isnan(value) == (n == 0), (prefix, key, value, n)
                    if n == 0:
                        continue
                    top = 5 if key == "cards_drawn" else 1
                    assert 0 <= value <= top, (prefix, key, value)
                    numerator = value * n
                    assert numerator == pytest.approx(round(numerator), abs=1e-3)
                    assert round(numerator) <= top * n, (prefix, key, value, n)
        if game == "seven_card_stud":
            for prefix in ("game", "game_br"):
                if row[f"{prefix}/n_hands"] > 0:
                    total = row[f"{prefix}/showdown_rate"] + sum(
                        row[f"{prefix}/fold_street_{k}"] for k in range(3, 8)
                    )
                    assert total == pytest.approx(1.0, abs=1e-5)
    counted = {
        "bluff": "n_plays", "werewolf": "n_villager_votes", "five_card_draw": "n_draws",
        "seven_card_stud": "n_hands", "goofspiel": "n_choices", "kemps": "n_signals",
    }[game]
    for prefix in ("game", "game_br"):
        assert sum(r[f"{prefix}/{counted}"] for r in records) > 0, (prefix, counted)


@pytest.mark.parametrize("game, algo", RUN_PAIRS, ids=[f"{g}_{a}" for g, a in RUN_PAIRS])
def test_nfsp_run(sc, monkeypatch, tmp_path, game, algo):
    from omegaconf import OmegaConf

    from bluffjax.examples.nfsp_common import PPONFSP, PQNNFSP
    from bluffjax.examples.run_utils import read_results
    from bluffjax.utils.paths import register_resolvers
    from bluffjax import metrics as M

    folder, settings = RUNS[game]
    register_resolvers()
    path = os.path.join(os.path.dirname(sc.__file__), folder, f"config_{algo}_nfsp.yaml")
    config = OmegaConf.load(path)
    del config["hydra"]
    config.merge_with_dotlist([f"{k}={v}" for k, v in {
        "num_timesteps": U * NUM_ENVS * NUM_STEPS,
        "num_envs": NUM_ENVS,
        "num_steps_per_env_per_update": NUM_STEPS,
        "num_epochs": 1,
        "num_minibatches": 2,
        "fc_dim_size": 16,
        "sl_reservoir_capacity": 256,
        "sl_batch_size": 16,
        "sl_num_steps_per_update": 2,
        "num_seeds": 2,
        "anticipatory_eta": 0.5,
        "compare": True,
        "compare_episodes": E,
        "compare_interval": 2,
        "save_checkpoints": False,
        "save_dir": str(tmp_path),
        "wandb": False,
        **settings,
    }.items()])
    config = OmegaConf.to_container(config, resolve=True)
    env_kwargs = config["env_kwargs"]
    env = make(game, **env_kwargs)
    parallel = sc.is_parallel(env)
    P = env.num_agents

    # the game metrics with the probe counts
    monkeypatch.setattr(
        sc, "make_metrics", lambda env_id, e: probed(M.make_metrics(env_id, e), NUM_STEPS, parallel)
    )
    # the evaluation's games: in an env that pays 1 at every game end
    played = []
    if not parallel:
        real = sc.play_seat_games

        def spy(env, *args):
            games = real(counting_env(env), *args)
            werewolves = (
                games.states.roles == WEREWOLF if game == "werewolf" else games.seats
            )
            jax.debug.callback(
                lambda *a: played.append([np.asarray(x) for x in a]),
                games.result().ret, games.seats, werewolves,
            )
            return games

        monkeypatch.setattr(sc, "play_seat_games", spy)

    algorithm = {"ppo": PPONFSP, "pqn": PQNNFSP}[algo]
    run_dir = sc.run(config, getattr(sc, f"{game}_game"), algorithm)
    jax.effects_barrier()
    records = read_results(run_dir)
    assert sorted((r["seed_index"], r["update_step"]) for r in records) == [
        (i, u) for i in range(2) for u in range(U)
    ]

    # the evaluation: after updates 0 and 2, both policies, every seed
    stats = EVAL_STATS + (WEREWOLF_STATS if game == "werewolf" else ())
    want = {f"{stat}_{p}vs_random" for stat in stats for p in ("", "br_")}
    for r in records:
        evaluated = {k for k in r if "_vs_" in k}
        assert evaluated == (want if r["update_step"] in (0, 2) else set()), r["update_step"]
        for name in ("vs_random", "br_vs_random"):
            if r["update_step"] in (0, 2):
                total = sum(r[f"{x}_rate_{name}"] for x in ("win", "loss", "draw"))
                assert total == pytest.approx(1.0, abs=1e-6)
                assert r[f"avg_episode_length_{name}"] >= 1.0
                if not parallel:  # the counting env: one end per game
                    assert r[f"avg_return_{name}"] == pytest.approx(1.0)
    if not parallel:
        ret = np.concatenate([a[0].reshape(-1, E) for a in played])
        seats = np.concatenate([a[1].reshape(-1, E, P) for a in played])
        side = np.concatenate([a[2].reshape(-1, E, P) for a in played])
        # 2 evaluations x 2 policies x 2 seeds, E complete games each
        assert ret.shape == (8, E)
        np.testing.assert_array_equal(ret, 1.0)
        for s, w in zip(seats, side):
            if game == "werewolf":  # one whole team, alternating
                team = (s & w).any(-1)
                np.testing.assert_array_equal(s, w == team[:, None])
                np.testing.assert_array_equal(team, (team[0] + np.arange(E)) % 2)
            else:  # one seat, rotating over all of them
                assert (s.sum(-1) == 1).all()
                seat = s.argmax(-1)
                np.testing.assert_array_equal(seat, (seat[0] + np.arange(E)) % P)

    # the game metrics, split by the credited player's policy in its game
    decisions = NUM_ENVS * NUM_STEPS * (P if parallel else 1)
    spanning = 0.0
    for r in records:
        assert r["env_steps"] == (r["update_step"] + 1) * NUM_ENVS * NUM_STEPS
        both = lambda k: r[f"game/{k}"] + r[f"game_br/{k}"]
        assert both("probe_decisions") == decisions
        assert r["game_br/probe_decisions"] == pytest.approx(
            r["br_decision_frac"] * decisions, abs=1e-3
        )
        games = r["episodes_completed"]
        assert both("probe_games") == P * games
        assert both("probe_length") == pytest.approx(P * r["ep_length_avg"] * games, rel=1e-5)
        spanning += both("probe_spanning")
    assert sum(r["episodes_completed"] for r in records) > 0
    assert spanning > 0  # some games span two rollouts
    keys = _metric_keys(game, env)
    assert all({f"{p}/{k}" for p in ("game", "game_br") for k in keys} <= set(r) for r in records)
    _check_game_metrics(game, keys, records)
    if game == "goofspiel":  # every player bids every round
        for r in records:
            both = r["game/n_player_rounds"] + r["game_br/n_player_rounds"]
            assert both == decisions
            assert r["game/n_player_games"] + r["game_br/n_player_games"] == P * r[
                "episodes_completed"
            ]
