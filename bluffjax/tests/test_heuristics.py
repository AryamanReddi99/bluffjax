"""Heuristic bots of bluffjax.agents.heuristics (ports of the demo's bots).

Checked here, for Kuhn, Leduc, Limit and No-Limit Hold'em, 5-Card Draw,
7-Card Stud and Goofspiel:
- On thousands of states reached by uniform random play (vmapped), the bot,
  jitted and vmapped, reading only the observation and legal mask, always picks
  a legal action, and picks exactly the action of a line-by-line Python
  transcription of the demo's JavaScript bot (docs/index.html), which reads
  the env state as the demo does, given the same uniform draw.
- hand_strength equals the transcribed JavaScript handStrength on random
  hands of 2 to 7 cards, and a few values worked out by hand.
- Hand-built spot checks: strong hands raise and weak hands fold when facing
  a bet, the 5-Card Draw keep rule, the 7-Card Stud bring-in decision and the
  Goofspiel bid rule.
- Against uniform random play the bot has a positive expected return. Each
  deal is played twice, the bot in seat 0 and then in seat 1 (the env draws
  the start player / blinds / bring-in from the deal), and the mean over deal
  pairs must be more than 3 standard errors above 0.
"""

import functools
import operator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.agents.heuristics import HEURISTICS, hand_strength, heuristic_policy
from bluffjax.environments.env import ParallelEnv

GAMES = list(HEURISTICS)


# ---------------------------------------------------------------- the demo's bots, transcribed
def poker_rank(card):
    return 14 if card % 13 == 0 else card % 13 + 1


def js_hand_strength(ids):
    ranks = sorted((poker_rank(c) for c in ids), reverse=True)
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.values(), reverse=True) + [0]
    suits = {}
    for c in ids:
        suits[c // 13] = suits.get(c // 13, 0) + 1
    flush = max(suits.values()) >= 5
    uniq = sorted(set(ranks))
    if 14 in uniq:
        uniq.insert(0, 1)
    run, straight = 1, False
    for i in range(1, len(uniq)):
        run = run + 1 if uniq[i] == uniq[i - 1] + 1 else 1
        if run >= 5:
            straight = True
    if groups[0] >= 4:
        cat = 7
    elif groups[0] == 3 and groups[1] >= 2:
        cat = 6
    elif flush:
        cat = 5
    elif straight:
        cat = 4
    elif groups[0] == 3:
        cat = 3
    elif groups[0] == 2 and groups[1] == 2:
        cat = 2
    elif groups[0] == 2:
        cat = 1
    else:
        cat = 0
    high = (ranks[0] - 2) / 12
    if len(ids) <= 2:
        second = ranks[1] if len(ranks) > 1 else 2
        return min(1, 0.55 + (ranks[0] - 2) / 30 if cat else 0.1 + high * 0.35 + (second - 2) / 60)
    return min(1, cat / 6 + high * 0.15 + 0.05)


def js_poker_bot(av, s, facing, m, r):
    def ok(a):
        return a in m and bool(av[m[a]])

    if facing:
        if ok("allIn") and s > 0.93 and r < 0.5:
            return m["allIn"]
        if ok("raise") and s > 0.7 and r < 0.45:
            return m["raise"]
        if ok("raisePot") and s > 0.8 and r < 0.3:
            return m["raisePot"]
        if ok("raiseHalf") and s > 0.65 and r < 0.4:
            return m["raiseHalf"]
        if ok("fold") and r < max(0, 0.55 - s):
            return m["fold"]
        return m["call"] if ok("call") else m["check"]
    if ok("raise") and (r < 0.6 if s > 0.6 else r < 0.12):
        return m["raise"]
    if ok("raiseHalf") and (r < 0.55 if s > 0.55 else r < 0.1):
        return m["raiseHalf"]
    if ok("raisePot") and s > 0.85 and r < 0.4:
        return m["raisePot"]
    return m["check"] if ok("check") else m["call"]


LEDUC_MAP = {"fold": 0, "call": 1, "check": 1, "raise": 2}
LIMIT_MAP = {"call": 0, "raise": 1, "fold": 2, "check": 3}
NL_MAP = {"call": 0, "check": 0, "raiseHalf": 1, "raisePot": 2, "allIn": 3, "fold": 4}


def board(S):
    stage = int(S.stage)
    shown = 5 if stage >= 3 else 4 if stage == 2 else 3 if stage == 1 else 0
    return [*S.flop_cards, S.turn_card, S.river_card][:shown]


def js_kuhn(S, seat, av, r):
    c, facing = S.agent_hands[seat], S.pot[seat] < max(S.pot)
    if facing:
        return 1 if c == 2 or (c == 1 and r < 0.35) else 0
    return (1 if r < 0.7 else 0) if c == 2 else (1 if r < 0.33 else 0) if c == 0 else 0


def js_leduc(S, seat, av, r):
    c, pub = S.agent_cards[seat] >> 1, S.public_card
    pair = pub >= 0 and pub >> 1 == c
    s = 0.95 if pair else [0.25, 0.5, 0.75][c] * (0.8 if pub >= 0 else 1)
    return js_poker_bot(av, s, S.stakes > S.ante[seat], LEDUC_MAP, r)


def js_holdem(m):
    def bot(S, seat, av, r):
        ids = [*S.agent_cards[seat], *board(S)]
        rr = getattr(S, "round_raised", None)
        facing = max(rr) > rr[seat] if rr is not None else S.chips_in[seat] < max(S.chips_in)
        return js_poker_bot(av, js_hand_strength(ids), facing, m, r)

    return bot


def js_five_card_draw(S, seat, av, r):
    ids = list(S.agent_cards[seat])
    if S.stage == 1:
        count = {}
        for c in ids:
            count[poker_rank(c)] = count.get(poker_rank(c), 0) + 1
        keep = [c for c in ids if count[poker_rank(c)] >= 2]
        if not keep:
            keep = [c for c in ids if poker_rank(c) >= 13]
        return 5 + sum(1 << j for j, c in enumerate(sorted(ids)) if c in keep)
    diff = max(S.round_raised) - S.round_raised[seat]
    return js_poker_bot(av, js_hand_strength(ids), diff > 0, NL_MAP, r)


def js_seven_card_stud(S, seat, av, r):
    ids = [c for c in S.agent_cards[seat] if c >= 0]
    s = js_hand_strength(ids)
    if S.stage == 0 and max(S.chips_in) <= 0.5:
        return 1 if av[1] and r < (0.6 if s > 0.2 else 0.1) else 0
    return js_poker_bot(av, s, S.chips_in[seat] < max(S.chips_in), LIMIT_MAP, r)


def js_goofspiel(S, seat, av, r):
    prize = S.deck[S.current_round]
    want = max(0, min(12, prize + int(np.floor((r - 0.5) * 5 + 0.5))))  # Math.round
    legal = [v for v in range(13) if av[v]]
    best = legal[0]
    for v in legal:
        if abs(v - want) < abs(best - want):
            best = v
    return best


JS_BOTS = {
    "kuhn_poker": js_kuhn,
    "leduc_holdem": js_leduc,
    "texas_limit_holdem": js_holdem(LIMIT_MAP),
    "texas_nolimit_holdem": js_holdem(NL_MAP),
    "five_card_draw": js_five_card_draw,
    "seven_card_stud": js_seven_card_stud,
    "goofspiel": js_goofspiel,
}


# ---------------------------------------------------------------- random play
def is_parallel(env):
    return isinstance(env, ParallelEnv)


def random_legal(key, avail):
    return jax.random.categorical(key, jnp.where(avail, 0.0, -jnp.inf)).astype(jnp.int32)


@functools.cache
def random_play_states(game, num_envs=256, num_steps=24, seed=0):
    """States met by uniform random play: num_envs envs for num_steps steps,
    a finished game is replaced by a new deal. Returns (states, valid) with
    leading axes (num_steps, num_envs); valid marks states where a player is
    to act."""
    env = make(game)

    def step(carry, key):
        state = carry
        k_act, k_step, k_reset = jax.random.split(key, 3)
        avail = env.get_avail_actions(state)
        if is_parallel(env):
            action = jax.vmap(random_legal)(jax.random.split(k_act, env.num_agents), avail)
        else:
            action = random_legal(k_act, avail)
        nxt, _, _, _, done, _ = env.step_env(k_step, state, action)
        fresh, _ = env.reset(k_reset)
        nxt = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), fresh, nxt)
        return nxt, state

    def run(key):
        k0, k1 = jax.random.split(key)
        state, _ = env.reset(k0)
        _, states = jax.lax.scan(step, state, jax.random.split(k1, num_steps))
        return states

    states = jax.jit(jax.vmap(run, out_axes=1))(jax.random.split(jax.random.PRNGKey(seed), num_envs))
    valid = ~jnp.asarray(states.done)
    return env, states, valid


def bot_actions(env, policy, states, keys):
    """The bot's action for the player(s) to act in every state (flattened)."""

    def act(state, key):
        obs, avail = env.obs_from_state(state), env.get_avail_actions(state)
        if is_parallel(env):
            return jax.vmap(policy)(jax.random.split(key, env.num_agents), obs, avail), avail
        return policy(key, obs, avail), avail

    return jax.jit(jax.vmap(act))(states, keys)


@pytest.mark.parametrize("game", GAMES)
def test_legal_and_matches_demo_bot(game):
    env, states, valid = random_play_states(game)
    flat = jax.tree_util.tree_map(lambda x: jnp.reshape(x, (-1, *jnp.shape(x)[2:])), states)
    valid = np.asarray(valid).reshape(-1)
    keys = jax.random.split(jax.random.PRNGKey(1), valid.size)
    actions, avail = bot_actions(env, heuristic_policy(game), flat, keys)
    actions, avail = np.asarray(actions), np.asarray(avail)
    assert valid.sum() >= 2000
    if is_parallel(env):
        agent_keys = jax.vmap(lambda k: jax.random.split(k, env.num_agents))(keys)
        draws = np.asarray(jax.vmap(jax.vmap(jax.random.uniform))(agent_keys))
        legal = np.take_along_axis(avail, actions[..., None], axis=-1)[..., 0]
    else:
        draws = np.asarray(jax.vmap(jax.random.uniform)(keys))
        legal = avail[np.arange(valid.size), actions]
    assert legal[valid].all()

    js_bot = JS_BOTS[game]
    np_states = jax.tree_util.tree_map(np.asarray, flat)
    mismatches = []
    for i in np.flatnonzero(valid):
        S = jax.tree_util.tree_map(operator.itemgetter(i), np_states)
        if is_parallel(env):
            want = [js_bot(S, p, avail[i, p], draws[i, p]) for p in range(env.num_agents)]
            got = list(actions[i])
        else:
            seat = int(S.current_player_idx)
            want, got = js_bot(S, seat, avail[i], draws[i]), int(actions[i])
        if want != got:
            mismatches.append((i, want, got))
    assert not mismatches, mismatches[:10]


def test_policies_compose_with_jit_and_vmap():
    env = make("texas_nolimit_holdem")
    state, obs = env.reset(jax.random.PRNGKey(0))
    avail = env.get_avail_actions(state)
    policy = jax.jit(jax.vmap(heuristic_policy("texas_nolimit_holdem"), in_axes=(0, None, None)))
    actions = policy(jax.random.split(jax.random.PRNGKey(1), 64), obs, avail)
    assert actions.shape == (64,) and actions.dtype == jnp.int32
    with pytest.raises(ValueError):
        heuristic_policy("bluff")


# ---------------------------------------------------------------- hand strength
def multi_hot(ids):
    return jnp.zeros(52).at[jnp.array(ids)].set(1.0)


def card(rank, suit):
    """Card id of rank 2-14 (14 = ace) and suit 0-3."""
    return 13 * suit + (0 if rank == 14 else rank - 1)


def test_hand_strength_matches_demo():
    rng = np.random.default_rng(0)
    hands = [rng.choice(52, size=n, replace=False).tolist() for n in range(2, 8) for _ in range(400)]
    # made hands that random draws rarely give
    hands += [
        [card(r, s) for r, s in h]
        for h in [
            [(14, 0), (2, 1), (3, 2), (4, 3), (5, 0)],  # wheel
            [(10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (2, 1), (2, 2)],  # royal flush
            [(9, 0), (9, 1), (9, 2), (4, 0), (4, 1), (4, 2), (7, 3)],  # two trips
            [(8, 0), (8, 1), (8, 2), (8, 3), (3, 0)],  # quads
            [(2, 0), (5, 0), (7, 0), (9, 0), (12, 0), (12, 1), (12, 2)],  # flush and trips
            [(14, 0), (14, 1)],
            [(14, 0), (13, 1)],
            [(2, 0), (7, 1), (9, 2)],
        ]
    ]
    got = jax.vmap(hand_strength)(jnp.stack([multi_hot(h) for h in hands]))
    want = np.array([js_hand_strength(h) for h in hands])
    np.testing.assert_allclose(np.asarray(got), want, atol=1e-6)


@pytest.mark.parametrize(
    "hand, strength",
    [
        ([(14, 0), (14, 1)], 0.55 + 12 / 30),  # pocket aces
        ([(7, 2), (2, 3)], 0.1 + 0.35 * 5 / 12),  # 7-2 offsuit
        ([(8, 0), (8, 1), (8, 2), (8, 3), (3, 0)], 1.0),  # quads, capped
        ([(2, 0), (9, 1), (9, 2), (5, 3), (13, 0)], 1 / 6 + 0.15 * 11 / 12 + 0.05),  # pair, K high
        ([(14, 0), (2, 1), (3, 2), (4, 3), (5, 0)], 4 / 6 + 0.15 + 0.05),  # wheel, ace high
    ],
)
def test_hand_strength_values(hand, strength):
    assert float(hand_strength(multi_hot([card(r, s) for r, s in hand]))) == pytest.approx(strength)


# ---------------------------------------------------------------- spot checks
def action_counts(policy, obs, avail, n=4000):
    actions = jax.vmap(policy, in_axes=(0, None, None))(
        jax.random.split(jax.random.PRNGKey(7), n), jnp.asarray(obs, jnp.float32), jnp.asarray(avail)
    )
    return np.bincount(np.asarray(actions), minlength=len(avail)) / n


def test_kuhn_spot_checks():
    policy = heuristic_policy("kuhn_poker")

    def obs(card, own, opp, position):
        return np.eye(3)[card].tolist() + np.eye(2)[own - 1].tolist() + np.eye(2)[opp - 1].tolist() + np.eye(2)[position].tolist()

    both = [True, True]
    assert action_counts(policy, obs(2, 1, 2, 1), both)[1] == 1.0  # K calls a bet
    assert action_counts(policy, obs(0, 1, 2, 1), both)[0] == 1.0  # J folds to a bet
    assert action_counts(policy, obs(1, 1, 2, 1), both)[1] == pytest.approx(0.35, abs=0.03)
    assert action_counts(policy, obs(2, 1, 1, 0), both)[1] == pytest.approx(0.7, abs=0.03)
    assert action_counts(policy, obs(0, 1, 1, 0), both)[1] == pytest.approx(0.33, abs=0.03)
    assert action_counts(policy, obs(1, 1, 1, 0), both)[0] == 1.0  # Q checks


def test_leduc_spot_checks():
    policy = heuristic_policy("leduc_holdem")
    pair_k = np.zeros(24)
    pair_k[[1, 4, 7]] = 1  # second to act, own K, public K
    freq = action_counts(policy, pair_k, [True, True, True])
    assert freq[0] == 0.0 and freq[2] == pytest.approx(0.45, abs=0.03)  # never folds a pair
    jack = np.zeros(24)
    jack[[0, 2]] = 1  # first to act, own J, round 1
    freq = action_counts(policy, jack, [True, True, True])  # fold legal: facing a bet
    assert freq[2] == 0.0 and freq[0] == pytest.approx(0.30, abs=0.03)  # folds 0.55 - 0.25


def test_holdem_spot_checks():
    aces = multi_hot([card(14, 0), card(14, 1)])
    trash = multi_hot([card(7, 2), card(2, 3)])
    limit = heuristic_policy("texas_limit_holdem")
    facing = [True, True, True, False]  # call, raise, fold legal
    with_rest = lambda c: jnp.concatenate([c, jnp.zeros(22)])  # noqa: E731
    freq = action_counts(limit, with_rest(aces), facing)
    assert freq[2] == 0.0 and freq[1] == pytest.approx(0.45, abs=0.03)  # aces raise, never fold
    freq = action_counts(limit, with_rest(trash), facing)
    assert freq[1] == 0.0 and freq[2] == pytest.approx(0.55 - (0.1 + 0.35 * 5 / 12), abs=0.03)
    nl = heuristic_policy("texas_nolimit_holdem")
    chips = lambda own, top: jnp.array([own, top], jnp.float32) / 100  # noqa: E731  (env scale)
    obs = jnp.concatenate([aces, chips(1, 2), jnp.zeros(22)])
    freq = action_counts(nl, obs, [True] * 5)
    assert freq[3] == pytest.approx(0.5, abs=0.03) and freq[4] == 0.0  # aces go all in half the time
    obs = jnp.concatenate([trash, chips(2, 2), jnp.zeros(22)])
    freq = action_counts(nl, obs, [True] * 5)
    assert freq[4] == 0.0  # never folds when checking is free


def test_five_card_draw_keep_rule():
    policy = heuristic_policy("five_card_draw")
    draw_mask = [False] * 5 + [True] * 32
    rest = jnp.zeros(make("five_card_draw").obs_dim - 52)
    for hand, kept in [
        ([card(9, 0), card(9, 1), card(4, 2), card(13, 3), card(2, 0)], {card(9, 0), card(9, 1)}),
        ([card(14, 0), card(13, 1), card(4, 2), card(7, 3), card(2, 1)], {card(14, 0), card(13, 1)}),
        ([card(3, 0), card(5, 1), card(8, 2), card(10, 3), card(12, 0)], set()),
    ]:
        obs = jnp.concatenate([multi_hot(hand), rest])
        action = int(policy(jax.random.PRNGKey(0), obs, jnp.array(draw_mask)))
        assert action == 5 + sum(1 << j for j, c in enumerate(sorted(hand)) if c in kept)


def test_seven_card_stud_bring_in():
    policy = heuristic_policy("seven_card_stud")
    env = make("seven_card_stud")
    bring_in = [True, True, False, False]  # post the bring-in or complete
    rest = jnp.zeros(env.obs_dim - 52 - 260)
    pair = jnp.zeros(260).at[card(9, 2)].set(1.0)  # door card 9
    obs = jnp.concatenate([multi_hot([card(9, 0), card(4, 1)]), pair, rest])
    assert action_counts(policy, obs, bring_in)[1] == pytest.approx(0.6, abs=0.03)
    no_pair = jnp.zeros(260).at[card(2, 2)].set(1.0)
    obs = jnp.concatenate([multi_hot([card(9, 0), card(4, 1)]), no_pair, rest])
    assert action_counts(policy, obs, bring_in)[1] == pytest.approx(0.1, abs=0.03)


def test_goofspiel_bid_rule():
    policy = heuristic_policy("goofspiel")
    env = make("goofspiel")
    prize = 6  # the 7
    obs = jnp.zeros(env.obs_dim).at[prize].set(1.0)
    freq = action_counts(policy, obs, [True] * 13)
    np.testing.assert_allclose(freq[4:9], 0.2, atol=0.03)  # 5 to 9, uniformly
    assert freq[:4].sum() == 0 and freq[9:].sum() == 0
    # top prize with only low cards left: the highest card in hand
    obs = jnp.zeros(env.obs_dim).at[12].set(1.0)
    assert action_counts(policy, obs, [True] * 4 + [False] * 9)[3] == 1.0
    # equidistant cards: the lower one
    avail = np.zeros(13, bool)
    avail[[2, 10]] = True
    obs = jnp.zeros(env.obs_dim).at[6].set(1.0)
    freq = action_counts(policy, obs, avail)
    assert freq[2] == pytest.approx(0.6, abs=0.03)  # aims 5, 6, 7 pick the 3, aims 8, 9 the J


# ---------------------------------------------------------------- against random
def play_vs_random(env, policy, deal_key, play_key, seat):
    """Return of the bot in `seat` over one game against uniform random play."""
    state, obs = env.reset(deal_key)

    def body(carry):
        state, obs, ret, key = carry
        key, k_bot, k_rand, k_step = jax.random.split(key, 4)
        avail = env.get_avail_actions(state)
        if is_parallel(env):
            n = env.num_agents
            bot = jax.vmap(policy)(jax.random.split(k_bot, n), obs, avail)
            rand = jax.vmap(random_legal)(jax.random.split(k_rand, n), avail)
            action = jnp.where(jnp.arange(n) == seat, bot, rand)
        else:
            bot = policy(k_bot, obs, avail)
            action = jnp.where(state.current_player_idx == seat, bot, random_legal(k_rand, avail))
        state, obs, reward, _, _, _ = env.step_env(k_step, state, action)
        return state, obs, ret + reward[seat], key

    _, _, ret, _ = jax.lax.while_loop(
        lambda c: ~c[0].done, body, (state, obs, jnp.float32(0), play_key)
    )
    return ret


def mirrored_returns(game, num_deals, seed=0):
    """Bot's mean return over seats 0 and 1 for each of num_deals deals."""
    env = make(game)
    policy = heuristic_policy(game)

    def deal(key):
        k_deal, k_play = jax.random.split(key)
        r0 = play_vs_random(env, policy, k_deal, k_play, 0)
        r1 = play_vs_random(env, policy, k_deal, k_play, 1)
        return (r0 + r1) / 2

    keys = jax.random.split(jax.random.PRNGKey(seed), num_deals)
    return np.asarray(jax.jit(jax.vmap(deal))(keys))


@pytest.mark.parametrize("game", GAMES)
def test_beats_random(game):
    returns = mirrored_returns(game, num_deals=4000)
    mean, se = returns.mean(), returns.std(ddof=1) / np.sqrt(returns.size)
    print(f"{game}: {mean:.3f} +- {1.96 * se:.3f} (95% CI) per game")
    assert mean > 3 * se
