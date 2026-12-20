"""Tests of the Bluff game metrics (bluffjax/metrics/bluff.py).

- scripted claims with env.step (auto-reset, as in training): an unchallenged
  lie, a truthful play that is challenged, final-play lies and truths, a free
  lead, the challenge order with three players, the step limit; each event is
  credited to the right player, once, on the right step, and nothing leaks
  into the next game;
- random play: every count equals a step-by-step reference that reads the
  plays from the actions (a lie has a card with offset != 0) and the outcomes
  from info["challenge_status"], and the known values of uniform play (recall
  1/2, lie success 2^-(n-1), precision = share of lies among the claims
  challenged);
- the NFSP runs that log them: test_nfsp_games.py.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.bluff.bluff import CHALLENGE, NAME_RANK, PLAY
from bluffjax.metrics import make_metrics, masked_totals
from bluffjax.metrics.bluff import Metrics

KEY = jax.random.PRNGKey(0)
NAMES = (
    "plays",
    "lies",
    "final_plays",
    "final_lies",
    "resolved_lies",
    "unchallenged_lies",
    "challenges",
    "caught_lies",
    "lie_decisions",
    "claimed_cards",
    "games",
    "step_limit_games",
)
# the finer counts: claim sizes, why and with which cards a play is a lie,
# free leads, who challenges and what it costs, how games end
DETAIL_NAMES = (
    "lie_claimed_cards",
    "plays_of_1",
    "plays_of_2",
    "plays_of_3",
    "plays_of_4",
    "required_plays",
    "required_lies",
    "forced_plays",
    "padded_lies",
    "bluff_cards",
    "bluff_offset_sum",
    "bluff_offset_random_sum",
    "bluff_rank_count_sum",
    "bluff_rank_count_random_sum",
    "bluff_next_turn_cards",
    "bluff_next_turn_random_sum",
    "free_leads",
    "free_leads_held",
    "free_leads_top",
    "free_plays",
    "free_lies",
    "decisions",
    "first_decisions",
    "first_challenges",
    "provable_decisions",
    "provable_challenges",
    "resolved_claims",
    "challenged_claims",
    "resolved_final_plays",
    "challenged_final_plays",
    "pickups_liar",
    "pickup_cards_liar",
    "pickups_challenger",
    "pickup_cards_challenger",
    "went_out",
    "went_out_on_lie",
    "went_out_start_player",
)
ALL_NAMES = NAMES + DETAIL_NAMES
# sums of fractions, compared within float32 rounding
FLOAT_NAMES = (
    "bluff_offset_random_sum",
    "bluff_rank_count_random_sum",
    "bluff_next_turn_random_sum",
)


@pytest.fixture(scope="module")
def env2():
    return make("bluff", num_agents=2, horizon=200)


@pytest.fixture(scope="module")
def env3():
    return make("bluff", num_agents=3, horizon=200)


def card(env, offset=0):
    """The action that puts down a card of rank offset `offset`."""
    return env.play_action_start + offset


def counts(d, num_ranks=13):
    c = np.zeros(num_ranks, np.float32)
    for rank, n in d.items():
        c[rank] = n
    return c


def state_with(env, hands, pile, **fields):
    """A reset state with the given hands and pile (all cards accounted for)."""
    state, _ = env.reset(KEY)
    hands = np.asarray(hands, np.float32)
    pile = np.asarray(pile, np.float32)
    assert (hands.sum(0) + pile == env.cards_per_rank).all()
    state = state.replace(
        agent_hands=jnp.asarray(hands),
        agent_hand_sizes=jnp.asarray(hands.sum(1), jnp.int32),
        pile_hand=jnp.asarray(pile),
        pile_size=jnp.int32(pile.sum()),
    )
    return state.replace(
        **{k: jnp.asarray(v, getattr(state, k).dtype) for k, v in fields.items()}
    )


def two_player_claim(env, own, pile=None, current_rank=4, **fields):
    """Player 0 to claim (rank current_rank required, no free lead) holding
    `own`; player 1 holds the rest of the deck except `pile`."""
    own, pile = counts(own), counts(pile or {2: 2})
    other = env.cards_per_rank - own - pile
    return state_with(
        env,
        [own, other],
        pile,
        pile_claims=counts({(current_rank - 1) % 13: pile.sum()}),
        phase=PLAY,
        current_player_idx=0,
        start_player_idx=1,
        challenge_target_idx=0,
        has_current_rank=True,
        current_rank=current_rank,
        claim_rank=current_rank,
        free_lead=False,
        **fields,
    )


def three_player_claim(env):
    """Player 1 to claim 7s (rank 7 required); players 2 then 0 are asked
    after the play."""
    hands = np.zeros((3, 13), np.float32)
    hands[1] = counts({7: 3, 2: 1, 9: 2})
    hands[0] = counts({7: 1, 3: 4})
    pile = counts({5: 2, 6: 1})
    hands[2] = env.cards_per_rank - hands[0] - hands[1] - pile
    return state_with(
        env,
        hands,
        pile,
        pile_claims=counts({5: 2, 6: 1}),
        phase=PLAY,
        current_player_idx=1,
        challenge_target_idx=1,
        has_current_rank=True,
        current_rank=7,
        claim_rank=7,
        free_lead=False,
    )


@functools.lru_cache(maxsize=None)
def _jitted(env):
    gm = Metrics(env)
    return jax.jit(env.step), jax.jit(gm.step), gm


def play(env, state, actions, key=KEY):
    """Plays `actions` with env.step (auto-reset) and the metric's step.

    Returns the per-step counts (numpy, name -> (num_agents,)), the done flags
    and the last state."""
    env_step, metric_step, gm = _jitted(env)
    carry = gm.init_carry()
    steps, dones = [], []
    for i, a in enumerate(actions):
        a = jnp.int32(a)
        next_state, _, reward, _, done, info = env_step(
            jax.random.fold_in(key, i), state, a
        )
        carry, c = metric_step(carry, state, a, next_state, reward, done, info)
        steps.append({k: np.asarray(v) for k, v in c.items()})
        dones.append(bool(done))
        state = next_state
    return steps, dones, state


def total(steps):
    return {k: sum(s[k] for s in steps) for k in ALL_NAMES}


def rates_of(env, steps):
    """The rates over all players of the counts of `steps`."""
    return Metrics(env).summarize({k: jnp.sum(v) for k, v in total(steps).items()})


def assert_counts(got, num_agents, detail=False, **want):
    """Every count is as given (per player), and zero where not given. The
    counts of DETAIL_NAMES are checked with detail=True (the tests of the
    "Finer counts" section and the random-play reference cover them)."""
    assert set(got) == set(ALL_NAMES) and set(want) <= set(ALL_NAMES if detail else NAMES)
    for name in NAMES:
        expected = np.asarray(want.get(name, np.zeros(num_agents)), np.float32)
        np.testing.assert_array_equal(got[name], expected, err_msg=name)
    for name in DETAIL_NAMES if detail else ():
        expected = np.asarray(want.get(name, np.zeros(num_agents)), np.float32)
        np.testing.assert_allclose(got[name], expected, rtol=1e-6, atol=0, err_msg=name)


# =============================================================================
# Scripted claims
# =============================================================================


def test_unchallenged_lie(env2):
    """Claim one 4 putting down a 5; the opponent passes."""
    state = two_player_claim(env2, own={5: 1, 7: 2})
    steps, dones, state = play(
        env2, state, [card(env2, 1), env2.stop_action, env2.pass_action]
    )
    assert not any(dones) and int(state.phase) == PLAY
    assert_counts(steps[0], 2)  # a card that does not complete the claim
    assert_counts(steps[1], 2, plays=[1, 0], lies=[1, 0], claimed_cards=[1, 0])
    assert_counts(
        steps[2], 2, resolved_lies=[1, 0], unchallenged_lies=[1, 0], lie_decisions=[0, 1]
    )
    rates = rates_of(env2, steps)
    assert float(rates["lie_rate"]) == 1.0 and float(rates["lie_success"]) == 1.0
    assert float(rates["challenge_recall"]) == 0.0
    assert float(rates["claim_size"]) == 1.0
    assert float(rates["claim_size_lie"]) == 1.0 and float(rates["claim_size_1_share"]) == 1.0
    assert math.isnan(float(rates["claim_size_truth"]))  # no true claim
    assert float(rates["bluff_offset"]) == 1.0 and float(rates["bluff_rank_count"]) == 1.0
    # a 5 for a 4 (distance 1), the only 5 held; a random other rank in hand:
    # 5 or 7 (distance 3, two held). No 4 in hand: the lie was forced.
    assert float(rates["bluff_offset_random"]) == 2.0
    assert float(rates["bluff_rank_count_random"]) == 1.5
    assert float(rates["forced_lie_rate"]) == 1.0
    assert math.isnan(float(rates["voluntary_lie_rate"]))  # no play with a choice
    assert float(rates["challenge_rate"]) == 0.0 and float(rates["claim_challenged_rate"]) == 0.0
    assert math.isnan(float(rates["challenge_precision"]))  # no challenge
    assert math.isnan(float(rates["final_play_lie_rate"]))
    assert math.isnan(float(rates["step_limit_rate"]))  # no game ended
    assert float(rates["n_plays"]) == 1 and float(rates["n_lie_decisions"]) == 1


def test_truthful_play_challenged(env2):
    """Claim two 4s putting down two 4s; the opponent challenges and picks up."""
    state = two_player_claim(env2, own={4: 2, 7: 1})
    actions = [card(env2), card(env2), env2.stop_action, env2.challenge_action]
    steps, dones, _ = play(env2, state, actions)
    assert not any(dones)
    # counted once, on the step that completes the claim
    assert_counts(steps[0], 2)
    assert_counts(steps[1], 2)
    assert_counts(steps[2], 2, plays=[1, 0], claimed_cards=[2, 0])
    assert_counts(steps[3], 2, challenges=[0, 1])
    rates = rates_of(env2, steps)
    assert float(rates["lie_rate"]) == 0.0
    assert float(rates["challenge_precision"]) == 0.0
    assert float(rates["claim_size"]) == 2.0
    assert math.isnan(float(rates["lie_success"]))
    assert math.isnan(float(rates["challenge_recall"]))  # no lie to catch


@pytest.mark.parametrize(
    "picks,lie", [((0, 0, 3), True), ((3, 0, 0), True), ((0, 3, 0), True), ((0, 0, 0), False)]
)
def test_any_card_of_another_rank_is_a_lie(env2, picks, lie):
    """A play is a lie as soon as one of its cards has a non-zero offset,
    wherever it is in the play."""
    state = two_player_claim(env2, own={4: 3, 7: 2})
    actions = [card(env2, o) for o in picks] + [env2.stop_action, env2.pass_action]
    steps, _, _ = play(env2, state, actions)
    assert_counts(
        total(steps),
        2,
        plays=[1, 0],
        lies=[int(lie), 0],
        claimed_cards=[3, 0],
        resolved_lies=[int(lie), 0],
        unchallenged_lies=[int(lie), 0],
        lie_decisions=[0, int(lie)],
    )


def test_fourth_card_completes_the_play(env2):
    """Four cards need no stop: the play is counted on the fourth."""
    state = two_player_claim(env2, own={4: 3, 7: 2})
    actions = [card(env2), card(env2), card(env2), card(env2, 3)]
    steps, _, state = play(env2, state, actions)
    assert int(state.phase) == CHALLENGE
    assert_counts(total(steps[:3]), 2)
    assert_counts(steps[3], 2, plays=[1, 0], lies=[1, 0], claimed_cards=[4, 0])


@pytest.mark.parametrize("challenge", [False, True])
def test_final_play_lie(env2, challenge):
    """The last card, a 5 claimed as a 4, completes the play: unchallenged
    the claimant goes out (the env resets), caught it picks up the pile and
    play goes on."""
    state = two_player_claim(env2, own={5: 1})
    action = env2.challenge_action if challenge else env2.pass_action
    steps, dones, state = play(env2, state, [card(env2, 1), action])
    assert dones == [False, not challenge]
    lie = dict(plays=[1, 0], lies=[1, 0], final_plays=[1, 0], final_lies=[1, 0])
    assert_counts(steps[0], 2, claimed_cards=[1, 0], **lie)
    if challenge:
        assert_counts(
            steps[1], 2, resolved_lies=[1, 0], challenges=[0, 1], caught_lies=[0, 1],
            lie_decisions=[0, 1],
        )
    else:
        # the game ends on the pass, by a player going out
        assert_counts(
            steps[1], 2, resolved_lies=[1, 0], unchallenged_lies=[1, 0],
            lie_decisions=[0, 1], games=[0, 1],
        )
        # the next game starts from the reset state: naming its first rank
        # counts nothing
        assert int(state.phase) == NAME_RANK and int(state.timestep) == 0
        more, _, _ = play(env2, state, [0])
        assert_counts(total(more), 2)
        assert float(rates_of(env2, steps)["step_limit_rate"]) == 0.0
    rates = rates_of(env2, steps)
    assert float(rates["final_play_lie_rate"]) == 1.0


def test_final_truthful_play_and_two_card_final_lie(env2):
    state = two_player_claim(env2, own={4: 1})
    steps, dones, _ = play(env2, state, [card(env2), env2.pass_action])
    assert dones[-1]
    assert_counts(
        total(steps), 2, plays=[1, 0], final_plays=[1, 0], claimed_cards=[1, 0],
        games=[0, 1],
    )
    # two cards, the second of another rank
    state = two_player_claim(env2, own={4: 1, 6: 1})
    steps, _, _ = play(
        env2, state, [card(env2), card(env2, 2), env2.challenge_action]
    )
    assert_counts(
        total(steps), 2, plays=[1, 0], lies=[1, 0], final_plays=[1, 0], final_lies=[1, 0],
        claimed_cards=[2, 0], resolved_lies=[1, 0], challenges=[0, 1],
        caught_lies=[0, 1], lie_decisions=[0, 1],
    )
    # not final: three cards in hand, two put down
    state = two_player_claim(env2, own={4: 2, 6: 1})
    steps, _, _ = play(
        env2, state, [card(env2), card(env2), env2.stop_action, env2.pass_action]
    )
    assert_counts(total(steps), 2, plays=[1, 0], claimed_cards=[2, 0])


def test_free_lead_lie(env2):
    """A free lead names its rank first (not a play); the play is a 0 claimed
    as a 9, caught by the opponent."""
    own = counts({0: 2, 1: 1})
    state = state_with(
        env2, [own, 4.0 - own], np.zeros(13), phase=NAME_RANK, current_player_idx=0,
        challenge_target_idx=0, has_current_rank=False, free_lead=True,
    )
    actions = [9, card(env2, 4), env2.stop_action, env2.challenge_action]
    steps, _, state = play(env2, state, actions)
    assert int(state.challenged_idx) == 0 and int(state.challenger_idx) == 1
    assert bool(state.challenge_lie)
    assert_counts(steps[0], 2)
    assert_counts(steps[1], 2)
    assert_counts(steps[2], 2, plays=[1, 0], lies=[1, 0], claimed_cards=[1, 0])
    assert_counts(
        steps[3], 2, resolved_lies=[1, 0], challenges=[0, 1], caught_lies=[0, 1],
        lie_decisions=[0, 1],
    )


@pytest.mark.parametrize(
    "played,decisions,want",
    [
        # a lie: player 2 passes, player 0 catches it; both had the chance
        ((7, 7, 2), [False, True],
         dict(resolved_lies=[0, 1, 0], challenges=[1, 0, 0], caught_lies=[1, 0, 0],
              lie_decisions=[1, 0, 1])),
        # player 2 challenges first: player 0 is never asked
        ((7, 7, 2), [True],
         dict(resolved_lies=[0, 1, 0], challenges=[0, 0, 1], caught_lies=[0, 0, 1],
              lie_decisions=[0, 0, 1])),
        # a lie nobody challenges
        ((2, 7, 7), [False, False],
         dict(resolved_lies=[0, 1, 0], unchallenged_lies=[0, 1, 0], lie_decisions=[1, 0, 1])),
        # a truthful claim challenged by the second player asked
        ((7, 7, 7), [False, True], dict(challenges=[1, 0, 0])),
        ((7, 7, 7), [False, False], {}),
    ],
)
def test_three_players(env3, played, decisions, want):
    state = three_player_claim(env3)
    cards = [card(env3, (rank - 7) % 13) for rank in played]
    answers = [env3.challenge_action if d else env3.pass_action for d in decisions]
    steps, dones, state = play(env3, state, [*cards, env3.stop_action, *answers])
    assert not any(dones)
    lie = played != (7, 7, 7)
    assert_counts(
        total(steps), 3, plays=[0, 1, 0], lies=[0, int(lie), 0],
        claimed_cards=[0, 3, 0], **want
    )
    # the round is over: the next claim is being made
    assert int(state.phase) in (PLAY, NAME_RANK)


def test_step_limit(env2):
    """A play completed on the last step of the game has no challenge round:
    it is a play (and a lie) but not a resolved lie, and the next game starts
    clean. A challenge round finished on the last step is resolved. Both
    games are cut off at the step limit, on the step of the player who acts
    last."""
    horizon = env2.horizon
    state = two_player_claim(env2, own={5: 1, 7: 2}, timestep=horizon - 2)
    steps, dones, state = play(env2, state, [card(env2, 1), env2.stop_action])
    assert dones == [False, True] and int(state.timestep) == 0
    assert_counts(
        total(steps), 2, plays=[1, 0], lies=[1, 0], claimed_cards=[1, 0],
        games=[1, 0], step_limit_games=[1, 0],
    )
    assert float(rates_of(env2, steps)["step_limit_rate"]) == 1.0
    more, _, _ = play(env2, state, [0])
    assert_counts(total(more), 2)

    state = two_player_claim(env2, own={5: 1, 7: 2}, timestep=horizon - 3)
    steps, dones, _ = play(
        env2, state, [card(env2, 1), env2.stop_action, env2.pass_action]
    )
    assert dones == [False, False, True]
    assert_counts(
        total(steps), 2, plays=[1, 0], lies=[1, 0], claimed_cards=[1, 0],
        resolved_lies=[1, 0], unchallenged_lies=[1, 0], lie_decisions=[0, 1],
        games=[0, 1], step_limit_games=[0, 1],
    )


def test_credit_is_one_hot():
    """bluffjax.metrics.base.credit, the one-hot credit every metric module
    uses, puts the value at the player's index as a scatter would."""
    from bluffjax.metrics import base

    for n in (2, 3, 6):
        for player in range(n):
            for value in (1.0, 0.0, True, False, 3, 2.5):
                got = base.credit(n, jnp.int32(player), value)
                want = jnp.zeros(n, jnp.float32).at[player].set(
                    jnp.asarray(value, jnp.float32)
                )
                assert got.dtype == jnp.float32
                np.testing.assert_array_equal(got, want)


def test_registered_and_summary_keys(env3):
    gm = make_metrics("bluff", env3)
    assert isinstance(gm, Metrics) and not bool(gm.init_carry())
    zeros = {name: jnp.zeros(()) for name in ALL_NAMES}
    rates = gm.summarize(zeros)
    assert set(gm.rate_names) <= set(rates)
    for name in gm.rate_names:
        assert math.isnan(float(rates[name]))
    assert {k for k in rates if k.startswith("n_")} == {
        "n_plays", "n_lies", "n_resolved_lies", "n_challenges", "n_lie_decisions",
        "n_final_plays", "n_required_plays", "n_bluff_cards", "n_free_plays",
        "n_free_leads", "n_decisions", "n_provable_decisions", "n_resolved_claims",
        "n_resolved_final_plays", "n_went_out", "n_games",
    }


# =============================================================================
# Finer counts
# =============================================================================

# The required play of two_player_claim (player 0 claims 4s on a pile of 2
# cards), its challenge round finished by player 1, the only player asked.
REQUIRED = dict(required_plays=[1, 0])
ASKED = dict(decisions=[0, 1], first_decisions=[0, 1])
PASSED = dict(resolved_claims=[1, 0], **ASKED)
CHALLENGED = dict(
    resolved_claims=[1, 0], challenged_claims=[1, 0], first_challenges=[0, 1], **ASKED
)


def test_bluff_cards(env2):
    """Claim four 4s holding one 4, one 5, two 7s and three 10s: the 4, both
    7s (distance 3, two held) and the 5 (distance 1, one held). The 10s are
    at distance 6. The random rank is drawn from the other ranks in hand
    when each card is put down (5, 7, 10, then 5, 10 once the 7s are gone);
    the ranks are counted as held when the claim started. With two players
    the rank of the claimant's next turn is the 6: none held."""
    state = two_player_claim(env2, own={4: 1, 5: 1, 7: 2, 10: 3})
    steps, dones, state = play(
        env2, state, [card(env2), card(env2, 3), card(env2, 3), card(env2, 1)]
    )
    assert not any(dones) and int(state.phase) == CHALLENGE
    assert_counts(steps[0], 2, detail=True)  # a card of the claimed rank
    assert_counts(
        steps[1], 2, detail=True, bluff_cards=[1, 0], bluff_offset_sum=[3, 0],
        bluff_offset_random_sum=[(1 + 3 + 6) / 3, 0], bluff_rank_count_sum=[2, 0],
        bluff_rank_count_random_sum=[(1 + 2 + 3) / 3, 0],
    )
    assert_counts(
        steps[2], 2, detail=True, bluff_cards=[1, 0], bluff_offset_sum=[3, 0],
        bluff_offset_random_sum=[(1 + 3 + 6) / 3, 0], bluff_rank_count_sum=[2, 0],
        bluff_rank_count_random_sum=[(1 + 2 + 3) / 3, 0],
    )
    # the fourth card completes a lie that contains a 4: padded, not forced
    assert_counts(
        steps[3], 2, detail=True, plays=[1, 0], lies=[1, 0], claimed_cards=[4, 0],
        lie_claimed_cards=[4, 0], plays_of_4=[1, 0], bluff_cards=[1, 0],
        bluff_offset_sum=[1, 0], bluff_offset_random_sum=[(1 + 6) / 2, 0],
        bluff_rank_count_sum=[1, 0], bluff_rank_count_random_sum=[(1 + 3) / 2, 0],
        required_lies=[1, 0], padded_lies=[1, 0], **REQUIRED,
    )
    rates = rates_of(env2, steps)
    assert float(rates["bluff_offset"]) == pytest.approx(7 / 3)
    assert float(rates["bluff_offset_random"]) == pytest.approx((10 / 3 + 10 / 3 + 7 / 2) / 3)
    assert float(rates["bluff_rank_count"]) == pytest.approx(5 / 3)
    assert float(rates["bluff_rank_count_random"]) == 2.0
    assert float(rates["bluff_next_turn_rate"]) == 0.0
    assert float(rates["claim_size_4_share"]) == 1.0 and float(rates["claim_size_1_share"]) == 0.0
    assert float(rates["n_bluff_cards"]) == 3 and float(rates["n_lies"]) == 1
    assert float(rates["forced_lie_rate"]) == 0.0 and float(rates["voluntary_lie_rate"]) == 1.0
    assert float(rates["padded_lie_share"]) == 1.0


@pytest.mark.parametrize(
    "own,picks,want",
    [
        # no 4 in hand: forced
        ({5: 1, 7: 2}, (1,), dict(required_lies=[1, 0], forced_plays=[1, 0])),
        # a 4 in hand, a 7 put down instead: voluntary, not padded
        ({4: 2, 7: 1}, (3,), dict(required_lies=[1, 0])),
        # a 4 and a 7: padded
        ({4: 2, 7: 1}, (0, 3), dict(required_lies=[1, 0], padded_lies=[1, 0])),
        # a 4 only: no lie
        ({4: 2, 7: 1}, (0,), {}),
    ],
)
def test_why_a_play_is_a_lie(env2, own, picks, want):
    state = two_player_claim(env2, own=own)
    actions = [card(env2, o) for o in picks] + [env2.stop_action, env2.pass_action]
    steps, _, _ = play(env2, state, actions)
    got = total(steps)
    for name in ("required_plays", "required_lies", "forced_plays", "padded_lies"):
        expected = want.get(name, [1, 0] if name == "required_plays" else [0, 0])
        np.testing.assert_array_equal(got[name], expected, err_msg=name)
    np.testing.assert_array_equal(got["lies"], got["required_lies"])
    for name in ("free_leads", "free_plays", "free_lies"):
        np.testing.assert_array_equal(got[name], [0, 0], err_msg=name)


def test_three_players_next_turn_rank(env3):
    """Player 1 claims 7s putting down a 9 and a 2, holding three 7s, a 2 and
    two 9s: with three players its next turn asks for 10s, so neither card is
    of that rank and no rank in hand is. The play is a voluntary lie without
    a 7."""
    state = three_player_claim(env3)
    steps, _, _ = play(env3, state, [card(env3, 2), card(env3, 8), env3.stop_action])
    got = total(steps)
    np.testing.assert_array_equal(got["bluff_cards"], [0, 2, 0])
    np.testing.assert_array_equal(got["bluff_offset_sum"], [0, 2 + 5, 0])
    np.testing.assert_array_equal(got["bluff_rank_count_sum"], [0, 2 + 1, 0])
    np.testing.assert_array_equal(got["bluff_next_turn_cards"], [0, 0, 0])
    np.testing.assert_array_equal(got["bluff_next_turn_random_sum"], [0, 0, 0])
    np.testing.assert_array_equal(got["required_lies"], [0, 1, 0])
    np.testing.assert_array_equal(got["forced_plays"] + got["padded_lies"], [0, 0, 0])
    # holding a 10 as well: the 10 is the next turn's rank
    hands = np.asarray(state.agent_hands).copy()
    hands[1, 10], hands[2, 10] = 1, hands[2, 10] - 1
    state = state.replace(
        agent_hands=jnp.asarray(hands),
        agent_hand_sizes=jnp.asarray(hands.sum(1), jnp.int32),
    )
    steps, _, _ = play(env3, state, [card(env3, 3), card(env3, 2), env3.stop_action])
    got = total(steps)
    np.testing.assert_array_equal(got["bluff_next_turn_cards"], [0, 1, 0])
    # other ranks in hand: 2, 9, 10 for the first card, 2, 9 for the second
    np.testing.assert_allclose(got["bluff_next_turn_random_sum"], [0, 1 / 3, 0], rtol=1e-6)


@pytest.mark.parametrize("named,held,top,lie", [(9, 0, 0, 1), (1, 1, 0, 0), (0, 1, 1, 0)])
def test_free_lead_counts(env2, named, held, top, lie):
    """A free lead of a player holding two 0s and a 1: naming a 9 (not held;
    the play is a lie, though not a forced one: free leads are not required
    plays), a 1 (held) or a 0 (held most of), then one card of rank 0 or 1."""
    own = counts({0: 2, 1: 1})
    state = state_with(
        env2, [own, 4.0 - own], np.zeros(13), phase=NAME_RANK, current_player_idx=0,
        challenge_target_idx=0, has_current_rank=False, free_lead=True,
    )
    put_down = named if named in (0, 1) else 0
    actions = [named, card(env2, (put_down - named) % 13), env2.stop_action]
    steps, _, _ = play(env2, state, actions)
    assert_counts(
        steps[0], 2, detail=True, free_leads=[1, 0], free_leads_held=[held, 0],
        free_leads_top=[top, 0],
    )
    got = total(steps[1:])
    np.testing.assert_array_equal(got["free_plays"], [1, 0])
    np.testing.assert_array_equal(got["free_lies"], [lie, 0])
    np.testing.assert_array_equal(got["lies"], [lie, 0])
    for name in ("free_leads", "required_plays", "required_lies", "forced_plays"):
        np.testing.assert_array_equal(got[name], [0, 0], err_msg=name)


def test_provable_lie_and_pickup(env2):
    """Player 0 claims four 4s with one 4 and three 5s; player 1 holds the
    other three 4s, so the claim is false from its own hand. It challenges:
    player 0 picks up the pile, the 2 cards that were there and its 4."""
    state = two_player_claim(env2, own={4: 1, 5: 3, 9: 1})
    cards = [card(env2), card(env2, 1), card(env2, 1), card(env2, 1)]
    steps, _, _ = play(env2, state, [*cards, env2.challenge_action])
    assert_counts(
        steps[4], 2, detail=True, resolved_lies=[1, 0], challenges=[0, 1],
        caught_lies=[0, 1], lie_decisions=[0, 1], provable_decisions=[0, 1],
        provable_challenges=[0, 1], pickups_liar=[1, 0], pickup_cards_liar=[6, 0],
        **CHALLENGED,
    )
    rates = rates_of(env2, steps)
    assert float(rates["provable_lie_challenge_rate"]) == 1.0
    assert float(rates["pickup_size"]) == 6.0 and float(rates["pickup_size_liar"]) == 6.0
    assert math.isnan(float(rates["pickup_size_challenger"]))
    assert float(rates["challenge_rate"]) == 1.0 and float(rates["challenge_rate_first"]) == 1.0
    assert math.isnan(float(rates["challenge_rate_later"]))  # two players
    # a true claim of one 4 is not provably false (1 + 3 = 4), and passed
    state = two_player_claim(env2, own={4: 1, 5: 3, 9: 1})
    steps, _, _ = play(env2, state, [card(env2), env2.stop_action, env2.pass_action])
    assert_counts(steps[2], 2, detail=True, **PASSED)
    # the same claim challenged: the challenger picks up 2 + 1 cards
    state = two_player_claim(env2, own={4: 1, 5: 3, 9: 1})
    steps, _, _ = play(env2, state, [card(env2), env2.stop_action, env2.challenge_action])
    assert_counts(
        steps[2], 2, detail=True, challenges=[0, 1], pickups_challenger=[0, 1],
        pickup_cards_challenger=[0, 3], **CHALLENGED,
    )


@pytest.mark.parametrize(
    "own,answer,out,on_lie",
    [
        ({5: 1}, "pass", 1, 1),  # an unchallenged lie on the last card
        ({5: 1}, "challenge", 0, 0),  # caught: play goes on
        ({4: 1}, "pass", 1, 0),  # a true last card
        ({4: 1}, "challenge", 1, 0),  # a true last card, challenged in vain
    ],
)
def test_how_the_game_ends(env2, own, answer, out, on_lie):
    """A play that empties the hand of player 0, who did not make the game's
    first claim (two_player_claim: player 1 did)."""
    state = two_player_claim(env2, own=own)
    action = env2.challenge_action if answer == "challenge" else env2.pass_action
    last_card = card(env2, 1 if 5 in own else 0)
    steps, dones, _ = play(env2, state, [last_card, action])
    assert dones == [False, bool(out)]
    got = steps[1]
    challenged = int(answer == "challenge")
    np.testing.assert_array_equal(got["resolved_final_plays"], [1, 0])
    np.testing.assert_array_equal(got["challenged_final_plays"], [challenged, 0])
    np.testing.assert_array_equal(got["went_out"], [out, 0])
    np.testing.assert_array_equal(got["went_out_on_lie"], [on_lie, 0])
    np.testing.assert_array_equal(got["went_out_start_player"], [0, 0])
    rates = rates_of(env2, steps)
    assert float(rates["final_play_challenged_rate"]) == challenged
    if out:
        assert float(rates["out_on_lie_rate"]) == on_lie
        assert float(rates["start_player_out_rate"]) == 0.0
        # the same game with player 0 as the one who made the first claim
        steps, _, _ = play(
            env2, state.replace(start_player_idx=jnp.int32(0)), [last_card, action]
        )
        np.testing.assert_array_equal(steps[1]["went_out_start_player"], [1, 0])


def test_challenge_order(env3):
    """Three players: player 2 is asked first about player 1's claim, then
    player 0."""
    state = three_player_claim(env3)
    cards = [card(env3), env3.stop_action]
    steps, _, _ = play(env3, state, [*cards, env3.pass_action, env3.challenge_action])
    got = total(steps)
    np.testing.assert_array_equal(got["decisions"], [1, 0, 1])
    np.testing.assert_array_equal(got["first_decisions"], [0, 0, 1])
    np.testing.assert_array_equal(got["first_challenges"], [0, 0, 0])
    np.testing.assert_array_equal(got["challenges"], [1, 0, 0])
    np.testing.assert_array_equal(got["resolved_claims"], [0, 1, 0])
    np.testing.assert_array_equal(got["challenged_claims"], [0, 1, 0])
    rates = rates_of(env3, steps)
    assert float(rates["challenge_rate"]) == 0.5
    assert float(rates["challenge_rate_first"]) == 0.0
    assert float(rates["challenge_rate_later"]) == 1.0
    steps, _, _ = play(env3, state, [*cards, env3.challenge_action])
    got = total(steps)
    np.testing.assert_array_equal(got["decisions"], [0, 0, 1])
    np.testing.assert_array_equal(got["first_challenges"], [0, 0, 1])


def test_repeat_rank_forced():
    """With repeat_rank a claim that is not a free lead may be of the previous
    rank (4) or the one above (5): it is forced only without a 4 and a 5, and
    this is decided when the claim starts, on the naming step."""
    env = make("bluff", num_agents=2, horizon=200, repeat_rank=True)
    for own, named, forced in (({7: 2}, 1, 1), ({5: 1, 7: 2}, 0, 0), ({4: 1, 7: 2}, 1, 0)):
        state = two_player_claim(env, own=own).replace(phase=jnp.int32(NAME_RANK))
        steps, _, _ = play(env, state, [named, card(env, 7 - 4 - named), env.stop_action])
        got = total(steps)
        np.testing.assert_array_equal(got["required_plays"], [1, 0])
        np.testing.assert_array_equal(got["required_lies"], [1, 0])
        np.testing.assert_array_equal(got["forced_plays"], [forced, 0], err_msg=str(own))
        np.testing.assert_array_equal(got["free_leads"], [0, 0])


# =============================================================================
# Random play
# =============================================================================


@functools.lru_cache(maxsize=None)
def random_rollout(num_agents, horizon, num_envs, num_steps, seed, repeat_rank=False):
    """Uniform random legal play with env.step (auto-reset) and the metric's
    step, as in the training scripts. Returns numpy records (T, B, ...)."""
    env = make("bluff", num_agents=num_agents, horizon=horizon, repeat_rank=repeat_rank)
    gm = Metrics(env)

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))
        carry = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (num_envs,) + jnp.shape(x)), gm.init_carry()
        )

        def one(c, k):
            s, carry = c
            k_a, k_s = jax.random.split(k)
            mask = jax.vmap(env.get_avail_actions)(s)
            a = jax.random.categorical(k_a, jnp.where(mask, 0.0, -jnp.inf), axis=-1)
            ns, _, r, _, done, info = jax.vmap(env.step)(
                jax.random.split(k_s, num_envs), s, a
            )
            carry, c_ = jax.vmap(gm.step)(carry, s, a, ns, r, done, info)
            rec = dict(
                phase=s.phase,
                player=s.current_player_idx,
                hand_sizes=s.agent_hand_sizes,
                hands=s.agent_hands,
                claim_rank=s.claim_rank,
                current_rank=s.current_rank,
                has_current_rank=s.has_current_rank,
                free_lead=s.free_lead,
                start_player=s.start_player_idx,
                pile_size=s.pile_size,
                pile_own=s.pile_own,
                game_winner=info["game_winner"],
                action=a,
                done=done,
                next_phase=info["phase"],
                step_limit=info["step_limit"],
                status=info["challenge_status"],
                counts=c_,
            )
            return (ns, carry), rec

        _, rec = jax.lax.scan(one, (state, carry), jax.random.split(k_play, num_steps))
        return rec

    return jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))


def reference_counts(rec, num_agents, env):
    """Step-by-step reference: (B, num_agents) totals of every count.

    The claim is followed from its first step: the claimant, whether it is a
    free lead, the hand it starts with and whether that hand has a card of a
    rank it may claim (the required rank; with repeat_rank the previous
    claim's rank and the one above, read on the naming step), and its cards
    (a lie if any card has offset != 0; an off-rank card is compared with
    the other ranks in the hand it is taken from). It is complete on the
    PLAY step after which the env asks the challengers (info["phase"]), and
    empties the hand if the claimant held one card before putting down its
    last. Challenge outcomes come from info["challenge_status"] (0: true
    claim challenged, 1: lie caught, 2: nobody challenged, 3: round goes
    on); the players are asked in turn order after the claimant."""
    T, B = rec["done"].shape
    num_ranks, per_rank = env.num_ranks, env.cards_per_rank
    out = {name: np.zeros((B, num_agents)) for name in ALL_NAMES}
    for b in range(B):
        claim, forced, asked = None, None, 0
        for t in range(T):
            phase, p, a = rec["phase"][t, b], rec["player"][t, b], rec["action"][t, b]
            status = rec["status"][t, b]
            hand = rec["hands"][t, b, p].astype(np.float64)
            free = bool(rec["free_lead"][t, b])
            if phase == NAME_RANK:
                assert claim is None
                previous = rec["current_rank"][t, b] if rec["has_current_rank"][t, b] else 0
                if free:
                    count = hand[(previous + a) % num_ranks]
                    out["free_leads"][b, p] += 1
                    out["free_leads_held"][b, p] += count > 0
                    out["free_leads_top"][b, p] += count == hand.max()
                else:
                    assert env.repeat_rank and a in (0, 1)
                    forced = hand[previous] + hand[(previous + 1) % num_ranks] == 0
            elif phase == PLAY:
                claimed = rec["claim_rank"][t, b]
                if claim is None:
                    if not free and not env.repeat_rank:
                        forced = hand[claimed] == 0
                    claim = dict(claimant=p, cards=[], lie=None, start_hand=hand,
                                 free=free, forced=False if free else forced)
                    forced, asked = None, 0
                assert claim["claimant"] == p and claim["lie"] is None
                assert claim["free"] == free
                is_card = a != env.stop_action
                if is_card:
                    offset = a - env.play_action_start
                    claim["cards"].append(offset)
                    if offset != 0:
                        held = [  # (distance, count at the start, next turn's rank?) of every other rank in hand
                            (
                                min(o, num_ranks - o),
                                claim["start_hand"][(claimed + o) % num_ranks],
                                o == num_agents % num_ranks,
                            )
                            for o in range(1, num_ranks)
                            if hand[(claimed + o) % num_ranks] > 0
                        ]
                        out["bluff_cards"][b, p] += 1
                        out["bluff_offset_sum"][b, p] += min(offset, num_ranks - offset)
                        out["bluff_rank_count_sum"][b, p] += claim["start_hand"][
                            (claimed + offset) % num_ranks
                        ]
                        out["bluff_next_turn_cards"][b, p] += offset == num_agents % num_ranks
                        out["bluff_offset_random_sum"][b, p] += np.mean([d for d, _, _ in held])
                        out["bluff_rank_count_random_sum"][b, p] += np.mean([c for _, c, _ in held])
                        out["bluff_next_turn_random_sum"][b, p] += np.mean([x for _, _, x in held])
                if rec["next_phase"][t, b] == CHALLENGE:
                    size = len(claim["cards"])
                    lie = any(x != 0 for x in claim["cards"])
                    final = rec["hand_sizes"][t, b, p] - is_card == 0
                    claim["lie"], claim["final"], claim["size"] = lie, final, size
                    out["plays"][b, p] += 1
                    out["lies"][b, p] += lie
                    out["final_plays"][b, p] += final
                    out["final_lies"][b, p] += final and lie
                    out["claimed_cards"][b, p] += size
                    out["lie_claimed_cards"][b, p] += lie * size
                    out[f"plays_of_{size}"][b, p] += 1
                    if free:
                        out["free_plays"][b, p] += 1
                        out["free_lies"][b, p] += lie
                    else:
                        assert lie or not claim["forced"]
                        out["required_plays"][b, p] += 1
                        out["required_lies"][b, p] += lie
                        out["forced_plays"][b, p] += claim["forced"]
                        out["padded_lies"][b, p] += lie and 0 in claim["cards"]
            elif phase == CHALLENGE:
                lie, claimant, size = claim["lie"], claim["claimant"], claim["size"]
                assert p == (claimant + 1 + asked) % num_agents
                claimed = rec["claim_rank"][t, b]
                own = hand[claimed] + rec["pile_own"][t, b, p, claimed]
                provable = size + own > per_rank
                assert lie or not provable
                challenge = a == env.challenge_action
                out["lie_decisions"][b, p] += lie
                out["decisions"][b, p] += 1
                out["first_decisions"][b, p] += asked == 0
                out["first_challenges"][b, p] += challenge and asked == 0
                out["provable_decisions"][b, p] += provable
                out["provable_challenges"][b, p] += provable and challenge
                asked += 1
                if challenge or status == 2:
                    out["resolved_claims"][b, claimant] += 1
                    out["resolved_final_plays"][b, claimant] += claim["final"]
                    out["resolved_lies"][b, claimant] += lie
                if challenge:
                    assert status == (1 if lie else 0)
                    loser = claimant if lie else p
                    out["challenges"][b, p] += 1
                    out["caught_lies"][b, p] += lie
                    out["challenged_claims"][b, claimant] += 1
                    out["challenged_final_plays"][b, claimant] += claim["final"]
                    out["pickups_liar" if lie else "pickups_challenger"][b, loser] += 1
                    out["pickup_cards_liar" if lie else "pickup_cards_challenger"][
                        b, loser
                    ] += rec["pile_size"][t, b]
                elif status == 2:
                    out["unchallenged_lies"][b, claimant] += lie
                else:
                    assert status == 3
                if rec["game_winner"][t, b].any():
                    # the claimant's last cards stood: nobody challenged, or
                    # the claim was true
                    assert rec["done"][t, b] and claim["final"]
                    assert list(np.nonzero(rec["game_winner"][t, b])[0]) == [claimant]
                    out["went_out"][b, claimant] += 1
                    out["went_out_on_lie"][b, claimant] += lie
                    out["went_out_start_player"][b, claimant] += (
                        rec["start_player"][t, b] == claimant
                    )
                if challenge or status == 2:
                    claim = None
            if rec["done"][t, b]:
                out["games"][b, p] += 1
                out["step_limit_games"][b, p] += rec["step_limit"][t, b]
                assert rec["step_limit"][t, b] != rec["game_winner"][t, b].any()
                claim, forced = None, None
    return out


# (num_agents, horizon, num_envs, num_steps, seed): short step limits end
# many games (and cut challenge rounds), long ones reach the final plays
ROLLOUTS = {
    "2p_cut": (2, 60, 32, 300, 1),
    "3p_cut": (3, 45, 32, 300, 2),
    "2p": (2, 5000, 64, 1500, 9),
    "3p": (3, 5000, 64, 1500, 10),
    "3p_cut_repeat_rank": (3, 45, 32, 300, 3, True),
    "3p_repeat_rank": (3, 5000, 64, 1500, 11, True),
}


@pytest.mark.parametrize("case", sorted(ROLLOUTS))
def test_random_play_matches_reference(case):
    num_agents, horizon = ROLLOUTS[case][:2]
    rec = random_rollout(*ROLLOUTS[case])
    env = make("bluff", num_agents=num_agents, repeat_rank=case.endswith("repeat_rank"))
    ref = reference_counts(rec, num_agents, env)
    for name in ALL_NAMES:
        got = rec["counts"][name].sum(0)  # (B, num_agents)
        if name in FLOAT_NAMES:
            np.testing.assert_allclose(got, ref[name], rtol=1e-4, err_msg=name)
        else:
            np.testing.assert_array_equal(got, ref[name], err_msg=name)
    # the rollout has the cases we need
    if horizon < 100:
        assert rec["step_limit"].sum() > 50
        assert ref["step_limit_games"].sum() == rec["step_limit"].sum()
    else:
        assert ref["final_plays"].sum() > 100 and ref["final_lies"].sum() > 10
        assert ref["games"].sum() > ref["step_limit_games"].sum()
    assert 0 < ref["unchallenged_lies"].sum() < ref["resolved_lies"].sum()
    assert 0 < ref["caught_lies"].sum() < ref["challenges"].sum()
    # every credit goes to one player
    for name in ALL_NAMES:
        if name in FLOAT_NAMES:
            continue
        if name in ("claimed_cards", "lie_claimed_cards", "bluff_rank_count_sum"):
            values = {0.0, 1.0, 2.0, 3.0, 4.0}
        elif name == "bluff_offset_sum":
            values = set(np.arange(7.0))
        elif name.startswith("pickup_cards"):
            values = set(np.arange(53.0))
        else:
            values = {0.0, 1.0}
        assert set(np.unique(rec["counts"][name].sum(-1))) <= values
    assert ref["bluff_cards"].sum() > 1000
    assert 0 < ref["lie_claimed_cards"].sum() < ref["claimed_cards"].sum()
    assert 0 < ref["forced_plays"].sum() < ref["required_lies"].sum()
    assert 0 < ref["padded_lies"].sum() < ref["required_lies"].sum() - ref["forced_plays"].sum()
    assert 0 < ref["free_lies"].sum() <= ref["free_plays"].sum() <= ref["free_leads"].sum()
    assert 0 < ref["free_leads_top"].sum() < ref["free_leads_held"].sum() < ref["free_leads"].sum()
    assert 0 < ref["provable_challenges"].sum() < ref["provable_decisions"].sum()
    assert 0 < ref["first_challenges"].sum() < ref["first_decisions"].sum()
    assert (ref["first_decisions"].sum() < ref["decisions"].sum()) == (num_agents > 2)
    assert 0 < ref["bluff_next_turn_cards"].sum() < ref["bluff_cards"].sum()
    assert ref["pickups_liar"].sum() > 0 and ref["pickups_challenger"].sum() > 0
    if horizon > 100:
        assert 0 < ref["went_out_on_lie"].sum() < ref["went_out"].sum()
        assert 0 < ref["went_out_start_player"].sum() < ref["went_out"].sum()
        assert 0 < ref["challenged_final_plays"].sum() < ref["resolved_final_plays"].sum()


@pytest.mark.parametrize("num_agents", [2, 3])
def test_uniform_play_values(num_agents):
    """Uniform random play challenges each claim it is asked about with
    probability 1/2, independently of the claim: recall is 1/2, a lie goes
    unchallenged with probability 2^-(num_agents - 1), and precision is the
    share of lies among the claims decided on. (Long step limit: a challenge
    round cut off by it would bias the resolved lies.)"""
    rec = random_rollout(*ROLLOUTS[f"{num_agents}p"])
    gm = Metrics(make("bluff", num_agents=num_agents))
    totals = masked_totals(
        {k: jnp.asarray(v) for k, v in rec["counts"].items()},
        jnp.ones(rec["counts"]["plays"].shape, bool),
    )
    rates = {k: float(v) for k, v in gm.summarize(totals).items()}
    t = {k: float(v) for k, v in totals.items()}

    def close(value, p, n):
        assert n > 2000, n
        assert abs(value - p) < 5 * math.sqrt(p * (1 - p) / n), (value, p, n)

    close(rates["challenge_recall"], 0.5, t["lie_decisions"])
    close(rates["lie_success"], 0.5 ** (num_agents - 1), t["resolved_lies"])
    decisions = (rec["phase"] == CHALLENGE).sum()
    close(rates["challenge_precision"], t["lie_decisions"] / decisions, t["challenges"])
    # random cards lie on most claims
    assert 0.5 < rates["lie_rate"] < 1.0 and t["final_plays"] > 100
    assert 1.0 < rates["claim_size"] < 4.0
    shares = [rates[f"claim_size_{k}_share"] for k in range(1, 5)]
    assert sum(shares) == pytest.approx(1.0) and min(shares) > 0.0
    # random play: an off-rank card's rank is a uniform draw from the other ranks in hand
    assert rates["bluff_offset"] == pytest.approx(rates["bluff_offset_random"], rel=0.03)
    assert rates["bluff_rank_count"] == pytest.approx(rates["bluff_rank_count_random"], rel=0.03)
    assert rates["bluff_next_turn_rate"] == pytest.approx(
        rates["bluff_next_turn_rate_random"], rel=0.1
    )
    # every decision is a fair coin, whoever is asked and whatever the claim
    close(rates["challenge_rate"], 0.5, t["decisions"])
    close(rates["challenge_rate_first"], 0.5, t["first_decisions"])
    if num_agents > 2:
        close(rates["challenge_rate_later"], 0.5, t["decisions"] - t["first_decisions"])
    assert abs(rates["provable_lie_challenge_rate"] - 0.5) < 5 * math.sqrt(
        0.25 / t["provable_decisions"]
    )
    close(rates["claim_challenged_rate"], 1 - 0.5 ** (num_agents - 1), t["resolved_claims"])
    # a free lead names one of the 13 ranks: one held with the share of ranks held
    assert 0.0 < rates["free_lead_top_rank_rate"] < rates["free_lead_held_rate"] < 1.0
    assert 0.0 < rates["forced_lie_rate"] < rates["voluntary_lie_rate"] < 1.0
    assert rates["pickup_size_challenger"] > 0 and rates["pickup_size_liar"] > 0
    assert 1 / (2 * num_agents) < rates["start_player_out_rate"] < 2 / num_agents
