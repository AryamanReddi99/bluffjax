"""The Bluff heuristic: legal everywhere, challenges what it can prove false or
what would win, and beats random players."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.agents.bluff_heuristic import make_policy
from bluffjax.environments.bluff.bluff import CHALLENGE, PLAY

KEY = jax.random.PRNGKey(0)


def play_games(env, heuristic_seats, num_games, key):
    """Full games, heuristic in the given seats and uniform random elsewhere.
    Returns the returns, whether a player went out (the game did not end at
    the step limit), and whether every heuristic action was legal."""
    policy = make_policy(env)
    seats = jnp.asarray(heuristic_seats)

    def one(key):
        key, key_reset = jax.random.split(key)
        state, obs = env.reset(key_reset)

        def body(carry):
            key, state, obs, ret, legal = carry
            key, key_act, key_heur, key_step = jax.random.split(key, 4)
            mask = env.get_avail_actions(state)
            random_action = jax.random.choice(key_act, env.action_dim, p=mask / mask.sum())
            heuristic_action = policy(key_heur, obs, mask)
            use_heuristic = seats[state.current_player_idx]
            legal = legal & (~use_heuristic | mask[heuristic_action])
            action = jnp.where(use_heuristic, heuristic_action, random_action)
            state, obs, reward, _, _, _ = env.step_env(key_step, state, action)
            return key, state, obs, ret + reward, legal

        _, state, _, ret, legal = jax.lax.while_loop(
            lambda c: ~c[1].done,
            body,
            (key, state, obs, jnp.zeros(env.num_agents), jnp.array(True)),
        )
        return ret, state.game_winner.any(), legal

    return jax.tree.map(
        np.asarray, jax.jit(jax.vmap(one))(jax.random.split(key, num_games))
    )


@pytest.mark.parametrize("num_agents", [2, 3])
@pytest.mark.parametrize("repeat_rank", [False, True])
def test_actions_are_legal_in_every_phase(num_agents, repeat_rank):
    env = make("bluff", num_agents=num_agents, horizon=500, repeat_rank=repeat_rank)
    _, _, legal = play_games(env, [True] * num_agents, 64, KEY)
    assert legal.all()


def _challenge_state(env, own_of_claimed_rank, claim_size, claimant_cards_left):
    """Player 1 to answer player 0's claim of claim_size cards of rank 5."""
    state, _ = env.reset(KEY)
    hands = np.zeros((2, env.num_ranks), np.float32)
    hands[1, 5] = own_of_claimed_rank
    hands[1, 9] = 3
    hands[0, 2] = claimant_cards_left
    pile = env.cards_per_rank - hands.sum(0)
    claim = np.zeros(env.num_ranks, np.float32)
    claim[2] = claim_size  # a lie, of cards the pile has
    return state.replace(
        agent_hands=jnp.asarray(hands),
        agent_hand_sizes=jnp.asarray(hands.sum(1), jnp.int32),
        pile_hand=jnp.asarray(pile),
        pile_size=jnp.int32(pile.sum()),
        phase=jnp.int32(CHALLENGE),
        current_player_idx=jnp.int32(1),
        challenge_target_idx=jnp.int32(0),
        claim_size=jnp.int32(claim_size),
        claim_hand=jnp.asarray(claim),
        pile_own=jnp.asarray(np.stack([claim, np.zeros_like(claim)])),
        claim_rank=jnp.int32(5),
        current_rank=jnp.int32(5),
        has_current_rank=jnp.array(True),
        free_lead=jnp.array(False),
    )


@pytest.mark.parametrize(
    "own,size,left,expected",
    [
        (2, 3, 4, True),  # 2 + 3 > 4 cards of a rank: a lie
        (1, 3, 4, False),  # 1 + 3 = 4: could be true
        (0, 1, 0, True),  # last card: challenge or the claimant goes out
        (1, 2, 1, False),
    ],
)
def test_challenge_rule(own, size, left, expected):
    env = make("bluff", num_agents=2, horizon=500)
    state = _challenge_state(env, own, size, left)
    action = make_policy(env)(KEY, env.obs_from_state(state), env.get_avail_actions(state))
    assert int(action) == (env.challenge_action if expected else env.pass_action)


def _claim_state(env, own):
    """Player 0 to claim rank 5 (not a free lead) holding `own` ({rank: cards})."""
    state, _ = env.reset(KEY)
    hands = np.zeros((2, env.num_ranks), np.float32)
    for rank, cards in own.items():
        hands[0, rank] = cards
    hands[1, 1] = 4
    pile = env.cards_per_rank - hands.sum(0)
    return state.replace(
        agent_hands=jnp.asarray(hands),
        agent_hand_sizes=jnp.asarray(hands.sum(1), jnp.int32),
        pile_hand=jnp.asarray(pile),
        pile_size=jnp.int32(pile.sum()),
        phase=jnp.int32(PLAY),
        current_player_idx=jnp.int32(0),
        challenge_target_idx=jnp.int32(0),
        claim_rank=jnp.int32(5),
        current_rank=jnp.int32(5),
        has_current_rank=jnp.array(True),
        free_lead=jnp.array(False),
    )


def _build_claim(env, state):
    """The heuristic's actions until its claim is complete, and the state."""
    policy = make_policy(env)
    obs, actions = env.obs_from_state(state), []
    while int(state.phase) == PLAY:
        action = policy(KEY, obs, env.get_avail_actions(state))
        actions.append(int(action))
        state, obs, *_ = env.step_env(KEY, state, action)
    return actions, state


def test_claims_what_it_holds():
    """Holding three of the rank to claim, it puts the three down and stops."""
    env = make("bluff", num_agents=2, horizon=500)
    actions, state = _build_claim(env, _claim_state(env, {5: 3, 8: 2}))
    assert actions == [env.play_action_start] * 3 + [env.stop_action]
    assert int(state.phase) == CHALLENGE and int(state.claim_size) == 3
    assert float(state.claim_hand[5]) == 3


def test_all_four_need_no_stop():
    """Its fourth card of the claimed rank completes the claim."""
    env = make("bluff", num_agents=2, horizon=500)
    actions, state = _build_claim(env, _claim_state(env, {5: 4, 8: 2}))
    assert actions == [env.play_action_start] * 4
    assert int(state.phase) == CHALLENGE and int(state.claim_size) == 4


def test_bluffs_one_card_when_it_holds_none():
    """Without the rank to claim: one card of the held rank furthest ahead
    in the cycle (rank 3 is 11 ranks after 5, rank 8 only 3), then stop."""
    env = make("bluff", num_agents=2, horizon=500)
    actions, state = _build_claim(env, _claim_state(env, {3: 2, 8: 2}))
    assert actions == [env.play_action_start + 11, env.stop_action]
    assert int(state.claim_size) == 1 and float(state.claim_hand[3]) == 1


@pytest.mark.parametrize("num_agents", [2, 3])
@pytest.mark.parametrize("repeat_rank", [False, True])
def test_beats_random(num_agents, repeat_rank):
    """In seat 0 against random players it goes out far more than its share,
    and the game pays zero-sum rewards."""
    env = make("bluff", num_agents=num_agents, horizon=500, repeat_rank=repeat_rank)
    ret, ended, _ = play_games(env, [True] + [False] * (num_agents - 1), 400, KEY)
    np.testing.assert_allclose(ret.sum(1), 0.0, atol=1e-5)
    assert (ret[:, 0] == 1).mean() > 0.85
    assert ended.mean() > 0.9
