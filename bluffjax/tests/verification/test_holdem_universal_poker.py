"""
Differential test of heads-up Limit and No-Limit Hold'em against OpenSpiel's
universal_poker (the ACPC game engine).

Both games are played with the same deal on both sides: the hole cards and the
board our reset() drew are fed to universal_poker's chance nodes. Seat 0 of
universal_poker is our small blind (the button), seat 1 our big blind, so the
random start player maps onto a fixed ACPC seating. At every decision we
compare the player to act, the legal actions, the chips in the pot, the
betting round, the terminal flag and the observation of the player to act
(cards, raise counts, position, and in No-Limit the chips in); at the end of
the hand we compare the payoffs, in chips.

Limit Hold'em uses betting=limit. No-Limit uses bettingAbstraction=fullgame,
where an action is the total a player has put in after a raise, and each of
our pot-fraction raises is translated into that amount.

Known rule differences, counted and skipped rather than failed:
- our fold is legal when nothing is to call; ACPC only allows folding to a
  bet. Our payoff for such a fold is checked on its own.
- No-Limit: our half-pot raise can be smaller than the ACPC minimum raise
  (the size of the last bet or raise, at least the big blind). Such a raise
  is not legal in universal_poker and is never played.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.environments.texas_limit_holdem.texas_limit_holdem import (
    TexasLimitHoldem,
)
from bluffjax.environments.texas_nolimit_holdem.texas_nolimit_holdem import (
    TexasNoLimitHoldem,
)

pyspiel = pytest.importorskip("pyspiel")

STACK = 100

_COMMON = (
    "numPlayers=2,numRounds=4,blind=1 2,firstPlayer=1 2 2 2,"
    "numSuits=4,numRanks=13,numHoleCards=2,numBoardCards=0 3 1 1"
)
# Our Limit Hold'em allows 4 raises in every round, the blinds not counted.
LIMIT_GAME = (
    f"universal_poker(betting=limit,{_COMMON},raiseSize=2 2 4 4,"
    f"maxRaises=4 4 4 4,stack={STACK} {STACK})"
)
NOLIMIT_GAME = (
    f"universal_poker(betting=nolimit,{_COMMON},stack={STACK} {STACK},"
    "bettingAbstraction=fullgame)"
)

OS_FOLD, OS_CALL, OS_RAISE = 0, 1, 2  # limit actions; no-limit raises are amounts
RANKS = "23456789TJQKA"
SUITS = "cdhs"


def to_acpc(card: int) -> int:
    """Our card (rank card % 13 with 0 the ace, suit card // 13) as an ACPC card."""
    rank = card % 13
    rank_idx = 12 if rank == 0 else rank - 1
    return rank_idx * 4 + card // 13


def parse_cards(text: str) -> list[int]:
    return [
        RANKS.index(text[i]) * 4 + SUITS.index(text[i + 1])
        for i in range(0, len(text), 2)
    ]


def os_view(state) -> tuple[list[str], list[int]]:
    """Betting of every round so far (ACPC notation) and chips in per seat."""
    text = str(state)
    acpc = text.split("ACPC State: ")[1].split("\n")[0]
    betting = acpc.split(":")[2].split("/")
    spent_text = text.split("Spent: [")[1].split("]")[0].split()
    spent = [int(spent_text[1]), int(spent_text[3])]
    return betting, spent


def os_cards(state, seat: int) -> tuple[list[int], list[int]]:
    info = state.information_state_string(seat)
    private = info.split("[Private: ")[1].split("]")[0]
    public = info.split("[Public: ")[1].split("]")[0]
    return parse_cards(private), parse_cards(public)


class Limit:
    name = "limit"
    game_string = LIMIT_GAME
    # call, raise, fold, check
    weights = np.array([4.0, 2.0, 1.0, 4.0])
    check_down = (0, 3)  # call / check

    def __init__(self):
        self.env = TexasLimitHoldem()

    def to_os(self, action: int, os_spent, seat) -> int | None:
        """Our action as a universal_poker action; a call with nothing to
        call and a check facing a bet have none."""
        facing_bet = os_spent[seat] < max(os_spent)
        if action == 0:
            return OS_CALL if facing_bet else None
        if action == 3:
            return None if facing_bet else OS_CALL
        return OS_RAISE if action == 1 else OS_FOLD

    sized_raises = ()  # actions whose universal_poker action is a raise-to

    def check_obs(self, obs, betting, os_spent, seat):
        raises = [b.count("r") for b in betting] + [0] * (4 - len(betting))
        for r in range(4):
            onehot = obs[52 + 5 * r : 57 + 5 * r]
            assert onehot.sum() == 1 and onehot[raises[r]] == 1, (r, raises, obs)
        assert obs[72 + seat] == 1 and obs[72:].sum() == 1


class NoLimit:
    name = "nolimit"
    game_string = NOLIMIT_GAME
    # check/call, half pot, pot, all in, fold
    weights = np.array([4.0, 2.0, 2.0, 1.0, 1.0])
    check_down = (0,)

    def __init__(self):
        self.env = TexasNoLimitHoldem(init_chips=STACK)

    def to_os(self, action: int, os_spent, seat) -> int:
        """Our action as a universal_poker fullgame action (raise-to total)."""
        own = os_spent[seat]
        pot = sum(os_spent)
        if action == 0:
            return OS_CALL
        if action == 1:
            return own + pot // 2
        if action == 2:
            return own + pot
        if action == 3:
            return STACK
        return OS_FOLD

    sized_raises = (1, 2, 3)  # actions whose universal_poker action is a raise-to

    def check_obs(self, obs, betting, os_spent, seat):
        np.testing.assert_allclose(
            obs[52:54], [os_spent[seat] / STACK, max(os_spent) / STACK], rtol=1e-6,
            err_msg=str(os_spent),
        )
        raises = [b.count("r") for b in betting] + [0] * (4 - len(betting))
        for r in range(4):
            onehot = obs[54 + 5 * r : 59 + 5 * r]
            assert onehot.sum() == 1 and onehot[min(raises[r], 4)] == 1, (r, raises)
        assert obs[74 + seat] == 1 and obs[74:].sum() == 1


def _feed_chance(os_state, deal: list[int]) -> None:
    while os_state.is_chance_node():
        card = deal.pop(0)
        assert card in os_state.legal_actions()
        os_state.apply_action(card)


def play_hand(game, os_game, key, np_rng, stats, check_down=False):
    """Plays one hand in both engines, asserting they agree at every step."""
    env = game.env
    state, obs = env.reset(key)
    sb = int(state.small_blind_idx)
    seat_of = lambda p: (p - sb) % 2  # noqa: E731
    player_of = [sb, 1 - sb]
    cards = np.asarray(state.agent_cards)
    board = [int(c) for c in state.flop_cards] + [
        int(state.turn_card),
        int(state.river_card),
    ]
    deal = [to_acpc(int(c)) for c in list(cards[sb]) + list(cards[1 - sb]) + board]
    os_state = os_game.new_initial_state()
    _feed_chance(os_state, deal)
    actions = []
    ctx = lambda: f"key={np.asarray(key).tolist()} sb={sb} ours={actions}"  # noqa: E731

    while True:
        done = bool(state.done)
        assert done == os_state.is_terminal(), ctx()
        if done:
            break
        betting, os_spent = os_view(os_state)
        seat = os_state.current_player()
        player = int(state.current_player_idx)
        assert seat_of(player) == seat, ctx()
        assert int(state.stage) == len(betting) - 1, ctx()
        chips = np.asarray(state.chips_in)
        assert [chips[player_of[0]], chips[player_of[1]]] == os_spent, ctx()

        # Observation of the player to act.
        obs = np.asarray(obs)
        private, public = os_cards(os_state, seat)
        seen = sorted(to_acpc(c) for c in np.flatnonzero(obs[:52]))
        assert seen == sorted(private + public), ctx()
        game.check_obs(obs, betting, os_spent, seat)

        # Legal actions.
        ours = np.asarray(env.get_avail_actions(state))
        os_legal = set(os_state.legal_actions())
        facing_bet = os_spent[seat] < max(os_spent)
        playable = np.zeros_like(ours)
        for a in range(len(ours)):
            os_a = game.to_os(a, os_spent, seat)
            in_os = os_a is not None and os_a in os_legal
            if ours[a] and not in_os:
                if os_a == OS_FOLD and not facing_bet:
                    stats["fold_nothing_to_call_offered"] += 1
                    _check_free_fold(env, state, player)
                elif a in game.sized_raises and max(os_spent) < os_a < min(
                    (x for x in os_legal if x > OS_CALL), default=STACK + 1
                ):
                    stats["below_min_raise_offered"] += 1
                else:
                    raise AssertionError(f"ours legal, OS not: action {a} {ctx()}")
            elif in_os and not ours[a]:
                raise AssertionError(f"OS legal, ours not: action {a} {ctx()}")
            playable[a] = ours[a] and in_os
        # Every universal_poker action has an action of ours, apart from the
        # No-Limit raise sizes outside our abstraction.
        mapped = {game.to_os(a, os_spent, seat) for a in np.flatnonzero(ours)}
        must_map = os_legal if not game.sized_raises else {OS_FOLD, OS_CALL, STACK}
        assert os_legal & must_map <= mapped, ctx()

        # Pick a random action legal in both games and play it.
        if check_down:
            action = next(a for a in game.check_down if playable[a])
        else:
            w = game.weights * playable
            action = int(np_rng.choice(len(w), p=w / w.sum()))
        actions.append(action)
        os_state.apply_action(game.to_os(action, os_spent, seat))
        _feed_chance(os_state, deal)
        state, obs, reward, _, _, _ = env.step_env(key, state, jnp.int32(action))
        reward = np.asarray(reward)
        if not bool(state.done):
            assert not reward.any(), ctx()

    os_returns = os_state.returns()
    ours_by_seat = [float(reward[player_of[0]]), float(reward[player_of[1]])]
    assert ours_by_seat == os_returns, f"{ours_by_seat} vs {os_returns} {ctx()}"
    stats["hands"] += 1
    stats["steps"] += len(actions)
    if not np.asarray(state.folded).any():
        stats["showdowns"] += 1
        stats["split_pots"] += int(os_returns[0] == 0)


def _check_free_fold(env, state, player):
    """Folding with nothing to call loses exactly the chips already in."""
    fold = 2 if isinstance(env, TexasLimitHoldem) else 4
    next_state, _, reward, _, _, _ = env.step_env(
        jax.random.PRNGKey(0), state, jnp.int32(fold)
    )
    reward = np.asarray(reward)
    chips = float(state.chips_in[player])
    assert bool(next_state.done)
    assert reward[player] == -chips and reward[1 - player] == chips


def run(game_cls, num_hands, num_check_down, seed=0):
    game = game_cls()
    os_game = pyspiel.load_game(game.game_string)
    np_rng = np.random.default_rng(seed)
    keys = jax.random.split(jax.random.PRNGKey(seed), num_hands + num_check_down)
    stats = {
        k: 0
        for k in (
            "hands",
            "steps",
            "showdowns",
            "split_pots",
            "fold_nothing_to_call_offered",
            "below_min_raise_offered",
        )
    }
    for i, key in enumerate(keys):
        play_hand(game, os_game, key, np_rng, stats, check_down=i >= num_hands)
    return stats


@pytest.mark.parametrize("game_cls", [Limit, NoLimit], ids=["limit", "nolimit"])
def test_matches_universal_poker(game_cls):
    stats = run(game_cls, num_hands=4000, num_check_down=1000)
    assert stats["hands"] == 5000
    assert stats["showdowns"] >= 1000 and stats["split_pots"] > 0
