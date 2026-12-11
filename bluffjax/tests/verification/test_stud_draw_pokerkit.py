"""Differential tests of 7-Card Stud and 5-Card Draw against PokerKit.

Both games are replayed in PokerKit with the deal forced to ours: every card
PokerKit deals (hole cards, draw replacements) is the card our environment
dealt to that player. Random legal-action trajectories are compared at every
step: player to act, legal actions, chips each player has put in, street,
folds, the end of the hand and the payoffs.

7-Card Stud is PokerKit's FixedLimitSevenCardStud (antes, bring-in, small and
big bet, at most four bets, completions and raises per street), with every
amount times 840 so that PokerKit's integer chips split every pot exactly
(840 = 2 * lcm(1..7)) and with stacks deep enough never to matter (our stud
has no stacks). Our seat p is PokerKit seat (p - bring-in - 1) % n: PokerKit
gives ties for the best hand showing to the lowest seat, ours to the first
tied player after the bring-in, and stud has no button, so the two rules
agree under this seating. PokerKit burns a card before 4th to 7th street; we
burn cards no player gets. Seven players need all 52 cards without burns, so
for 7 players the same streets are built with no burn.

5-Card Draw is PokerKit's generic State with the streets of its single-draw
games, no-limit betting, blinds 1 and 2, stacks of 100 and StandardHighHand
(PokerKit only ships lowball draw games). Pots are split in exact fractions.
Our bet sizes (half pot, pot, all in) are a menu, not a rule: a size PokerKit
refuses is played only in our env, never in the joint trajectory, and is
counted (see _DRAW_DIFFERENCES).

The hand evaluators are compared with PokerKit's StandardHighHand on random
5- and 7-card hands: our scores must order hands exactly as PokerKit does.
"""

import contextlib
import warnings
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pokerkit = pytest.importorskip("pokerkit")

from bluffjax import make  # noqa: E402
from bluffjax.utils.game_utils.poker_utils import (  # noqa: E402
    _card_rank,
    _card_suit,
    _score_five_card_hand,
    _score_seven_card_hand,
    _score_visible_upcards,
)

pk = pokerkit
RANKS = "A23456789TJQK"  # card % 13 (ace is 0)
SUITS = "cdhs"  # card // 13
AUTOMATIONS = (
    pk.Automation.ANTE_POSTING,
    pk.Automation.BET_COLLECTION,
    pk.Automation.BLIND_OR_STRADDLE_POSTING,
    pk.Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    pk.Automation.HAND_KILLING,
    pk.Automation.CHIPS_PUSHING,
    pk.Automation.CHIPS_PULLING,
)
STUD_SCALE = 840
STUD_STACK = 10**9
CALL, RAISE, FOLD, CHECK = 0, 1, 2, 3  # stud actions
D_CALL, D_HALF, D_POT, D_ALL_IN, D_FOLD = 0, 1, 2, 3, 4  # draw betting actions
NUM_DRAW_BETTING = 5


def pk_card(card: int) -> str:
    return RANKS[card % 13] + SUITS[card // 13]


def pk_cards(cards) -> str:
    return "".join(pk_card(int(c)) for c in cards)


@contextlib.contextmanager
def _quiet():
    """Silences PokerKit's advisory warnings (folding when checking is free,
    dealing a card PokerKit would not pick, reusing mucked cards)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _batched(env):
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step_env))
    avail = jax.jit(jax.vmap(env.get_avail_actions))
    return reset, step, avail


def _row(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


# ---------------------------------------------------------------- 7-Card Stud


def _stud_state(n: int):
    if n <= 6:
        return pk.FixedLimitSevenCardStud.create_state(
            AUTOMATIONS,
            True,
            STUD_SCALE // 2,
            STUD_SCALE // 2,
            STUD_SCALE,
            2 * STUD_SCALE,
            STUD_STACK,
            n,
            mode=pk.Mode.CASH_GAME,
        )
    template = pk.FixedLimitSevenCardStud(
        AUTOMATIONS,
        True,
        STUD_SCALE // 2,
        STUD_SCALE // 2,
        STUD_SCALE,
        2 * STUD_SCALE,
        mode=pk.Mode.CASH_GAME,
    )
    streets = tuple(
        pk.Street(
            False,
            s.hole_dealing_statuses,
            s.board_dealing_count,
            s.draw_status,
            s.opening,
            s.min_completion_betting_or_raising_amount,
            s.max_completion_betting_or_raising_count,
        )
        for s in template.streets
    )
    return pk.State(
        AUTOMATIONS,
        pk.Deck.STANDARD,
        (pk.StandardHighHand,),
        streets,
        pk.BettingStructure.FIXED_LIMIT,
        True,
        STUD_SCALE // 2,
        0,
        STUD_SCALE // 2,
        STUD_STACK,
        n,
        mode=pk.Mode.CASH_GAME,
    )


class StudGame:
    """One stud hand mirrored in PokerKit."""

    def __init__(self, n: int, state):
        self.n = n
        self.bring_in = int(state.bring_in_idx)
        self.pk = _stud_state(n)
        # Burns (n <= 6 only): the last 4 cards, as at most 7 n <= 42 are dealt.
        self.burns = [pk_card(int(c)) for c in np.asarray(state.deck)[-4:]]
        self.sync(state)

    def seat(self, p: int) -> int:
        return (p - self.bring_in - 1) % self.n

    def player(self, seat: int) -> int:
        return (seat + self.bring_in + 1) % self.n

    def sync(self, state):
        """Burns and deals whatever PokerKit asks for, from our cards."""
        cards = np.asarray(state.agent_cards)
        while True:
            if self.pk.can_burn_card():
                self.pk.burn_card(self.burns.pop())
            elif self.pk.hole_dealee_index is not None:
                s = self.pk.hole_dealee_index
                slot = len(self.pk.hole_cards[s])
                card = int(cards[self.player(s), slot])
                assert card >= 0, f"PokerKit deals slot {slot} of seat {s}; we did not"
                with _quiet():
                    self.pk.deal_hole(pk_card(card), s)
            else:
                return

    def legal(self) -> np.ndarray:
        g = self.pk
        if g.bring_in_status:
            return np.array([True, g.can_complete_bet_or_raise_to(), False, False])
        to_call = g.checking_or_calling_amount
        return np.array(
            [to_call > 0, g.can_complete_bet_or_raise_to(), True, to_call == 0]
        )

    def compare(self, state, mask, where: str):
        g = self.pk
        assert g.status, f"{where}: PokerKit hand over, ours is not"
        p = int(state.current_player_idx)
        assert g.actor_index == self.seat(p), (
            f"{where}: we act with player {p} (seat {self.seat(p)}), "
            f"PokerKit with seat {g.actor_index}"
        )
        assert g.street_index == int(state.stage), f"{where}: street"
        np.testing.assert_array_equal(mask, self.legal(), err_msg=f"{where}: legal")
        chips_in = np.asarray(state.chips_in) * STUD_SCALE
        put_in = [STUD_STACK - g.stacks[self.seat(q)] for q in range(self.n)]
        np.testing.assert_allclose(chips_in, put_in, err_msg=f"{where}: chips in")
        in_hand = [bool(g.statuses[self.seat(q)]) for q in range(self.n)]
        np.testing.assert_array_equal(
            ~np.asarray(state.folded), in_hand, err_msg=f"{where}: folds"
        )

    def act(self, action: int):
        g = self.pk
        if g.bring_in_status:
            if action == CALL:
                g.post_bring_in()
            else:
                g.complete_bet_or_raise_to()
        elif action in (CALL, CHECK):
            g.check_or_call()
        elif action == RAISE:
            g.complete_bet_or_raise_to()
        else:
            with _quiet():
                g.fold()


def run_stud(n: int, num_games: int, seed: int) -> dict:
    """Plays num_games random hands of n-player stud in both engines; returns
    counts."""
    env = make("seven_card_stud", num_agents=n)
    reset, step, avail = _batched(env)
    rng = np.random.default_rng(seed)
    keys = jax.random.split(jax.random.PRNGKey(seed), num_games)
    states, _ = reset(keys)
    games = [StudGame(n, _row(states, i)) for i in range(num_games)]
    history = [[] for _ in range(num_games)]
    done = np.zeros(num_games, dtype=bool)
    fold_weight = rng.choice([0.05, 1.0], size=num_games)
    stats = {"games": num_games, "steps": 0, "showdowns": 0, "split_pots": 0}
    t = 0
    while not done.all():
        masks = np.asarray(avail(states))
        actions = np.zeros(num_games, dtype=np.int32)
        for i in np.flatnonzero(~done):
            where = f"stud n={n} seed={seed} game={i} t={t} actions={history[i]}"
            games[i].compare(_row(states, i), masks[i], where)
            w = masks[i] * np.array([1.0, 1.0, fold_weight[i], 1.0])
            actions[i] = rng.choice(4, p=w / w.sum())
            games[i].act(int(actions[i]))
            history[i].append(int(actions[i]))
            stats["steps"] += 1
        keys = jax.random.split(jax.random.PRNGKey(seed + 1 + t), num_games)
        states, _, rewards, _, dones, _ = step(keys, states, jnp.asarray(actions))
        rewards = np.asarray(rewards)
        for i in np.flatnonzero(~done):
            where = f"stud n={n} seed={seed} game={i} actions={history[i]}"
            g = games[i]
            st = _row(states, i)
            if bool(dones[i]):
                assert not g.pk.status, f"{where}: we ended the hand, PokerKit not"
                payoffs = [g.pk.payoffs[g.seat(q)] for q in range(n)]
                np.testing.assert_allclose(
                    rewards[i] * STUD_SCALE, payoffs, atol=1e-2, err_msg=where
                )
                live = ~np.asarray(st.folded)
                if live.sum() > 1:
                    stats["showdowns"] += 1
                    won = rewards[i] + np.asarray(st.chips_in) > 0
                    stats["split_pots"] += int(won.sum() > 1)
                done[i] = True
            else:
                g.sync(st)
        t += 1
    return stats


# ---------------------------------------------------------------- 5-Card Draw


def _draw_state(n: int, init_chips: int):
    min_bet = 2
    streets = (
        pk.Street(False, (False,) * 5, 0, False, pk.Opening.POSITION, min_bet, None),
        pk.Street(True, (), 0, True, pk.Opening.POSITION, min_bet, None),
    )
    return pk.State(
        AUTOMATIONS,
        pk.Deck.STANDARD,
        (pk.StandardHighHand,),
        streets,
        pk.BettingStructure.NO_LIMIT,
        True,
        0,
        (1, 2),
        0,
        init_chips,
        n,
        mode=pk.Mode.CASH_GAME,
        divmod=lambda a, b: (Fraction(a, b), 0),
    )


# Bet sizes of ours that PokerKit refuses, by the PokerKit rule that refuses
# them. Anything else is a mismatch.
_DRAW_DIFFERENCES = ("below_min_raise", "betting_not_reopened")


class DrawGame:
    """One 5-Card Draw hand mirrored in PokerKit."""

    def __init__(self, n: int, state, init_chips: int):
        self.n = n
        self.init_chips = init_chips
        self.sb = int(state.small_blind_idx)
        self.pk = _draw_state(n, init_chips)
        self.pending = {}  # seat -> replacement cards still to deal
        for p in range(n):
            self.pending[self.seat(p)] = [pk_card(int(c)) for c in state.agent_cards[p]]
        self.sync()
        g = self.pk
        assert g.bets[self.seat(self.sb)] == 1, "small blind seat"
        assert g.bets[self.seat((self.sb + 1) % n)] == 2, "big blind seat"

    def seat(self, p: int) -> int:
        # PokerKit seats: 0 SB, 1 BB, ... (heads-up: 0 BB, 1 SB and button).
        if self.n == 2:
            return (p - self.sb + 1) % 2
        return (p - self.sb) % self.n

    def sync(self):
        g = self.pk
        with _quiet():
            while True:
                if g.can_burn_card():
                    g.burn_card("??")
                elif g.hole_dealee_index is not None and self.pending.get(
                    g.hole_dealee_index
                ):
                    s = g.hole_dealee_index
                    g.deal_hole(self.pending[s].pop(0), s)
                else:
                    return

    def betting(self) -> bool:
        return self.pk.actor_index is not None

    def raise_status(self, state, action: int) -> str:
        """'ok' if PokerKit accepts our raise action, else the reason."""
        g = self.pk
        p = int(state.current_player_idx)
        amount = self.amount(state, action)
        to = float(state.round_raised[p]) + amount
        if g.can_complete_bet_or_raise_to(to):
            return "ok"
        if not g.can_complete_bet_or_raise_to():
            return "betting_not_reopened"
        if to < g.min_completion_betting_or_raising_to_amount:
            return "below_min_raise"
        return "other"

    @staticmethod
    def amount(state, action: int) -> float:
        p = int(state.current_player_idx)
        pot = float(np.sum(state.chips_in))
        return [
            float(np.max(state.round_raised) - state.round_raised[p]),
            float(np.floor(pot / 2)),
            pot,
            float(state.remaining_chips[p]),
        ][action]

    def compare(self, state, mask, where: str, counts: dict) -> np.ndarray:
        """Checks state and legal actions; returns our legal actions that
        PokerKit also allows."""
        g = self.pk
        assert g.status, f"{where}: PokerKit hand over, ours is not"
        p = int(state.current_player_idx)
        stage = int(state.stage)
        if stage == 1:
            assert g.street_index == 1 and not self.betting(), f"{where}: draw"
            assert g.stand_patter_or_discarder_index == self.seat(p), (
                f"{where}: we draw with {p} (seat {self.seat(p)}), PokerKit with "
                f"{g.stand_patter_or_discarder_index}"
            )
            assert mask[NUM_DRAW_BETTING:].all() and not mask[:NUM_DRAW_BETTING].any()
            return mask
        assert g.street_index == stage // 2 and self.betting(), f"{where}: street"
        assert g.actor_index == self.seat(p), (
            f"{where}: we act with {p} (seat {self.seat(p)}), PokerKit with "
            f"{g.actor_index}"
        )
        assert not mask[NUM_DRAW_BETTING:].any(), f"{where}: draw action legal"
        for q in range(self.n):
            s = self.seat(q)
            assert self.init_chips - g.stacks[s] == state.chips_in[q], f"{where}: chips"
            assert g.bets[s] == state.round_raised[q], f"{where}: bets"
            assert g.statuses[s] == (not state.folded[q]), f"{where}: folds"
        assert mask[D_CALL] and mask[D_FOLD], f"{where}: call/fold"
        assert g.checking_or_calling_amount == self.amount(state, D_CALL), where
        joint = mask.copy()
        for a in (D_HALF, D_POT, D_ALL_IN):
            if mask[a]:
                status = self.raise_status(state, a)
                if status != "ok":
                    assert status in _DRAW_DIFFERENCES, f"{where}: action {a} {status}"
                    counts[status] += 1
                    joint[a] = False
        # Any raise PokerKit allows has an all-in size we offer.
        if g.can_complete_bet_or_raise_to():
            assert mask[D_ALL_IN], f"{where}: PokerKit can raise, we can't go all in"
        return joint

    def act(self, state, action: int, new_state, where: str):
        g = self.pk
        if action >= NUM_DRAW_BETTING:
            p = int(state.current_player_idx)
            keep = [(action - NUM_DRAW_BETTING) >> j & 1 for j in range(5)]
            old = [int(c) for c in state.agent_cards[p]]
            with _quiet():
                g.stand_pat_or_discard(pk_cards(c for c, k in zip(old, keep) if not k))
            new = drawn_cards(state, new_state, p, keep, where)
            self.pending[self.seat(p)] = [pk_card(c) for c in new]
        elif action == D_CALL:
            g.check_or_call()
        elif action == D_FOLD:
            with _quiet():
                g.fold()
        else:
            to = float(state.round_raised[int(state.current_player_idx)])
            g.complete_bet_or_raise_to(int(to + self.amount(state, action)))
        self.sync()


def drawn_cards(state, new_state, p: int, keep, where: str) -> list[int]:
    """The replacements player p drew. They are the top of the stock; if it
    runs out, the rest of it and then cards of the discard pile, and cards
    p just discarded only if the pile is too small."""
    old = [int(c) for c in state.agent_cards[p]]
    kept = {c for c, k in zip(old, keep) if k}
    new = [int(c) for c in new_state.agent_cards[p] if int(c) not in kept]
    num = 5 - sum(keep)
    assert len(new) == num, where
    stock = [int(c) for c in np.asarray(state.shuffled_deck)[int(state.deck_idx) :]]
    if num <= len(stock):
        assert set(new) == set(stock[:num]), f"{where}: not the top of the stock"
    else:
        pile = set(np.flatnonzero(np.asarray(state.discards)).tolist())
        own = set(old) - kept if num - len(stock) > len(pile) else set()
        assert set(stock) <= set(new), f"{where}: stock not used up first"
        assert set(new) - set(stock) <= pile | own, f"{where}: drew a card from no pile"
    return new


def check_draw_cards(state, where: str):
    """Every card is in exactly one place: a hand, the stock or the discards."""
    hands = np.asarray(state.agent_cards).reshape(-1)
    stock = np.asarray(state.shuffled_deck)[int(state.deck_idx) :]
    discards = np.flatnonzero(np.asarray(state.discards))
    every = np.concatenate([hands, stock, discards])
    assert len(every) == 52 and set(every.tolist()) == set(range(52)), where
    for row in np.asarray(state.agent_cards):
        assert (np.diff(row) > 0).all(), f"{where}: hand not sorted"


def run_draw(n: int, num_games: int, seed: int, init_chips: int = 100) -> dict:
    env = make("five_card_draw", num_agents=n, init_chips=init_chips)
    reset, step, avail = _batched(env)
    rng = np.random.default_rng(seed)
    keys = jax.random.split(jax.random.PRNGKey(seed), num_games)
    states, _ = reset(keys)
    games = [DrawGame(n, _row(states, i), init_chips) for i in range(num_games)]
    history = [[] for _ in range(num_games)]
    done = np.zeros(num_games, dtype=bool)
    fold_weight = rng.choice([0.05, 1.0], size=num_games)
    stats = {
        "games": num_games,
        "steps": 0,
        "draws": 0,
        "reshuffles": 0,
        "showdowns": 0,
        "split_pots": 0,
        **{k: 0 for k in _DRAW_DIFFERENCES},
    }
    t = 0
    while not done.all():
        masks = np.asarray(avail(states))
        actions = np.zeros(num_games, dtype=np.int32)
        for i in np.flatnonzero(~done):
            where = f"draw n={n} seed={seed} game={i} t={t} actions={history[i]}"
            st = _row(states, i)
            joint = games[i].compare(st, masks[i], where, stats)
            w = joint.astype(float)
            w[D_FOLD] *= fold_weight[i]
            actions[i] = rng.choice(len(w), p=w / w.sum())
            history[i].append(int(actions[i]))
            stats["steps"] += 1
        keys = jax.random.split(jax.random.PRNGKey(seed + 1 + t), num_games)
        new_states, _, rewards, _, dones, _ = step(keys, states, jnp.asarray(actions))
        rewards = np.asarray(rewards)
        for i in np.flatnonzero(~done):
            where = f"draw n={n} seed={seed} game={i} actions={history[i]}"
            g = games[i]
            st, new = _row(states, i), _row(new_states, i)
            if int(actions[i]) >= NUM_DRAW_BETTING:
                stats["draws"] += 1
                stats["reshuffles"] += int(
                    not np.array_equal(st.shuffled_deck, new.shuffled_deck)
                )
                check_draw_cards(new, where)
            g.act(st, int(actions[i]), new, where)
            if bool(dones[i]):
                assert not g.pk.status, f"{where}: we ended the hand, PokerKit not"
                payoffs = [float(g.pk.payoffs[g.seat(q)]) for q in range(n)]
                np.testing.assert_allclose(
                    rewards[i], payoffs, atol=1e-4, err_msg=where
                )
                live = ~np.asarray(new.folded)
                if live.sum() > 1:
                    stats["showdowns"] += 1
                    won = rewards[i] + np.asarray(new.chips_in) > 0
                    stats["split_pots"] += int(won.sum() > 1)
                done[i] = True
        states = new_states
        t += 1
    return stats


# ------------------------------------------------------------ hand evaluators

_score5 = jax.jit(
    jax.vmap(lambda h: _score_five_card_hand(_card_rank(h), _card_suit(h)))
)
_score7 = jax.jit(jax.vmap(_score_seven_card_hand))
_score_up = jax.jit(jax.vmap(_score_visible_upcards))
_UP_LOOKUP = pk.state._HighHandOpeningLookup()


def pk_strength(cards) -> int:
    """PokerKit's StandardHighHand strength of the best five of the cards."""
    return pk.StandardHighHand.from_game(pk_cards(cards)).entry.index


def check_same_order(ours: np.ndarray, theirs: np.ndarray, hands: np.ndarray):
    """ours and theirs must rank the hands identically (ties included)."""
    order = np.lexsort((theirs, ours))
    o, t = ours[order], theirs[order]
    same_o, same_t = o[1:] == o[:-1], t[1:] == t[:-1]
    bad = np.flatnonzero((same_o != same_t) | (t[1:] < t[:-1]))
    if len(bad):
        a, b = order[bad[0]], order[bad[0] + 1]
        raise AssertionError(
            f"order differs: {pk_cards(hands[a])} (ours {ours[a]}, PokerKit "
            f"{theirs[a]}) vs {pk_cards(hands[b])} (ours {ours[b]}, PokerKit "
            f"{theirs[b]})"
        )


def random_hands(rng, num: int, size: int) -> np.ndarray:
    return np.argsort(rng.random((num, 52)), axis=1)[:, :size].astype(np.int32)


def check_upcards(num: int, size: int, seed: int):
    """Best hand showing (2-4 face-up stud cards): ours against the lookup
    PokerKit's stud games use to pick the first player to act."""
    hands = random_hands(np.random.default_rng(seed), num, size)
    ours = np.asarray(_score_up(jnp.asarray(hands)))
    theirs = np.array([_UP_LOOKUP.get_entry(pk_cards(h)).index for h in hands])
    check_same_order(ours, theirs, hands)


def check_evaluator(num: int, size: int, seed: int):
    hands = random_hands(np.random.default_rng(seed), num, size)
    score = _score5 if size == 5 else _score7
    ours = np.asarray(score(jnp.asarray(hands)))
    theirs = np.array([pk_strength(h) for h in hands])
    check_same_order(ours, theirs, hands)
    if size == 5:
        # The seven-card scorer must agree with the five-card one on 5 cards.
        np.testing.assert_array_equal(ours, np.asarray(_score7(jnp.asarray(hands))))


# ---------------------------------------------------------------------- tests


@pytest.mark.parametrize("n", [2, 3, 4, 7])
def test_stud_matches_pokerkit(n):
    stats = run_stud(n, num_games=150 if n == 2 else 60, seed=n)
    assert stats["showdowns"] > 0


@pytest.mark.parametrize("n", [2, 3, 6])
def test_draw_matches_pokerkit(n):
    stats = run_draw(n, num_games=150 if n == 2 else 60, seed=n)
    assert stats["showdowns"] > 0 and stats["draws"] > 0


def test_draw_reshuffle_keeps_every_card():
    """Ten players leave 2 cards in the stock, so most draws reshuffle; the
    replayed hands still match PokerKit (with the forced replacements)."""
    stats = run_draw(10, num_games=40, seed=10)
    assert stats["reshuffles"] > 0


@pytest.mark.parametrize("size", [5, 6, 7])
def test_evaluator_orders_hands_like_pokerkit(size):
    check_evaluator(20_000, size, seed=size)


@pytest.mark.parametrize("size", [2, 3, 4])
def test_upcards_order_like_pokerkit(size):
    check_upcards(50_000, size, seed=size)


def test_evaluator_categories_like_pokerkit():
    """Hands of each category, from fixed examples, rank like PokerKit."""
    examples = [
        "2c3c4c5c6c",
        "Ac2c3c4c5c",
        "TsJsQsKsAs",
        "AcAdAhAsKc",
        "2c2d2h3s3c",
        "3c3d3h2s2c",
        "Kc9c7c5c3c",
        "Ac2d3h4s5c",
        "9cTdJhQsKc",
        "7c7d7h2s3c",
        "AcAdKhKsQc",
        "AcAdKhKs2c",
        "2c2d3h4s5c",
        "AcKdQhJs9c",
        "7c5d4h3s2c",
    ]
    hands = np.array(
        [
            [SUITS.index(e[i + 1]) * 13 + RANKS.index(e[i]) for i in range(0, 10, 2)]
            for e in examples
        ],
        dtype=np.int32,
    )
    ours = np.asarray(_score5(jnp.asarray(hands)))
    theirs = np.array([pk_strength(h) for h in hands])
    check_same_order(ours, theirs, hands)
