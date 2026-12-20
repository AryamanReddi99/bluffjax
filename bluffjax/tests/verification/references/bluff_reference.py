"""Independent, plain-Python reference implementation of the Bluff environment.

Written only from rules.md and spec.md in this folder, for differential testing.
It favours readability over speed: every rule is one obvious block of code.
Interpretations of under-specified points are listed in AMBIGUITIES.md and
marked "(A<n>)" in the comments below.

All internal state is kept in ABSOLUTE ranks and ABSOLUTE seats. Relative rank
offsets and relative seats appear only at the interface (actions and the
observation).
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PHASE_NAME_RANK = 0
PHASE_PLAY = 1
PHASE_CHALLENGE = 2

MAX_CLAIM_SIZE = 4
PLAYED_SINCE_LEVELS = 8

Counts = Union[np.ndarray, Sequence[int], Sequence[Sequence[int]]]


class BluffReference:
    def __init__(
        self,
        num_agents: int = 3,
        num_decks: int = 1,
        num_ranks: int = 13,
        num_suits: int = 4,
        horizon: int = 100,
        repeat_rank: bool = False,
    ) -> None:
        # repeat_rank: a claim that is not a free lead is of the previous
        # claim's rank or of the one above, as the claimant chooses (it names
        # offset 0 or 1 first); without it, always of the one above.
        self.repeat_rank = repeat_rank
        self.num_agents = num_agents
        self.num_decks = num_decks
        self.num_ranks = num_ranks
        self.num_suits = num_suits
        self.horizon = horizon

        self.cards_per_rank = num_suits * num_decks  # C
        self.deck_size = num_ranks * self.cards_per_rank  # D

        n, R, C, D = num_agents, num_ranks, self.cards_per_rank, self.deck_size

        # Actions: 2R + 3, each decision with its own indices.
        self.name_action_start = 0  # [0, R): name the rank at offset a (phase 0)
        self.play_action_start = R  # [R, 2R): put down a card of rank offset a - R (phase 1)
        self.stop_action = 2 * R  # stop (phase 1)
        self.challenge_action = 2 * R + 1  # challenge (phase 2)
        self.pass_action = 2 * R + 2  # pass (phase 2)
        self.action_dim = 2 * R + 3

        # Observation blocks, in the order of spec.md.
        block_sizes: List[Tuple[str, int]] = [
            ("hand", C * R),
            ("claim_cards", C * R),
            ("pile_claims", (C + 1) * R),
            ("own_pile", C * R),
            ("pile_size", D),
            ("hand_sizes", n * D),
            ("claim_size", MAX_CLAIM_SIZE),
            ("claimant", n),
            ("phase", 3),
            ("free_lead", 1),
            ("revealed", C * R),
            ("challenger", n),
            ("challenged", n),
            ("challenge_lie", 1),
            ("known_cards", (n - 1) * C * R),
            ("played_since", (n - 1) * PLAYED_SINCE_LEVELS),
        ]
        self.obs_block_names: List[str] = [name for name, _ in block_sizes]
        self.obs_blocks: Dict[str, slice] = {}
        start = 0
        for name, size in block_sizes:
            self.obs_blocks[name] = slice(start, start + size)
            start += size
        self.obs_dim = start

        self._initialised = False

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, hands: Counts, pile: Counts, start_player: int) -> None:
        hands = np.array(hands, dtype=np.int64)
        pile = np.array(pile, dtype=np.int64)
        n, R, C = self.num_agents, self.num_ranks, self.cards_per_rank
        assert hands.shape == (n, R)
        assert pile.shape == (R,)
        assert np.all(hands >= 0) and np.all(pile >= 0)
        # Every card of the deck is in exactly one place.
        assert np.all(hands.sum(axis=0) + pile == C), "deal does not partition the deck"
        assert 0 <= start_player < n

        # --- cards
        self.hands = hands  # hands[p, r]: cards of absolute rank r held by player p
        self.pile = pile  # pile[r]: cards of absolute rank r lying in the pile (hidden)
        # pile_own[p, r]: cards of rank r in the pile that player p put there.
        # The leftover cards of the deal belong to nobody. (A12)
        self.pile_own = np.zeros((n, R), dtype=np.int64)
        # pile_claims[r]: cards claimed as rank r since the pile was last picked up (public).
        self.pile_claims = np.zeros(R, dtype=np.int64)

        # --- what a player knows of an opponent's hand
        # known_cards[i, j, r]: cards of rank r that i has seen enter j's hand
        # and has not seen leave it. known_cards[i, i] stays 0.
        self.known_cards = np.zeros((n, n, R), dtype=np.int64)
        # played_since[i, j]: cards j has put down unseen since.
        self.played_since = np.zeros((n, n), dtype=np.int64)

        # --- the claim being made
        self.player = int(start_player)  # player to act
        self.phase = PHASE_NAME_RANK  # the first claim of the game is a free lead
        self.free_lead = True
        self.current_rank: Optional[int] = None  # reference rank; None before the first claim
        self.claimant = int(start_player)  # player making the current claim
        self.claim_size = 0  # cards put down so far for the current claim
        self.claim_cards = np.zeros(R, dtype=np.int64)  # those cards, by absolute rank

        # --- the most recent challenge (public)
        self.has_challenge = False  # False before the first challenge of the game
        self.last_revealed = np.zeros(R, dtype=np.int64)  # cards turned over
        self.last_challenger: Optional[int] = None
        self.last_challenged: Optional[int] = None
        self.last_challenge_lie = False

        # --- end of the game
        self.num_steps = 0
        self.done = False
        self.absorbing = False
        self.step_limit = False
        self.winner: Optional[int] = None
        self._initialised = True

    # ------------------------------------------------------- rank/seat helpers

    def _offset_to_rank(self, offset: int) -> int:
        """Absolute rank of a rank offset. Before the first claim offsets are absolute ranks."""
        if self.current_rank is None:
            return offset
        return (self.current_rank + offset) % self.num_ranks

    def _rotate_ranks(self, counts_by_abs_rank: np.ndarray) -> np.ndarray:
        """Return counts indexed by rank offset: out[o] = counts[abs rank of offset o]."""
        return np.array(
            [counts_by_abs_rank[self._offset_to_rank(o)] for o in range(self.num_ranks)],
            dtype=np.int64,
        )

    def _next_player(self, p: int) -> int:
        return (p + 1) % self.num_agents

    def _relative_seat(self, observer: int, p: int) -> int:
        """Seat of p as seen by observer: the k-th player after observer has seat k."""
        return (p - observer) % self.num_agents

    # -------------------------------------------------------------- interface

    def current_player(self) -> int:
        return self.player

    def legal_actions(self) -> np.ndarray:
        legal = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return legal
        R = self.num_ranks
        p = self.player
        if self.phase == PHASE_NAME_RANK:
            # Free lead: any rank may be named. Otherwise (repeat_rank): the
            # previous claim's rank (offset 0) or the one above (offset 1).
            for o in range(R if self.free_lead else 2):
                legal[self.name_action_start + o] = True
        elif self.phase == PHASE_PLAY:
            # Put down a card of a rank held in the hand. (A13: an empty hand
            # here would leave no legal action; unreachable from a normal deal.)
            for o in range(R):
                if self.hands[p, self._offset_to_rank(o)] > 0:
                    legal[self.play_action_start + o] = True
            # Stopping needs at least one card down.
            if self.claim_size >= 1:
                legal[self.stop_action] = True
        elif self.phase == PHASE_CHALLENGE:
            legal[self.challenge_action] = True
            legal[self.pass_action] = True
        return legal

    def step(self, action: int) -> np.ndarray:
        assert self._initialised and not self.done, "step called on a finished game"
        action = int(action)
        assert self.legal_actions()[action], f"illegal action {action} in phase {self.phase}"

        if self.phase == PHASE_NAME_RANK:
            self._step_name_rank(action - self.name_action_start)
        elif self.phase == PHASE_PLAY:
            if action == self.stop_action:
                self._complete_claim()
            else:
                self._step_put_down(action - self.play_action_start)
        elif self.phase == PHASE_CHALLENGE:
            if action == self.challenge_action:
                self._resolve_challenge(challenger=self.player)
            else:
                self._step_pass()

        self.num_steps += 1

        # The game ends when a player goes out (absorbing). A game still going
        # at the step limit is cut off: done, not absorbing, no rewards. A
        # player who goes out on the last step has gone out.
        if self.winner is not None:
            self.done = True
            self.absorbing = True
        elif self.num_steps >= self.horizon:
            self.done = True
            self.step_limit = True

        # Rewards are paid only on the step a player goes out.
        if self.absorbing:
            return self._final_rewards()
        return np.zeros(self.num_agents, dtype=np.float64)

    def _final_rewards(self) -> np.ndarray:
        """Player i gets 1 - n * (cards in i's hand) / (cards in all hands).

        The hands are counted as they are at the end of the last step: the
        pile counts for nobody, and a pile picked up on that step is in the
        hand of the player who picked it up. (A9) Returned as float64. (A14)
        """
        n = self.num_agents
        cards_in_hands = int(self.hands.sum())
        # (A13) Unreachable from a normal deal: some hand always holds a card.
        assert cards_in_hands > 0, "no cards left in any hand"
        rewards = np.zeros(n, dtype=np.float64)
        for i in range(n):
            rewards[i] = 1.0 - n * int(self.hands[i].sum()) / cards_in_hands
        return rewards

    # ------------------------------------------------------------------ phases

    def _begin_claim(self, claimant: int, free_lead: bool) -> None:
        """Set up the next claim: phase 0 if the claimant names its rank (a
        free lead, or any claim with repeat_rank), phase 1 otherwise."""
        self.claimant = claimant
        self.player = claimant
        self.free_lead = free_lead
        self.claim_size = 0
        self.claim_cards = np.zeros(self.num_ranks, dtype=np.int64)
        self.phase = PHASE_NAME_RANK if free_lead or self.repeat_rank else PHASE_PLAY

    def _step_name_rank(self, offset: int) -> None:
        # Phase 0: the claimant names a rank (any on a free lead); it becomes
        # the claimed rank and so the reference rank.
        self.current_rank = self._offset_to_rank(offset)
        self.phase = PHASE_PLAY

    def _step_put_down(self, offset: int) -> None:
        # Phase 1: one card of the hand goes to the pile at once.
        p = self.claimant
        rank = self._offset_to_rank(offset)
        self.hands[p, rank] -= 1
        self.pile[rank] += 1
        self.pile_own[p, rank] += 1
        self.claim_cards[rank] += 1
        self.claim_size += 1
        # The claim is complete, without a stop, after the 4th card or after
        # the claimant's last card.
        if self.claim_size == MAX_CLAIM_SIZE or self.hands[p].sum() == 0:
            self._complete_claim()

    def _complete_claim(self) -> None:
        # The claim "claim_size cards of rank current_rank" is added to the
        # public record of claims, and the other players are asked in turn
        # order, starting after the claimant.
        self.pile_claims[self.current_rank] += self.claim_size
        self.phase = PHASE_CHALLENGE
        self.player = self._next_player(self.claimant)

    def _step_pass(self) -> None:
        # Phase 2, pass: ask the next player, unless everybody has now passed.
        nxt = self._next_player(self.player)
        if nxt != self.claimant:
            self.player = nxt
            return
        self._resolve_unchallenged()

    def _resolve_unchallenged(self) -> None:
        n = self.num_agents
        j = self.claimant

        # Bookkeeping: j's claim is not challenged, so its cards were put down
        # unseen. played_since[i, j] grows by the claim's size if
        # known_cards[i, j] is not empty. Not capped in the state. (A5)
        for i in range(n):
            if i != j and self.known_cards[i, j].sum() > 0:
                self.played_since[i, j] += self.claim_size

        # Going out: the claimant has no cards left and nobody challenged.
        if self.hands[j].sum() == 0:
            self.winner = j

        # The cards stay on the pile; the next player in turn order makes the
        # next claim, at the next rank up, or with repeat_rank at a rank it
        # names (the reference rank stays this claim's until then). (A8: also
        # set up on the last step.)
        if not self.repeat_rank:
            self.current_rank = (self.current_rank + 1) % self.num_ranks
        self._begin_claim(self._next_player(j), free_lead=False)

    def _resolve_challenge(self, challenger: int) -> None:
        n, R, C = self.num_agents, self.num_ranks, self.cards_per_rank
        j = self.claimant
        claimed_rank = self.current_rank

        # The claimed cards are turned over for everyone to see. The claim is
        # a lie unless they are all of the claimed rank.
        revealed = self.claim_cards.copy()
        is_lie = False
        for r in range(R):
            if r != claimed_rank and revealed[r] > 0:
                is_lie = True
        loser = j if is_lie else challenger  # takes the whole pile
        challenge_winner = challenger if is_lie else j  # makes the next claim

        # Public record of the most recent challenge.
        self.has_challenge = True
        self.last_revealed = revealed.copy()
        self.last_challenger = challenger
        self.last_challenged = j
        self.last_challenge_lie = is_lie

        # Bookkeeping 1: the cards turned over have been seen leaving j's
        # hand, so they are taken off known_cards[i, j] (not below 0, per rank),
        # for every other player i, the challenger included. (A10)
        for i in range(n):
            if i == j:
                continue
            for r in range(R):
                self.known_cards[i, j, r] = max(self.known_cards[i, j, r] - revealed[r], 0)

        # Bookkeeping 2: the loser picks up the pile. Every other player i has
        # seen enter the loser's hand: i's own cards in the pile and (unless i
        # made the challenged claim, whose cards are already among its own)
        # the cards turned over. Capped at C per rank, after the addition. (A10)
        for i in range(n):
            if i == loser:
                continue
            for r in range(R):
                seen = self.pile_own[i, r]
                if i != j:
                    seen += revealed[r]
                self.known_cards[i, loser, r] = min(self.known_cards[i, loser, r] + seen, C)

        # The loser takes the whole pile into their hand; the pile is empty.
        self.hands[loser] += self.pile
        self.pile = np.zeros(R, dtype=np.int64)
        self.pile_own = np.zeros((n, R), dtype=np.int64)
        self.pile_claims = np.zeros(R, dtype=np.int64)

        # Bookkeeping 3: played_since[i, k] is 0 whenever known_cards[i, k] is
        # empty. Checked on the state at the end of the step (A4); a pick-up
        # does not otherwise reset played_since (A3).
        for i in range(n):
            for k in range(n):
                if self.known_cards[i, k].sum() == 0:
                    self.played_since[i, k] = 0

        # Going out: the challenge failed and the claimant has no cards left.
        # A claimant caught lying has just picked up the pile, play goes on.
        if not is_lie and self.hands[j].sum() == 0:
            self.winner = j

        # The winner of the challenge makes the next claim, a free lead. The
        # reference rank stays the rank that was challenged until a rank is
        # named. (A8: also set up on the last step.)
        self._begin_claim(challenge_winner, free_lead=True)

    # ------------------------------------------------------------ observation

    def _rank_block(self, counts_by_abs_rank: np.ndarray, levels: int) -> np.ndarray:
        """Per rank thermometer, level-major: index l*R + o is 1 if the count at
        rank offset o is more than l. Rotated by the CURRENT reference rank. (A2)"""
        R = self.num_ranks
        rel = self._rotate_ranks(counts_by_abs_rank)
        block = np.zeros(levels * R, dtype=np.float32)
        for l in range(levels):
            for o in range(R):
                if rel[o] > l:
                    block[l * R + o] = 1.0
        return block

    @staticmethod
    def _thermometer(value: int, length: int) -> np.ndarray:
        """Index i is 1 if value is more than i."""
        block = np.zeros(length, dtype=np.float32)
        for i in range(length):
            if value > i:
                block[i] = 1.0
        return block

    @staticmethod
    def _one_hot(index: Optional[int], length: int) -> np.ndarray:
        block = np.zeros(length, dtype=np.float32)
        if index is not None:
            block[index] = 1.0
        return block

    @staticmethod
    def _flag(value: bool) -> np.ndarray:
        return np.array([1.0 if value else 0.0], dtype=np.float32)

    def observation(self) -> np.ndarray:
        n, R, C, D = self.num_agents, self.num_ranks, self.cards_per_rank, self.deck_size
        me = self.player
        zeros_by_rank = np.zeros(R, dtype=np.int64)

        parts: Dict[str, np.ndarray] = {}

        # hand: own cards in hand (cards already put down have left it)
        parts["hand"] = self._rank_block(self.hands[me], C)

        # claim_cards: cards put down so far for the claim being made (phase 1;
        # 0 otherwise, also for the challengers in phase 2). (A11)
        in_play = self.phase == PHASE_PLAY
        parts["claim_cards"] = self._rank_block(self.claim_cards if in_play else zeros_by_rank, C)

        # pile_claims: claimed cards on the pile since it was last picked up,
        # by claimed rank; C + 1 levels (top level: more than C).
        parts["pile_claims"] = self._rank_block(self.pile_claims, C + 1)

        # own_pile: own cards in the pile (those of the claim being made included)
        parts["own_pile"] = self._rank_block(self.pile_own[me], C)

        # pile_size
        parts["pile_size"] = self._thermometer(int(self.pile.sum()), D)

        # hand_sizes: one thermometer for each of seats 0..n-1
        sizes = [self._thermometer(int(self.hands[(me + k) % n].sum()), D) for k in range(n)]
        parts["hand_sizes"] = np.concatenate(sizes)

        # claim_size: cards put down so far (phase 1), the claim's size (phase 2); 0 in phase 0
        has_claim = self.phase in (PHASE_PLAY, PHASE_CHALLENGE)
        parts["claim_size"] = self._thermometer(self.claim_size if has_claim else 0, MAX_CLAIM_SIZE)

        # claimant: the claimant's seat in phase 2 (0 otherwise)
        in_challenge = self.phase == PHASE_CHALLENGE
        claimant_seat = self._relative_seat(me, self.claimant) if in_challenge else None
        parts["claimant"] = self._one_hot(claimant_seat, n)

        # phase: one-hot
        parts["phase"] = self._one_hot(self.phase, 3)

        # free_lead: the claim being made is a free lead; stays set through
        # phases 0, 1 and 2 of that claim. (A1)
        parts["free_lead"] = self._flag(self.free_lead)

        # The most recent challenge; all 0 before the first challenge of the game.
        challenger_seat = None
        challenged_seat = None
        if self.has_challenge:
            challenger_seat = self._relative_seat(me, self.last_challenger)
            challenged_seat = self._relative_seat(me, self.last_challenged)
        parts["revealed"] = self._rank_block(self.last_revealed, C)
        parts["challenger"] = self._one_hot(challenger_seat, n)
        parts["challenged"] = self._one_hot(challenged_seat, n)
        parts["challenge_lie"] = self._flag(self.has_challenge and self.last_challenge_lie)

        # known_cards: known_cards[self, seat k] for k = 1..n-1, one rank block
        # of C levels per seat, seat after seat. (A6)
        known = [self._rank_block(self.known_cards[me, (me + k) % n], C) for k in range(1, n)]
        parts["known_cards"] = np.concatenate(known)

        # played_since: thermometer of played_since[self, seat k] for k = 1..n-1
        played = [
            self._thermometer(int(self.played_since[me, (me + k) % n]), PLAYED_SINCE_LEVELS)
            for k in range(1, n)
        ]
        parts["played_since"] = np.concatenate(played)

        for name in self.obs_block_names:
            block = self.obs_blocks[name]
            assert parts[name].shape == (block.stop - block.start,), name
        obs = np.concatenate([parts[name] for name in self.obs_block_names]).astype(np.float32)
        assert obs.shape == (self.obs_dim,)
        return obs

    # ------------------------------------------------------------- utilities

    def total_cards(self) -> int:
        """Cards in hands plus pile (cards put down for a claim are in the pile)."""
        return int(self.hands.sum() + self.pile.sum())
