"""Independent, plain-Python reference implementation of the Bluff environment.

Written only from rules.md and spec.md in this folder, for differential testing.
It favours readability over speed: every rule is one obvious block of code.
Interpretations of under-specified points are listed in AMBIGUITIES.md and
marked "(A<n>)" in the comments below.

All internal state is kept in ABSOLUTE ranks and ABSOLUTE seats. Relative rank
offsets and relative seats appear only at the interface (actions and the
observation).
"""

import numpy as np

PHASE_CLAIM_SIZE = 0
PHASE_PLAY = 1
PHASE_CHALLENGE = 2
PHASE_NAME_RANK = 3

MAX_CLAIM_SIZE = 4
CHALLENGE = 0
PASS = 1


class BluffReference:
    def __init__(self, num_agents=3, num_decks=1, num_ranks=13, num_suits=4, horizon=100):
        self.num_agents = num_agents
        self.num_decks = num_decks
        self.num_ranks = num_ranks
        self.num_suits = num_suits
        self.horizon = horizon

        self.cards_per_rank = num_suits * num_decks  # C
        self.deck_size = num_ranks * self.cards_per_rank  # D

        n, R, C, D = num_agents, num_ranks, self.cards_per_rank, self.deck_size
        self.obs_dim = 4 * C * R + (n + 1) * D + 2 * n + 10
        # Actions: rank offsets (phases 1 and 3), claim sizes (phase 0), challenge/pass (phase 2). (A1)
        self.action_dim = max(R, MAX_CLAIM_SIZE, 2)

        self._initialised = False

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, hands, pile, start_player):
        hands = np.array(hands, dtype=np.int64)
        pile = np.array(pile, dtype=np.int64)
        n, R, C = self.num_agents, self.num_ranks, self.cards_per_rank
        assert hands.shape == (n, R)
        assert pile.shape == (R,)
        assert np.all(hands >= 0) and np.all(pile >= 0)
        # Every card of the deck is in exactly one place.
        assert np.all(hands.sum(axis=0) + pile == C), "deal does not partition the deck"
        assert 0 <= start_player < n

        self.hands = hands  # hands[p, r]: cards of absolute rank r held by player p
        self.pile = pile  # pile[r]: cards of absolute rank r lying in the pile (hidden)
        self.pile_claims = np.zeros(R, dtype=np.int64)  # claimed counts since last pickup (public)

        self.player = int(start_player)  # player to act
        self.phase = PHASE_NAME_RANK  # first claim of the game is a free lead
        self.free_lead = True
        self.current_rank = None  # reference rank; None before the first claim

        self.claimant = None
        self.claim_size = 0
        self.picked = np.zeros(R, dtype=np.int64)  # cards picked so far in phase 1 (absolute ranks)
        self.claimed_cards = np.zeros(R, dtype=np.int64)  # cards of the claim now on the pile

        self.last_revealed = np.zeros(R, dtype=np.int64)  # cards turned over at the last challenge
        self.last_picker = None  # player who picked up the pile at the last challenge
        self.last_caught_lie = False

        self.num_steps = 0
        self.done = False
        self.absorbing = False
        self.truncated = False
        self.winner = None
        self._initialised = True

    # ------------------------------------------------------- rank/seat helpers

    def _offset_to_rank(self, offset):
        if self.current_rank is None:
            return offset
        return (self.current_rank + offset) % self.num_ranks

    def _rotate_ranks(self, counts_by_abs_rank):
        """Return counts indexed by rank offset: out[o] = counts[abs rank of offset o]."""
        return np.array(
            [counts_by_abs_rank[self._offset_to_rank(o)] for o in range(self.num_ranks)],
            dtype=np.int64,
        )

    def _next_player(self, p):
        return (p + 1) % self.num_agents

    def _relative_seat(self, observer, p):
        return (p - observer) % self.num_agents

    # -------------------------------------------------------------- interface

    def current_player(self):
        return self.player

    def legal_actions(self):
        legal = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return legal
        p = self.player
        if self.phase == PHASE_NAME_RANK:
            legal[: self.num_ranks] = True
        elif self.phase == PHASE_CLAIM_SIZE:
            hand_size = int(self.hands[p].sum())
            for a in range(MAX_CLAIM_SIZE):
                if a + 1 <= hand_size:
                    legal[a] = True
        elif self.phase == PHASE_PLAY:
            remaining = self.hands[p] - self.picked
            for o in range(self.num_ranks):
                if remaining[self._offset_to_rank(o)] > 0:
                    legal[o] = True
        elif self.phase == PHASE_CHALLENGE:
            legal[CHALLENGE] = True
            legal[PASS] = True
        return legal

    def step(self, action):
        assert self._initialised and not self.done, "step called on a finished game"
        action = int(action)
        assert self.legal_actions()[action], f"illegal action {action} in phase {self.phase}"
        rewards = np.zeros(self.num_agents, dtype=np.float64)

        if self.phase == PHASE_NAME_RANK:
            self._step_name_rank(action)
        elif self.phase == PHASE_CLAIM_SIZE:
            self._step_claim_size(action)
        elif self.phase == PHASE_PLAY:
            self._step_play(action)
        elif self.phase == PHASE_CHALLENGE:
            self._step_challenge(action)

        self.num_steps += 1

        if self.winner is not None:
            # A win on the horizon step still counts as a win. (A9)
            self.done = True
            self.absorbing = True
            rewards[:] = -1.0 / (self.num_agents - 1)
            rewards[self.winner] = 1.0
        elif self.num_steps >= self.horizon:
            self.done = True
            self.truncated = True
        return rewards

    # ------------------------------------------------------------------ phases

    def _step_name_rank(self, offset):
        # Free lead: the claimant names any rank; it becomes the reference rank.
        self.current_rank = self._offset_to_rank(offset)
        self.phase = PHASE_CLAIM_SIZE

    def _step_claim_size(self, action):
        self.claimant = self.player
        self.claim_size = action + 1
        self.picked = np.zeros(self.num_ranks, dtype=np.int64)
        self.phase = PHASE_PLAY

    def _step_play(self, offset):
        self.picked[self._offset_to_rank(offset)] += 1
        if self.picked.sum() < self.claim_size:
            return
        # Last pick: the cards leave the hand together and go face down on the pile.
        self.hands[self.claimant] -= self.picked
        self.pile += self.picked
        self.claimed_cards = self.picked
        self.picked = np.zeros(self.num_ranks, dtype=np.int64)
        self.pile_claims[self.current_rank] += self.claim_size
        self.phase = PHASE_CHALLENGE
        self.player = self._next_player(self.claimant)

    def _step_challenge(self, action):
        if action == CHALLENGE:
            self._resolve_challenge(challenger=self.player)
            return
        # Pass: ask the next player, unless everybody has now passed.
        nxt = self._next_player(self.player)
        if nxt != self.claimant:
            self.player = nxt
            return
        # Nobody challenged: the claim stands.
        if self.hands[self.claimant].sum() == 0:
            self.winner = self.claimant
            return
        self.current_rank = (self.current_rank + 1) % self.num_ranks
        self.free_lead = False
        self.phase = PHASE_CLAIM_SIZE
        self.player = self._next_player(self.claimant)
        self._clear_claim()

    def _resolve_challenge(self, challenger):
        claimed_rank = self.current_rank
        is_lie = bool(self.claimed_cards.sum() != self.claimed_cards[claimed_rank])
        loser = self.claimant if is_lie else challenger
        winner_of_challenge = challenger if is_lie else self.claimant

        self.last_revealed = self.claimed_cards.copy()
        self.last_picker = loser
        self.last_caught_lie = is_lie

        # The loser takes the whole pile into their hand.
        self.hands[loser] += self.pile
        self.pile = np.zeros(self.num_ranks, dtype=np.int64)
        self.pile_claims = np.zeros(self.num_ranks, dtype=np.int64)

        # A truthful claimant with no cards left wins.
        if not is_lie and self.hands[self.claimant].sum() == 0:
            self.winner = self.claimant
            return

        # The winner of the challenge makes a free lead; the reference rank
        # stays the challenged rank.
        self.free_lead = True
        self.phase = PHASE_NAME_RANK
        self.player = winner_of_challenge
        self._clear_claim()

    def _clear_claim(self):
        self.claimant = None
        self.claim_size = 0
        self.claimed_cards = np.zeros(self.num_ranks, dtype=np.int64)

    # ------------------------------------------------------------ observation

    def _rank_thermometer(self, counts_by_abs_rank):
        """C*R block, suit-major: index s*R + o is 1 if more than s cards of rank offset o."""
        R, C = self.num_ranks, self.cards_per_rank
        rel = self._rotate_ranks(counts_by_abs_rank)
        block = np.zeros(C * R, dtype=np.float32)
        for s in range(C):
            for o in range(R):
                if rel[o] > s:
                    block[s * R + o] = 1.0
        return block

    @staticmethod
    def _thermometer(value, length):
        block = np.zeros(length, dtype=np.float32)
        block[: min(int(value), length)] = 1.0
        return block

    @staticmethod
    def _one_hot(index, length):
        block = np.zeros(length, dtype=np.float32)
        if index is not None:
            block[index] = 1.0
        return block

    def observation(self):
        n, C, D = self.num_agents, self.cards_per_rank, self.deck_size
        me = self.player
        in_play = self.phase == PHASE_PLAY
        picked = self.picked if in_play else np.zeros(self.num_ranks, dtype=np.int64)

        parts = []
        # own hand, not counting the cards picked so far
        parts.append(self._rank_thermometer(self.hands[me] - picked))
        # cards picked so far in phase 1
        parts.append(self._rank_thermometer(picked))
        # claims on the pile since it was last picked up, capped at C per rank
        parts.append(self._rank_thermometer(np.minimum(self.pile_claims, C)))
        # pile size
        parts.append(self._thermometer(self.pile.sum(), D))
        # hand sizes by relative seat (actual hand, so it includes picked cards in phase 1)
        for k in range(n):
            parts.append(self._thermometer(self.hands[(me + k) % n].sum(), D))
        # claim size in phases 1 and 2
        has_claim = self.phase in (PHASE_PLAY, PHASE_CHALLENGE)
        parts.append(self._thermometer(self.claim_size if has_claim else 0, MAX_CLAIM_SIZE))
        # claimant's relative seat in phase 2
        claimant_seat = (
            self._relative_seat(me, self.claimant) if self.phase == PHASE_CHALLENGE else None
        )
        parts.append(self._one_hot(claimant_seat, n))
        # phase one-hot
        parts.append(self._one_hot(self.phase, 4))
        # the claim being made is a free lead (A5)
        parts.append(np.array([1.0 if self.free_lead else 0.0], dtype=np.float32))
        # cards turned over at the most recent challenge, rotated by the CURRENT reference rank (A6)
        parts.append(self._rank_thermometer(self.last_revealed))
        # relative seat of the player who picked up the pile at the most recent challenge
        picker_seat = None if self.last_picker is None else self._relative_seat(me, self.last_picker)
        parts.append(self._one_hot(picker_seat, n))
        # the most recent challenge caught a lie
        parts.append(np.array([1.0 if self.last_caught_lie else 0.0], dtype=np.float32))

        obs = np.concatenate(parts).astype(np.float32)
        assert obs.shape == (self.obs_dim,)
        return obs

    # ------------------------------------------------------------- utilities

    def total_cards(self):
        """Cards in hands plus pile (picked cards are still in the hand)."""
        return int(self.hands.sum() + self.pile.sum())
