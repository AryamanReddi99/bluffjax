"""
Bluff environment (AEC).

This code models the card game Bluff, also known as Cheat or I Doubt It:
https://en.wikipedia.org/wiki/Cheat_(game).

Rules
-----
num_decks decks of num_ranks x num_suits cards are dealt evenly; the
deck_size % num_agents cards left over start face down in the pile. A random
player leads. A claim is "k cards of rank r" (k from 1 to 4): the claimant
puts k cards from their hand face down on the pile, of any ranks (they may
lie about the rank, never about the number). On a free lead (the first claim
of the game and the first claim after every challenge) the claimant names any
rank. Otherwise the rank is one above the previous claim's (cyclically);
with repeat_rank=True the claimant chooses between the previous claim's rank
and the one above it.

After a claim the other players are asked in turn order, starting after the
claimant, whether to challenge it. The first to challenge turns the claimed
cards over: if the claim was a lie the claimant picks up the whole pile,
otherwise the challenger does, and the winner of the challenge makes the next
claim (a free lead). If nobody challenges, the next player in turn order makes
the next claim. A player goes out when they have no cards left once their
claim has been resolved, i.e. it was not challenged or the challenge failed; a
player caught lying on their last cards picks up the pile and play goes on.
The game ends when a player goes out. A game still going after `horizon`
steps is cut off there (`done` without `absorbing`): it has no outcome and
pays nothing.

Steps
-----
Every step is one action of the player to act (`current_player_idx`). A claim
takes several steps of the same player, then one step per challenger:
    phase 0 (NAME_RANK): name the claimed rank. Free leads only; with
             repeat_rank=True every claim starts here, and a claim that is
             not a free lead names offset 0 (the previous claim's rank) or
             offset 1 (the rank above)
    phase 1 (PLAY): put one card on the pile, or stop. Every card goes to
             the pile at once. Stopping needs at least one card down; the
             claim is complete, without a stop, after the 4th card or the
             claimant's last card. Its size is the number of cards put down.
    phase 2 (CHALLENGE): one step per other player in turn order (challenge
             or pass) until someone challenges or everyone has passed

Actions (R = num_ranks; 2R + 3 in all, each decision has its own indices):
    [0, R)      name the rank at offset a              (phase 0)
    [R, 2R)     put down a card of rank offset a - R   (phase 1; a rank held)
    2R          stop                                   (phase 1)
    2R + 1      challenge                              (phase 2)
    2R + 2      pass                                   (phase 2)

Ranks are relative: rank-indexed actions and observation blocks are rotated so
that offset 0 is the reference rank `current_rank` (absolute rank =
(current_rank + offset) % num_ranks). Before the first claim of the game there
is no reference rank and offsets are absolute ranks. The reference rank is the
claimed rank in phases 1 and 2 (required, or the one just named), and in
phase 0 the rank of the previous claim (on a free lead after a challenge, the
rank that was challenged). So in phase 1 action R puts down a card of the
claimed rank.

Rewards: zero-sum and paid only on the step a player goes out. Player i gets
    1 - num_agents * (cards in i's hand) / (cards in all hands),
so a player who goes out gets +1, a player holding an equal share of the
cards left in hands 0, and the others split the rest by the cards they
hold (two losers with equal hands get -1/2 each with three players). The
cards in the pile count for nobody.

What a player knows of an opponent's hand
-----------------------------------------
For every ordered pair (observer i, other player j) the state keeps
known_cards[i, j], by rank: the cards i has seen enter j's hand and has not
seen leave it, and played_since[i, j], the cards j has put down unseen since.
    j picks up the pile (lost a challenge): known_cards[i, j] grows by i's own
        cards in the pile, and (unless i made the challenged claim, whose
        cards are already among its own) by the cards turned over.
    j's claim is challenged: the cards turned over have been seen leaving j's
        hand, so they are first taken off known_cards[i, j] (not below 0, per
        rank). If j lied they come back with the pile (the rule above).
    j's claim is not challenged: played_since[i, j] grows by the claim's size
        if known_cards[i, j] is not empty.
    known_cards is capped at C per rank; played_since[i, j] is 0 whenever
    known_cards[i, j] is empty.
known_cards is a record of events, not a guarantee: cards put down unseen may
be among them (played_since says how many could be).

Observation (float32 of 0s and 1s, for the player to act; seats are relative
to that player: seat k is the k-th player after them in turn order, seat 0 is
themselves; R = num_ranks, C = num_suits * num_decks cards per rank,
D = deck_size, n = num_agents). A rank block of L levels is a per rank
thermometer, level-major: index l * R + r is 1 if the count at rank offset r
is more than l. `obs_blocks` maps each name below to its slice.
    hand          C levels   own cards in hand
    claim_cards   C levels   cards put down so far for the claim being made
                             (phase 1; 0 otherwise)
    pile_claims   C+1 levels claimed cards on the pile since it was last
                             picked up, by claimed rank (the top level: more
                             than C, so some claim of that rank was a lie).
                             The claim being made is added when complete.
    own_pile      C levels   own cards in the pile (those of the claim being
                             made included)
    pile_size     D          thermometer: index i is 1 if more than i cards
    hand_sizes    n * D      thermometer for each of seats 0..n-1
    claim_size    4          thermometer: cards put down so far (phase 1),
                             the claim's size (phase 2); 0 in phase 0
    claimant      n          claimant's seat in phase 2 (one-hot; 0 otherwise)
    phase         3          one-hot
    free_lead     1          the claim being made is a free lead
    revealed      C levels   cards turned over at the most recent challenge
    challenger    n          seat of the most recent challenger (one-hot)
    challenged    n          seat whose claim it challenged (one-hot)
    challenge_lie 1          the most recent challenge caught a lie (the
                             challenged seat picked up the pile; otherwise the
                             challenger did)
    known_cards   (n-1) * C levels  known_cards[self, seat k], k = 1..n-1
    played_since  (n-1) * 8  thermometer of played_since[self, seat k] each
    revealed, challenger, challenged and challenge_lie are 0 before the first
    challenge of the game.
Everything except hand, claim_cards, own_pile, known_cards and played_since
is public. Pile contents and other hands are hidden.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray
from bluffjax.environments.env import AECEnv
from bluffjax.environments.spaces import Discrete

# phases
NAME_RANK = 0  # free lead: name the claimed rank
PLAY = 1  # put cards down one at a time, or stop
CHALLENGE = 2  # other players challenge or pass
NUM_PHASES = 3

MAX_CLAIM = 4  # most cards in one claim
PLAYED_SINCE_CAP = 8  # length of the played_since thermometers


@struct.dataclass
class BluffState:
    pile_hand: FloatArray  # (R,) cards in the pile by rank
    pile_own: FloatArray  # (n, R) each player's own cards in the pile by rank
    pile_claims: FloatArray  # (R,) claimed cards in the pile by rank
    pile_size: IntArray
    agent_hands: FloatArray  # (n, R) cards by rank
    agent_hand_sizes: IntArray  # (n,)
    phase: IntArray  # NAME_RANK, PLAY or CHALLENGE
    current_player_idx: IntArray
    start_player_idx: IntArray  # first player of the game
    challenge_target_idx: IntArray  # claimant (in phases 0, 1: the player to act)
    claim_size: IntArray  # cards put down for the claim (so far, in phase 1)
    claim_rank: IntArray
    claim_hand: FloatArray  # (R,) the claim's cards by rank (so far, in phase 1)
    has_current_rank: BoolArray  # False until the first rank is named
    current_rank: IntArray  # reference rank of the relative rank offsets
    free_lead: BoolArray  # the claim being made is a free lead
    challenge_status: IntArray  # last resolution: 0 claim true, 1 lie caught, 2 not challenged, 3 claim in progress
    challenge_hand: FloatArray  # (R,) cards turned over at the most recent challenge
    challenger_idx: IntArray  # the most recent challenger (-1: none yet)
    challenged_idx: IntArray  # the player it challenged (-1: none yet)
    challenge_lie: BoolArray  # the most recent challenge caught a lie
    known_cards: FloatArray  # (n, n, R) [i, j]: cards i saw enter j's hand
    played_since: IntArray  # (n, n) [i, j]: cards j put down unseen since
    absorbing: BoolArray  # (n,) a player went out
    done: bool  # a player went out, or the game was cut off at the step limit
    game_winner: BoolArray  # (n,) one-hot of the player who went out on the step the game ends, else 0
    timestep: int


class Bluff(AECEnv):
    def __init__(
        self,
        num_agents: int = 3,
        num_decks: int = 1,
        num_ranks: int = 13,
        num_suits: int = 4,
        horizon: int = 100,
        repeat_rank: bool = False,
    ) -> None:
        super().__init__(num_agents=num_agents, horizon=horizon)
        self.repeat_rank = repeat_rank
        if num_agents < 2:
            raise ValueError(f"Bluff needs at least 2 players, got {num_agents}")
        self.num_ranks = num_ranks
        self.num_suits = num_suits
        self.cards_per_rank = num_suits * num_decks
        self.deck_size = num_suits * num_decks * num_ranks
        self.cards_per_deck = num_suits * num_ranks
        if self.deck_size < num_agents:
            raise ValueError("Bluff needs at least one card per player")
        # name a rank [0, R), put down a card [R, 2R), stop, challenge, pass
        self.play_action_start = num_ranks
        self.stop_action = 2 * num_ranks
        self.challenge_action = 2 * num_ranks + 1
        self.pass_action = 2 * num_ranks + 2
        self.action_dim = 2 * num_ranks + 3
        rank_block = self.cards_per_rank * num_ranks
        sizes = {
            "hand": rank_block,
            "claim_cards": rank_block,
            "pile_claims": rank_block + num_ranks,
            "own_pile": rank_block,
            "pile_size": self.deck_size,
            "hand_sizes": num_agents * self.deck_size,
            "claim_size": MAX_CLAIM,
            "claimant": num_agents,
            "phase": NUM_PHASES,
            "free_lead": 1,
            "revealed": rank_block,
            "challenger": num_agents,
            "challenged": num_agents,
            "challenge_lie": 1,
            "known_cards": (num_agents - 1) * rank_block,
            "played_since": (num_agents - 1) * PLAYED_SINCE_CAP,
        }
        self.obs_blocks: dict[str, slice] = {}
        start = 0
        for name, size in sizes.items():
            self.obs_blocks[name] = slice(start, start + size)
            start += size
        self.obs_dim = start

    @partial(jax.jit, static_argnums=(0,))
    def _empty_hand(self) -> FloatArray:
        return jnp.zeros((self.num_ranks,), dtype=jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def _encode_size_thermo(self, x: IntArray) -> FloatArray:
        return (jnp.arange(self.deck_size) < x).astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def _card_ints_to_hand(self, cards: IntArray) -> FloatArray:
        ranks = cards % self.cards_per_deck // self.num_suits
        return jnp.bincount(ranks, length=self.num_ranks).astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def _reference_rank(self, state: BluffState) -> IntArray:
        return jnp.where(state.has_current_rank, state.current_rank, 0)

    @partial(jax.jit, static_argnums=(0,))
    def _to_offsets(self, counts: FloatArray, state: BluffState) -> FloatArray:
        """Rank-indexed vector -> offset-indexed (offset 0 = reference rank)."""
        return jnp.roll(counts, -self._reference_rank(state), axis=0)

    @partial(jax.jit, static_argnums=(0,))
    def _offset_to_rank(self, state: BluffState, offset: IntArray) -> IntArray:
        return (self._reference_rank(state) + offset) % self.num_ranks

    @partial(jax.jit, static_argnums=(0, 3))
    def _encode_ranks(
        self, counts: FloatArray, state: BluffState, levels: int
    ) -> FloatArray:
        """Rank block of `levels` levels: [level 0: R ranks, level 1: R ranks, ...]."""
        level_ids = jnp.arange(levels)[:, None]
        offsets = self._to_offsets(counts, state)
        return (level_ids < offsets[None, :]).astype(jnp.float32).reshape(-1)

    @partial(jax.jit, static_argnums=(0,))
    def _seat_one_hot(self, idx: IntArray, player_idx: IntArray) -> FloatArray:
        """One-hot of idx's seat relative to player_idx; zeros if idx < 0."""
        seat = (idx - player_idx) % self.num_agents
        return jax.nn.one_hot(seat, self.num_agents) * (idx >= 0)

    @partial(jax.jit, static_argnums=(0,))
    def _next_player(self, idx: IntArray) -> IntArray:
        return (idx + 1) % self.num_agents

    @partial(jax.jit, static_argnums=(0,))
    def obs_from_state(self, state: BluffState) -> FloatArray:
        player_idx = state.current_player_idx
        C = self.cards_per_rank
        in_play = state.phase == PLAY
        in_challenge = state.phase == CHALLENGE
        claim_cards = jnp.where(in_play, state.claim_hand, 0.0)
        hand_sizes = jnp.roll(state.agent_hand_sizes, -player_idx)
        claim_size_obs = (jnp.arange(MAX_CLAIM) < state.claim_size) & (
            in_play | in_challenge
        )
        claimant_obs = self._seat_one_hot(
            state.challenge_target_idx, player_idx
        ) * in_challenge
        # seats 1..n-1
        known = jnp.roll(state.known_cards[player_idx], -player_idx, axis=0)[1:]
        played = jnp.roll(state.played_since[player_idx], -player_idx)[1:]
        played_obs = jnp.arange(PLAYED_SINCE_CAP)[None, :] < played[:, None]
        return jnp.concatenate(
            [
                self._encode_ranks(state.agent_hands[player_idx], state, C),
                self._encode_ranks(claim_cards, state, C),
                self._encode_ranks(state.pile_claims, state, C + 1),
                self._encode_ranks(state.pile_own[player_idx], state, C),
                self._encode_size_thermo(state.pile_size),
                jax.vmap(self._encode_size_thermo)(hand_sizes).reshape(-1),
                claim_size_obs.astype(jnp.float32),
                claimant_obs,
                jax.nn.one_hot(state.phase, NUM_PHASES, dtype=jnp.float32),
                state.free_lead.astype(jnp.float32)[None],
                self._encode_ranks(state.challenge_hand, state, C),
                self._seat_one_hot(state.challenger_idx, player_idx),
                self._seat_one_hot(state.challenged_idx, player_idx),
                state.challenge_lie.astype(jnp.float32)[None],
                jax.vmap(lambda counts: self._encode_ranks(counts, state, C))(
                    known
                ).reshape(-1),
                played_obs.astype(jnp.float32).reshape(-1),
            ],
            axis=0,
        ).astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: BluffState) -> BoolArray:
        action_ids = jnp.arange(self.action_dim)

        def name_rank_mask() -> BoolArray:
            # a free lead names any rank; otherwise (repeat_rank) the previous
            # claim's rank or the one above
            return (action_ids < self.num_ranks) & (state.free_lead | (action_ids < 2))

        def play_mask() -> BoolArray:
            offsets = action_ids - self.play_action_start
            ranks = self._offset_to_rank(state, offsets)
            held = state.agent_hands[state.current_player_idx, ranks] > 0
            is_card = (offsets >= 0) & (offsets < self.num_ranks)
            stop = (action_ids == self.stop_action) & (state.claim_size >= 1)
            return (is_card & held) | stop

        def challenge_mask() -> BoolArray:
            return (action_ids == self.challenge_action) | (
                action_ids == self.pass_action
            )

        phase_masks = [name_rank_mask, play_mask, challenge_mask]
        return lax.cond(
            state.done,
            lambda: jnp.zeros((self.action_dim,), dtype=bool),
            lambda: lax.switch(state.phase, phase_masks),
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: PRNGKeyArray) -> tuple[BluffState, FloatArray]:
        rng_shuffle, rng_player = jax.random.split(rng)
        shuffled_deck = jax.random.permutation(rng_shuffle, self.deck_size)
        cards_per_player = self.deck_size // self.num_agents
        used_cards = self.num_agents * cards_per_player

        distributed = shuffled_deck[:used_cards].reshape(
            self.num_agents, cards_per_player
        )
        agent_hands = jax.vmap(self._card_ints_to_hand)(distributed)
        agent_hand_sizes = agent_hands.sum(axis=1).astype(jnp.int32)

        pile_cards_int = shuffled_deck[used_cards:]
        pile_hand = self._card_ints_to_hand(pile_cards_int)
        pile_size = pile_hand.sum().astype(jnp.int32)

        start_player = jax.random.randint(
            rng_player, shape=(), minval=0, maxval=self.num_agents
        ).astype(jnp.int32)

        n, R = self.num_agents, self.num_ranks
        state = BluffState(
            pile_hand=pile_hand,
            pile_own=jnp.zeros((n, R), dtype=jnp.float32),
            pile_claims=self._empty_hand(),
            pile_size=pile_size,
            agent_hands=agent_hands,
            agent_hand_sizes=agent_hand_sizes,
            phase=jnp.array(NAME_RANK, dtype=jnp.int32),
            current_player_idx=start_player,
            start_player_idx=start_player,
            challenge_target_idx=start_player,
            claim_size=jnp.array(0, dtype=jnp.int32),
            claim_rank=jnp.array(0, dtype=jnp.int32),
            claim_hand=self._empty_hand(),
            has_current_rank=jnp.array(False),
            current_rank=jnp.array(0, dtype=jnp.int32),
            free_lead=jnp.array(True),
            challenge_status=jnp.array(3, dtype=jnp.int32),
            challenge_hand=self._empty_hand(),
            challenger_idx=jnp.array(-1, dtype=jnp.int32),
            challenged_idx=jnp.array(-1, dtype=jnp.int32),
            challenge_lie=jnp.array(False),
            known_cards=jnp.zeros((n, n, R), dtype=jnp.float32),
            played_since=jnp.zeros((n, n), dtype=jnp.int32),
            absorbing=jnp.zeros((self.num_agents,), dtype=bool),
            done=jnp.array(False),
            game_winner=jnp.zeros((self.num_agents,), dtype=bool),
            timestep=0,
        )
        obs = self.obs_from_state(state)
        return state, obs

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, rng: PRNGKeyArray, state: BluffState, action: IntArray
    ) -> tuple[BluffState, FloatArray, FloatArray, BoolArray, bool, dict[str, Any]]:
        action = jnp.asarray(action, dtype=jnp.int32)
        player = state.current_player_idx
        n = self.num_agents
        seats = jnp.arange(n)

        # Each phase returns (next state, whether the claim was resolved).

        # phase 0: name the claimed rank (free lead)
        def do_name_rank() -> tuple[BluffState, BoolArray]:
            rank = self._offset_to_rank(state, action)
            next_state = state.replace(
                phase=jnp.array(PLAY, dtype=jnp.int32),
                has_current_rank=jnp.array(True),
                current_rank=rank,
                claim_rank=rank,
            )
            return next_state, jnp.array(False)

        # phase 1: put one card of the hand on the pile, or stop; the claim
        # is complete on a stop, at MAX_CLAIM cards or with the last card
        def do_play() -> tuple[BluffState, BoolArray]:
            stop = action == self.stop_action
            rank = self._offset_to_rank(state, action - self.play_action_start)
            card = jnp.where(
                stop, 0.0, jax.nn.one_hot(rank, self.num_ranks, dtype=jnp.float32)
            )
            next_hands = state.agent_hands.at[player].add(-card)
            next_hand_sizes = next_hands.sum(axis=1).astype(jnp.int32)
            next_pile_hand = state.pile_hand + card
            claim_size = state.claim_size + (~stop).astype(jnp.int32)
            complete = (
                stop | (claim_size >= MAX_CLAIM) | (next_hand_sizes[player] == 0)
            )
            next_state = state.replace(
                agent_hands=next_hands,
                agent_hand_sizes=next_hand_sizes,
                pile_hand=next_pile_hand,
                pile_own=state.pile_own.at[player].add(card),
                pile_size=next_pile_hand.sum().astype(jnp.int32),
                pile_claims=state.pile_claims.at[state.claim_rank].add(
                    jnp.where(complete, claim_size, 0).astype(jnp.float32)
                ),
                claim_hand=state.claim_hand + card,
                claim_size=claim_size,
                challenge_target_idx=player,
                challenge_status=jnp.array(3, dtype=jnp.int32),
                phase=jnp.where(complete, CHALLENGE, PLAY).astype(jnp.int32),
                current_player_idx=jnp.where(
                    complete, self._next_player(player), player
                ),
            )
            return next_state, jnp.array(False)

        # phase 2: the other players challenge or pass in turn order
        def do_challenge() -> tuple[BluffState, BoolArray]:
            target = state.challenge_target_idx
            challenger = player

            def resolve_challenge() -> tuple[BluffState, BoolArray]:
                revealed = state.claim_hand
                claim_is_true = revealed[state.claim_rank] == state.claim_size
                loser = jnp.where(claim_is_true, challenger, target)
                winner = jnp.where(claim_is_true, target, challenger)
                next_hands = state.agent_hands.at[loser].add(state.pile_hand)

                # The cards turned over were seen leaving the claimant's
                # hand; every other player then sees its own cards in the
                # pile, and the cards turned over, go to the loser.
                known = state.known_cards.at[:, target].set(
                    jnp.maximum(state.known_cards[:, target] - revealed, 0.0)
                )
                seen = state.pile_own + revealed * (seats != target)[:, None]
                known = known.at[:, loser].add(seen * (seats != loser)[:, None])
                known = jnp.minimum(known, self.cards_per_rank)
                played_since = jnp.where(
                    known.sum(axis=-1) > 0, state.played_since, 0
                )

                next_state = state.replace(
                    agent_hands=next_hands,
                    agent_hand_sizes=next_hands.sum(axis=1).astype(jnp.int32),
                    pile_hand=self._empty_hand(),
                    pile_own=jnp.zeros_like(state.pile_own),
                    pile_claims=self._empty_hand(),
                    pile_size=jnp.array(0, dtype=jnp.int32),
                    phase=jnp.array(NAME_RANK, dtype=jnp.int32),
                    current_player_idx=winner,
                    challenge_target_idx=winner,
                    claim_hand=self._empty_hand(),
                    claim_size=jnp.array(0, dtype=jnp.int32),
                    challenge_status=jnp.where(claim_is_true, 0, 1).astype(jnp.int32),
                    challenge_hand=revealed,
                    challenger_idx=challenger,
                    challenged_idx=target,
                    challenge_lie=~claim_is_true,
                    known_cards=known,
                    played_since=played_since,
                    # offsets stay relative to the challenged rank until the
                    # winner names the next one
                    current_rank=state.claim_rank,
                    free_lead=jnp.array(True),
                )
                return next_state, jnp.array(True)

            def pass_challenge() -> tuple[BluffState, BoolArray]:
                next_challenger = self._next_player(challenger)

                def finish_no_challenge() -> tuple[BluffState, BoolArray]:
                    next_player = self._next_player(target)
                    # repeat_rank: the next claimant names this rank or the
                    # one above (offsets stay relative to this rank until then)
                    next_rank = (
                        state.claim_rank
                        if self.repeat_rank
                        else (state.claim_rank + 1) % self.num_ranks
                    )
                    next_phase = NAME_RANK if self.repeat_rank else PLAY
                    has_snapshot = state.known_cards[:, target].sum(axis=-1) > 0
                    next_state = state.replace(
                        phase=jnp.array(next_phase, dtype=jnp.int32),
                        current_player_idx=next_player,
                        challenge_target_idx=next_player,
                        claim_hand=self._empty_hand(),
                        claim_size=jnp.array(0, dtype=jnp.int32),
                        claim_rank=next_rank,
                        challenge_status=jnp.array(2, dtype=jnp.int32),
                        played_since=state.played_since.at[:, target].add(
                            state.claim_size * has_snapshot
                        ),
                        current_rank=next_rank,
                        free_lead=jnp.array(False),
                    )
                    return next_state, jnp.array(True)

                def continue_challenge() -> tuple[BluffState, BoolArray]:
                    next_state = state.replace(current_player_idx=next_challenger)
                    return next_state, jnp.array(False)

                return lax.cond(
                    next_challenger == target, finish_no_challenge, continue_challenge
                )

            return lax.cond(
                action == self.challenge_action, resolve_challenge, pass_challenge
            )

        next_state, claim_resolved = lax.switch(
            state.phase, [do_name_rank, do_play, do_challenge]
        )

        # A player goes out when a claim is resolved and the claimant has no
        # cards left (a claimant caught lying has picked up the pile).
        empty_hand = next_state.agent_hand_sizes == 0
        game_over = claim_resolved & empty_hand.any()
        game_winner = empty_hand & game_over
        next_timestep = state.timestep + 1
        step_limit = (~game_over) & (next_timestep >= self.horizon)
        done = game_over | step_limit

        hand_sizes = next_state.agent_hand_sizes.astype(jnp.float32)
        share = hand_sizes / jnp.maximum(hand_sizes.sum(), 1.0)
        reward = jnp.where(game_over, 1.0 - n * share, 0.0).astype(jnp.float32)
        absorbing = jnp.broadcast_to(game_over, (n,))

        next_state = next_state.replace(
            timestep=next_timestep,
            game_winner=game_winner,
            done=done,
            absorbing=absorbing,
        )
        obs = self.obs_from_state(next_state)
        info = {
            "phase": next_state.phase,
            "claim_size": next_state.claim_size,
            "claim_rank": next_state.claim_rank,
            "challenge_status": next_state.challenge_status,
            "game_winner": game_winner,
            "step_limit": step_limit,
            "timestep": next_timestep,
        }
        return next_state, obs, reward, absorbing, done, info

    def observation_space(self) -> Discrete:
        return Discrete(self.obs_dim)

    @property
    def num_actions(self) -> int:
        """The size of the action space, under the name the other envs use."""
        return self.action_dim

    def action_space(self) -> Discrete:
        return Discrete(self.action_dim)
