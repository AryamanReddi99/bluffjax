"""Bluff metrics (bluffjax-metrics.md).

A claim ("play") takes several steps of the claimant (bluffjax/environments/
bluff/bluff.py): naming the rank (phase NAME_RANK: on a free lead, and with
repeat_rank on every claim), then putting cards on the pile one at a time
until it stops, or has put down its 4th or its last card (PLAY), then one
step per other player in turn order, starting after the claimant, until one
of them challenges or all have passed (CHALLENGE). A play is counted once, on
the step that completes it. It is a lie when not all of its cards are of the
claimed rank (the env's own test: claim_hand[claim_rank] == claim_size is a
true claim). Everything is read from the state before the step, the action
and the step's info, so auto-reset next states don't matter. One flag is
carried from the first step of a claim to the step that completes it:
whether the claimant could make a true claim at all.

Rates, with the events counted and who they are credited to:
    lie_rate             lies / plays, credited to the claimant (on the step
                         that completes the play). n_plays.
    lie_success          lies that nobody challenges / lies whose challenge
                         round finished (everyone passed, or someone
                         challenged), credited to the liar, on the step that
                         resolves the claim. A claim whose challenge round is
                         cut off by the step limit has no outcome and is left
                         out. n_resolved_lies.
    challenge_precision  challenges of a lie / challenges, credited to the
                         challenger. n_challenges.
    challenge_recall     challenges of a lie / challenge decisions about a lie,
                         credited to the player deciding: a player had the
                         chance to challenge an opponent's lie when it was
                         asked (its CHALLENGE step); players after the first
                         challenger are never asked. Heads-up, this is the
                         share of the opponent's lies (with a finished
                         challenge round) that the player catches.
                         n_lie_decisions.
    final_play_lie_rate  lies / plays among the plays that empty the
                         claimant's hand (the claimant goes out unless the
                         play is caught), credited to the claimant. Compare
                         with lie_rate. n_final_plays.
    claim_size           cards per play, credited to the claimant. n_plays.
    claim_size_lie       cards per play among the lies. n_lies.
    claim_size_truth     cards per play among the true claims. n_plays -
                         n_lies.
    claim_size_k_share   plays of k cards / plays, k = 1..4.

Why a play is a lie (plays that are not free leads, "required" plays: the
claimant did not pick the rank freely), credited to the claimant:
    forced_lie_rate      required plays for which the claimant held no card
                         of a rank it could claim when the claim started (the
                         required rank; with repeat_rank, the previous
                         claim's rank and the one above) / required plays.
                         Such a play is always a lie. n_required_plays.
    voluntary_lie_rate   lies / plays among the required plays that are not
                         forced: the claimant could have made a true claim.
    padded_lie_share     among those voluntary lies, the share that contain
                         at least one card of the claimed rank (a true claim
                         padded with other cards; the rest contain none).

Which cards a lie is made of. An off-rank card is a card put down that is not
of the claimed rank; each is counted on the step that puts it down and
credited to the claimant. n_bluff_cards. Every rate has a _random twin: its
value for a rank drawn uniformly from the other ranks in the claimant's hand
at that step, which is how uniformly random legal play picks its cards, so
the rate differs from its twin only if the claimant cares which off-rank
card it puts down.
    bluff_offset         mean circular distance between the card's rank and
                         the claimed rank (1 = a neighbouring rank, at most
                         num_ranks // 2).
    bluff_rank_count     mean number of cards of the card's rank that the
                         claimant held when it started the claim (1 = a
                         single card, up to the cards per rank): whether
                         lies are made with ranks held few or many of.
    bluff_next_turn_rate share of the off-rank cards that are of the rank
                         num_agents above the claimed one: the rank the
                         claimant is asked for at its next turn if no claim
                         is challenged until then (with repeat_rank, the
                         highest rank it can be asked for).

Free leads, credited to the leader:
    free_lead_lie_rate   lies / plays among the free leads. n_free_plays.
    free_lead_held_rate  free leads that name a rank the leader holds / free
                         leads (counted on the naming step). n_free_leads.
    free_lead_top_rank_rate  free leads that name a rank the leader holds
                         most cards of (ties count) / free leads.

Challenges:
    challenge_rate       challenges / challenge decisions, credited to the
                         player deciding. n_decisions.
    challenge_rate_first the same for the first player asked (the one after
                         the claimant).
    challenge_rate_later the same for the players asked after it (they are
                         only asked when everyone before passed; NaN with two
                         players).
    provable_lie_challenge_rate  challenges / challenge decisions about a
                         claim the player deciding can see is false from its
                         own cards: the claim's size plus its own cards of the
                         claimed rank, in its hand and in the pile, exceed the
                         cards of a rank. n_provable_decisions.
    claim_challenged_rate  claims challenged / claims whose challenge round
                         finished, credited to the claimant. n_resolved_claims.
    final_play_challenged_rate  the same among the plays that empty the
                         claimant's hand. n_resolved_final_plays.
    pickup_size          cards in the pile picked up per challenge (the
                         claim's cards included), credited to the player who
                         picks it up.
    pickup_size_liar     the same for the challenges that catch a lie (the
                         claimant picks up).
    pickup_size_challenger  the same for the challenges of a true claim (the
                         challenger picks up).

How games end:
    out_on_lie_rate      games in which the player who goes out does so on a
                         lie nobody challenged / games in which a player goes
                         out, credited to that player. n_went_out.
    start_player_out_rate  games in which the player who made the first
                         claim goes out / games in which a player goes out
                         (1 / num_agents without a first-mover advantage).
    step_limit_rate      games cut off at the step limit / games that end or
                         are cut off, credited to the player who takes the
                         game's last step. n_games.
A rate with no events is NaN.
"""

import jax.numpy as jnp

from bluffjax.environments.bluff.bluff import (
    CHALLENGE,
    MAX_CLAIM,
    NAME_RANK,
    PLAY,
    BluffState,
)
from bluffjax.metrics.base import Counts, GameMetrics, credit, rate
from bluffjax.utils.typing import Array, BoolArray, FloatArray


class Metrics(GameMetrics):
    rate_names = (
        "lie_rate",
        "lie_success",
        "challenge_precision",
        "challenge_recall",
        "final_play_lie_rate",
        "claim_size",
        "claim_size_lie",
        "claim_size_truth",
        *(f"claim_size_{k}_share" for k in range(1, MAX_CLAIM + 1)),
        "forced_lie_rate",
        "voluntary_lie_rate",
        "padded_lie_share",
        "bluff_offset",
        "bluff_offset_random",
        "bluff_rank_count",
        "bluff_rank_count_random",
        "bluff_next_turn_rate",
        "bluff_next_turn_rate_random",
        "free_lead_lie_rate",
        "free_lead_held_rate",
        "free_lead_top_rank_rate",
        "challenge_rate",
        "challenge_rate_first",
        "challenge_rate_later",
        "provable_lie_challenge_rate",
        "claim_challenged_rate",
        "final_play_challenged_rate",
        "pickup_size",
        "pickup_size_liar",
        "pickup_size_challenger",
        "out_on_lie_rate",
        "start_player_out_rate",
        "step_limit_rate",
    )

    def init_carry(self) -> BoolArray:
        """Whether the claim being made is forced to be a lie."""
        return jnp.bool_(False)

    def step(
        self,
        carry: BoolArray,
        state: BluffState,
        action: Array,
        next_state: BluffState,
        reward: FloatArray,
        done: BoolArray,
        info: dict,
        probs: FloatArray | None = None,
    ) -> tuple[BoolArray, Counts]:
        n = self.num_agents
        action = jnp.asarray(action, jnp.int32)
        player = state.current_player_idx

        env = self.env
        num_ranks = env.num_ranks
        ranks = jnp.arange(num_ranks)
        hand = state.agent_hands[player]

        # The first step of a claim that is not a free lead: forced to be a
        # lie if the claimant holds no card of a rank it may claim.
        if env.repeat_rank:
            claim_start = (state.phase == NAME_RANK) & ~state.free_lead
            may_claim = (ranks == state.current_rank) | (
                ranks == (state.current_rank + 1) % num_ranks
            )
        else:
            claim_start = (
                (state.phase == PLAY) & (state.claim_size == 0) & ~state.free_lead
            )
            may_claim = ranks == state.claim_rank
        forced = jnp.where(claim_start, (hand * may_claim).sum() == 0, carry)

        # Naming the rank of a free lead.
        naming = (state.phase == NAME_RANK) & state.free_lead
        named = hand[env._offset_to_rank(state, action)]

        # The step that completes a play: a stop, or the card that is the
        # 4th of the claim or the last of the hand.
        stop = action == env.stop_action
        card_rank = env._offset_to_rank(state, action - env.play_action_start)
        claim_size = state.claim_size + ~stop
        claimed_cards = state.claim_hand[state.claim_rank] + (
            ~stop & (card_rank == state.claim_rank)
        )
        hand_left = state.agent_hand_sizes[player] - ~stop
        play = (state.phase == PLAY) & (
            stop | (claim_size >= MAX_CLAIM) | (hand_left == 0)
        )
        play_lie = play & (claimed_cards < claim_size)
        final = play & (hand_left == 0)
        required = play & ~state.free_lead
        free = play & state.free_lead

        # An off-rank card put down, and what a rank drawn uniformly from the
        # other ranks in the hand would be instead: its circular distance
        # from the claimed rank, the cards of that rank the claimant held at
        # the start of the claim (the hand plus the cards already down), and
        # whether it is the rank of the claimant's next turn.
        forward = (ranks - state.claim_rank) % num_ranks
        distance = jnp.minimum(forward, num_ranks - forward).astype(jnp.float32)
        start_hand = hand + state.claim_hand
        next_turn = (forward == n % num_ranks).astype(jnp.float32)
        off_ranks = ((ranks != state.claim_rank) & (hand > 0)).astype(jnp.float32)
        num_off_ranks = jnp.maximum(off_ranks.sum(), 1.0)
        bluff_card = (state.phase == PLAY) & ~stop & (card_rank != state.claim_rank)

        # A challenge decision about the pending claim (its cards are on the
        # pile and in claim_hand).
        asked = state.phase == CHALLENGE
        claimant = state.challenge_target_idx
        claim_lie = state.claim_hand[state.claim_rank] != state.claim_size
        challenges = asked & (action == env.challenge_action)
        last_pass = (
            asked & (action == env.pass_action) & ((player + 1) % n == claimant)
        )
        resolved = challenges | last_pass
        resolved_lie = resolved & claim_lie
        final_claim = state.agent_hand_sizes[claimant] == 0
        first_asked = asked & ((claimant + 1) % n == player)
        own_claimed_rank = hand[state.claim_rank] + state.pile_own[player, state.claim_rank]
        provable = asked & (state.claim_size + own_claimed_rank > env.cards_per_rank)
        caught = challenges & claim_lie
        failed = challenges & ~claim_lie

        # The player who goes out on this step, if any.
        went_out = info["game_winner"].astype(jnp.float32)

        counts = {
            "plays": credit(n, player, play),
            "lies": credit(n, player, play_lie),
            "final_plays": credit(n, player, final),
            "final_lies": credit(n, player, final & play_lie),
            "resolved_lies": credit(n, claimant, resolved_lie),
            "unchallenged_lies": credit(n, claimant, last_pass & claim_lie),
            "challenges": credit(n, player, challenges),
            "caught_lies": credit(n, player, caught),
            "lie_decisions": credit(n, player, asked & claim_lie),
            "claimed_cards": credit(n, player, play * claim_size),
            "lie_claimed_cards": credit(n, player, play_lie * claim_size),
            **{
                f"plays_of_{k}": credit(n, player, play & (claim_size == k))
                for k in range(1, MAX_CLAIM + 1)
            },
            "required_plays": credit(n, player, required),
            "required_lies": credit(n, player, required & play_lie),
            "forced_plays": credit(n, player, required & forced),
            "padded_lies": credit(n, player, required & play_lie & (claimed_cards > 0)),
            "bluff_cards": credit(n, player, bluff_card),
            "bluff_offset_sum": credit(n, player, bluff_card * distance[card_rank]),
            "bluff_offset_random_sum": credit(
                n, player, bluff_card * (off_ranks @ distance) / num_off_ranks
            ),
            "bluff_rank_count_sum": credit(n, player, bluff_card * start_hand[card_rank]),
            "bluff_rank_count_random_sum": credit(
                n, player, bluff_card * (off_ranks @ start_hand) / num_off_ranks
            ),
            "bluff_next_turn_cards": credit(n, player, bluff_card * next_turn[card_rank]),
            "bluff_next_turn_random_sum": credit(
                n, player, bluff_card * (off_ranks @ next_turn) / num_off_ranks
            ),
            "free_leads": credit(n, player, naming),
            "free_leads_held": credit(n, player, naming & (named > 0)),
            "free_leads_top": credit(n, player, naming & (named == hand.max())),
            "free_plays": credit(n, player, free),
            "free_lies": credit(n, player, free & play_lie),
            "decisions": credit(n, player, asked),
            "first_decisions": credit(n, player, first_asked),
            "first_challenges": credit(n, player, first_asked & challenges),
            "provable_decisions": credit(n, player, provable),
            "provable_challenges": credit(n, player, provable & challenges),
            "resolved_claims": credit(n, claimant, resolved),
            "challenged_claims": credit(n, claimant, challenges),
            "resolved_final_plays": credit(n, claimant, resolved & final_claim),
            "challenged_final_plays": credit(n, claimant, challenges & final_claim),
            "pickups_liar": credit(n, claimant, caught),
            "pickup_cards_liar": credit(n, claimant, caught * state.pile_size),
            "pickups_challenger": credit(n, player, failed),
            "pickup_cards_challenger": credit(n, player, failed * state.pile_size),
            "went_out": went_out,
            "went_out_on_lie": went_out * (asked & claim_lie),
            "went_out_start_player": went_out * (jnp.arange(n) == state.start_player_idx),
            "games": credit(n, player, done),
            "step_limit_games": credit(n, player, info["step_limit"]),
        }
        return jnp.where(done, self.init_carry(), forced), counts

    def summarize(self, totals: Counts) -> dict[str, FloatArray]:
        t = totals
        voluntary_lies = t["required_lies"] - t["forced_plays"]
        pickups = t["pickups_liar"] + t["pickups_challenger"]
        return {
            "lie_rate": rate(t["lies"], t["plays"]),
            "n_plays": t["plays"],
            "lie_success": rate(t["unchallenged_lies"], t["resolved_lies"]),
            "n_resolved_lies": t["resolved_lies"],
            "challenge_precision": rate(t["caught_lies"], t["challenges"]),
            "n_challenges": t["challenges"],
            "challenge_recall": rate(t["caught_lies"], t["lie_decisions"]),
            "n_lie_decisions": t["lie_decisions"],
            "final_play_lie_rate": rate(t["final_lies"], t["final_plays"]),
            "n_final_plays": t["final_plays"],
            "claim_size": rate(t["claimed_cards"], t["plays"]),
            "claim_size_lie": rate(t["lie_claimed_cards"], t["lies"]),
            "claim_size_truth": rate(
                t["claimed_cards"] - t["lie_claimed_cards"], t["plays"] - t["lies"]
            ),
            "n_lies": t["lies"],
            **{
                f"claim_size_{k}_share": rate(t[f"plays_of_{k}"], t["plays"])
                for k in range(1, MAX_CLAIM + 1)
            },
            "forced_lie_rate": rate(t["forced_plays"], t["required_plays"]),
            "n_required_plays": t["required_plays"],
            "voluntary_lie_rate": rate(
                voluntary_lies, t["required_plays"] - t["forced_plays"]
            ),
            "padded_lie_share": rate(t["padded_lies"], voluntary_lies),
            "bluff_offset": rate(t["bluff_offset_sum"], t["bluff_cards"]),
            "bluff_offset_random": rate(t["bluff_offset_random_sum"], t["bluff_cards"]),
            "bluff_rank_count": rate(t["bluff_rank_count_sum"], t["bluff_cards"]),
            "bluff_rank_count_random": rate(
                t["bluff_rank_count_random_sum"], t["bluff_cards"]
            ),
            "bluff_next_turn_rate": rate(t["bluff_next_turn_cards"], t["bluff_cards"]),
            "bluff_next_turn_rate_random": rate(
                t["bluff_next_turn_random_sum"], t["bluff_cards"]
            ),
            "n_bluff_cards": t["bluff_cards"],
            "free_lead_lie_rate": rate(t["free_lies"], t["free_plays"]),
            "n_free_plays": t["free_plays"],
            "free_lead_held_rate": rate(t["free_leads_held"], t["free_leads"]),
            "free_lead_top_rank_rate": rate(t["free_leads_top"], t["free_leads"]),
            "n_free_leads": t["free_leads"],
            "challenge_rate": rate(t["challenges"], t["decisions"]),
            "n_decisions": t["decisions"],
            "challenge_rate_first": rate(t["first_challenges"], t["first_decisions"]),
            "challenge_rate_later": rate(
                t["challenges"] - t["first_challenges"],
                t["decisions"] - t["first_decisions"],
            ),
            "provable_lie_challenge_rate": rate(
                t["provable_challenges"], t["provable_decisions"]
            ),
            "n_provable_decisions": t["provable_decisions"],
            "claim_challenged_rate": rate(t["challenged_claims"], t["resolved_claims"]),
            "n_resolved_claims": t["resolved_claims"],
            "final_play_challenged_rate": rate(
                t["challenged_final_plays"], t["resolved_final_plays"]
            ),
            "n_resolved_final_plays": t["resolved_final_plays"],
            "pickup_size": rate(
                t["pickup_cards_liar"] + t["pickup_cards_challenger"], pickups
            ),
            "pickup_size_liar": rate(t["pickup_cards_liar"], t["pickups_liar"]),
            "pickup_size_challenger": rate(
                t["pickup_cards_challenger"], t["pickups_challenger"]
            ),
            "out_on_lie_rate": rate(t["went_out_on_lie"], t["went_out"]),
            "start_player_out_rate": rate(t["went_out_start_player"], t["went_out"]),
            "n_went_out": t["went_out"],
            "step_limit_rate": rate(t["step_limit_games"], t["games"]),
            "n_games": t["games"],
        }
