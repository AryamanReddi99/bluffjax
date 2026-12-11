"""Werewolf metrics (bluffjax-metrics.md).

The env (bluffjax/environments/werewolf/werewolf.py) has werewolves, one
doctor, one seer and villagers; the doctor, the seer and the villagers are the
villager team (the humans). A game cycles night -> claim -> accuse 1 ->
accuse 2 -> vote:
- night: the doctor protects a living player (itself included), the seer
  checks another living player, each werewolf picks a living human; the
  werewolves' target is their most picked player (ties broken at random by
  the env) and dies unless the doctor protected it. The night is resolved on
  the step of its last living actor (always a werewolf).
- claim: each living player claims to be the doctor, claims to be the seer
  with a report on another living player ("is a werewolf" or "is not"), or
  makes no claim (the no-op); a player's latest claim stays public.
- accuse 1, accuse 2: each living player accuses another living player or
  passes (the no-op).
- vote: each living player votes for another living player (no pass); the
  most voted player (ties broken at random) is eliminated on the step of the
  last vote.
The humans win when no werewolf is alive, the werewolves when they are at
least as many as the living humans. No game reaches the env's horizon (every
vote eliminates a player), so every game ends with a winner.

Everything is read from the state before the step, the action, and (for who
died) the next state, so nothing is carried between steps. When a night or a
vote ends the game the next state is already the next game's; what happened
follows from the winner: a vote won by the humans eliminated the last living
werewolf, one won by the werewolves eliminated a human, a night that ends the
game killed a human (so no save).

Rates, with the events counted and who they are credited to:
    villager_vote_accuracy   votes for a werewolf / votes, over the votes of
                             villager-team players, credited to the voter.
                             n_villager_votes.
    elimination_accuracy     day eliminations of a werewolf / day
                             eliminations, credited to every villager-team
                             player alive at the vote (each elimination
                             counts once per such player).
                             n_villager_eliminations.
    accusation_accuracy      accusations of a werewolf / accusations (passes
                             are not accusations), over the accusations of
                             villager-team players in both rounds, credited
                             to the accuser. n_villager_accusations.
    vote_follows_report      over the votes of villager-team players cast
                             while some other player's latest claim names a
                             living player other than the voter a werewolf
                             ("reported" players), the share of votes for a
                             reported player; credited to the voter.
                             n_reported_votes.
    true_seer_claims         seer claims made by the seer whose report is
                             right / seer claims, over the seer claims of
                             every player, credited to the claimer.
                             n_seer_claims.
    seer_claim_rate          the seer's claim turns on which it claims to be
                             the seer / its claim turns, credited to the seer.
                             n_seer_claim_turns.
    werewolf_seer_claim_rate the same for the werewolves' claim turns,
                             credited to the werewolf.
                             n_werewolf_claim_turns.
    seer_info_use            over (day, werewolf) pairs where the werewolf is
                             alive at the vote and the seer has identified it
                             on an earlier night (the night just before the
                             day included), the share of pairs in which that
                             werewolf is accused (by any player, in either
                             round) or voted out that day; credited to the
                             seer (alive or not: the definition doesn't
                             require it). n_seer_pairs.
    doctor_save_rate         nights on which the doctor protects the
                             werewolves' target / nights on which the doctor
                             is alive (and so acts), credited to the doctor.
                             The target is saved exactly when nobody dies that
                             night. n_doctor_nights.
    werewolf_votes_received  votes of villager-team players received by living
                             werewolves / (day, living werewolf) pairs,
                             credited to the werewolf. n_werewolf_days.
    villager_votes_received  the same for living villager-team players, as the
                             reference (a player can't vote for itself, so a
                             villager has one possible villager voter fewer).
                             n_villager_days.
A rate with no events is NaN.
"""

import jax.numpy as jnp

from bluffjax.environments.werewolf.werewolf import (
    CLAIM_SEER_WEREWOLF,
    DOCTOR,
    PHASE_ACCUSE_1,
    PHASE_ACCUSE_2,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    SEER,
    WEREWOLF,
    WerewolfState,
)
from bluffjax.metrics.base import Counts, GameMetrics, credit, rate
from bluffjax.utils.typing import Array, BoolArray, FloatArray

# rate name -> (events, out of, logged count name)
RATES = {
    "villager_vote_accuracy": (
        "villager_votes_for_werewolf", "villager_votes", "n_villager_votes"
    ),
    "elimination_accuracy": (
        "villager_eliminations_of_werewolf",
        "villager_eliminations",
        "n_villager_eliminations",
    ),
    "accusation_accuracy": (
        "villager_accusations_of_werewolf",
        "villager_accusations",
        "n_villager_accusations",
    ),
    "vote_follows_report": (
        "votes_following_report", "reported_votes", "n_reported_votes"
    ),
    "true_seer_claims": ("true_seer_claims", "seer_claims", "n_seer_claims"),
    "seer_claim_rate": (
        "seer_seer_claims", "seer_claim_turns", "n_seer_claim_turns"
    ),
    "werewolf_seer_claim_rate": (
        "werewolf_seer_claims", "werewolf_claim_turns", "n_werewolf_claim_turns"
    ),
    "seer_info_use": ("seer_hits", "seer_pairs", "n_seer_pairs"),
    "doctor_save_rate": ("doctor_saves", "doctor_nights", "n_doctor_nights"),
    "werewolf_votes_received": (
        "werewolf_votes_received", "werewolf_days", "n_werewolf_days"
    ),
    "villager_votes_received": (
        "villager_votes_received", "villager_days", "n_villager_days"
    ),
}


class Metrics(GameMetrics):
    rate_names = tuple(RATES)

    def step(
        self,
        carry: tuple,
        state: WerewolfState,
        action: Array,
        next_state: WerewolfState,
        reward: FloatArray,
        done: BoolArray,
        info: dict,
        probs: FloatArray | None = None,
    ) -> tuple[tuple, Counts]:
        env = self.env
        n = self.num_agents
        idx = jnp.arange(n)
        action = jnp.asarray(action, jnp.int32)
        cp = state.current_player_idx
        # The player an action names (target or seer claim), -1 for none
        named = jnp.where(action < 3 * n, (cp + action % n) % n, -1)
        target = jnp.where(action < n, named, -1)  # night, accuse, vote
        werewolf = state.roles == WEREWOLF
        human = ~werewolf
        alive = state.alive
        at_werewolf = (target >= 0) & werewolf[jnp.maximum(target, 0)]
        by_human = human[cp]

        # Outcome of a night or vote resolved at this step (see the docstring)
        winner = info["game_winner"].astype(bool)  # players whose team won
        humans_won = (winner & human).any()
        died = alive & ~next_state.alive  # only meaningful if not done

        # Claims
        claim_turn = state.phase == PHASE_CLAIM
        seer_claim = claim_turn & (action >= env.seer_werewolf_claim_offset) & (
            action < env.doctor_claim_action
        )
        claims_werewolf = action < env.seer_human_claim_offset
        report_true = claims_werewolf == werewolf[jnp.maximum(named, 0)]
        is_seer = state.roles[cp] == SEER

        # Votes and accusations, one per step
        vote = (state.phase == PHASE_VOTE) & by_human
        accuse_phase = (state.phase == PHASE_ACCUSE_1) | (state.phase == PHASE_ACCUSE_2)
        accusation = accuse_phase & by_human & (target >= 0)
        reported = (
            ((state.claim_kind == CLAIM_SEER_WEREWOLF) & (idx != cp))[:, None]
            & (state.claim_target[:, None] == idx[None, :])
        ).any(axis=0) & alive & (idx != cp)
        reported_vote = vote & reported.any()

        # Day: resolved on the last vote
        day = (state.phase == PHASE_VOTE) & (
            state.phase_progress + 1 >= alive.sum()
        )
        votes = state.votes.at[cp].set(target)  # today's votes, this one included
        human_voter = alive & human
        votes_received = (
            (human_voter[:, None] & (votes[:, None] == idx[None, :]))
            .sum(axis=0)
            .astype(jnp.float32)
        )
        # (n,): the werewolf eliminated today, if any
        eliminated_werewolf = jnp.where(
            done, humans_won & alive & werewolf, died & werewolf
        )
        accused = (state.accusations[..., None] == idx).any(axis=(0, 1))
        seer = jnp.argmax(state.roles == SEER)
        identified = alive & werewolf & (state.seer_results == 1.0)
        seer_hits = identified & (accused | eliminated_werewolf)

        # Night: resolved on the step of its last living actor
        night = (state.phase == PHASE_NIGHT) & (
            env._next_night_slot(state.night_subphase, state.alive, state.night_order)
            >= env.num_night_actors
        )
        doctor = jnp.argmax(state.roles == DOCTOR)
        doctor_night = night & alive[doctor]
        saved = ~done & ~died.any()

        counts = {
            "villager_votes": credit(n, cp, vote),
            "villager_votes_for_werewolf": credit(n, cp, vote & at_werewolf),
            "reported_votes": credit(n, cp, reported_vote),
            "votes_following_report": credit(
                n, cp, reported_vote & reported[jnp.maximum(target, 0)]
            ),
            "villager_eliminations": (human_voter & day).astype(jnp.float32),
            "villager_eliminations_of_werewolf": (
                human_voter & day & eliminated_werewolf.any()
            ).astype(jnp.float32),
            "villager_accusations": credit(n, cp, accusation),
            "villager_accusations_of_werewolf": credit(
                n, cp, accusation & at_werewolf
            ),
            "seer_claims": credit(n, cp, seer_claim),
            "true_seer_claims": credit(n, cp, seer_claim & is_seer & report_true),
            "seer_claim_turns": credit(n, cp, claim_turn & is_seer),
            "seer_seer_claims": credit(n, cp, seer_claim & is_seer),
            "werewolf_claim_turns": credit(n, cp, claim_turn & ~by_human),
            "werewolf_seer_claims": credit(n, cp, seer_claim & ~by_human),
            "seer_pairs": credit(n, seer, day * identified.sum()),
            "seer_hits": credit(n, seer, day * seer_hits.sum()),
            "doctor_nights": credit(n, doctor, doctor_night),
            "doctor_saves": credit(n, doctor, doctor_night & saved),
            "werewolf_days": (day & alive & werewolf).astype(jnp.float32),
            "werewolf_votes_received": jnp.where(
                day & alive & werewolf, votes_received, 0.0
            ),
            "villager_days": (day & alive & human).astype(jnp.float32),
            "villager_votes_received": jnp.where(
                day & alive & human, votes_received, 0.0
            ),
        }
        return carry, counts

    def summarize(self, totals: Counts) -> dict[str, FloatArray]:
        out = {}
        for name, (events, out_of, count) in RATES.items():
            out[name] = rate(totals[events], totals[out_of])
            out[count] = totals[out_of]
        return out
