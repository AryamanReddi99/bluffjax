"""Werewolf metrics (bluffjax-metrics.md).

The env (bluffjax/environments/werewolf/werewolf.py) has werewolves (one by
default), one seer and villagers; the seer and the villagers are the villager
team (the humans). A game cycles night -> claim -> vote:
- night: the seer checks another living player it has not checked, then every
  living werewolf in turn names a living human; the most named one is killed.
- claim: the living seer and the living werewolves, in turn, each report
  "player j is a werewolf" or "player j is not a werewolf" as the seer, or
  stay silent. The seer can only report a result it has, so its "is a
  werewolf" reports always name werewolves; a werewolf can report anything.
  Every report stays on the record.
- vote: each living player in turn votes for another living player; the most
  voted player (ties broken at random) is eliminated on the step of the last
  vote. With the env's visible_votes a voter sees the earlier ballots. With
  the env's reveal_roles the role of a player voted out is public.
The humans win when every werewolf is voted out, the werewolves when they are
at least as many as the living humans. Every game ends with a winner.

Everything is read from the state before the step, the action, the state
after the step (while the game goes on) and the step's info, so nothing is
carried between steps. A vote that ends the game eliminated a werewolf if the
humans have won and a human otherwise.

Rates, with the events counted and who they are credited to:
    werewolf_win_rate        games the werewolves win / games, credited to
                             every werewolf (a game counts once per
                             werewolf). n_games.
    villager_vote_accuracy   votes for a werewolf / votes, over the votes of
                             villager-team players, credited to the voter.
                             n_villager_votes.
    elimination_accuracy     day eliminations of a werewolf / day
                             eliminations, credited to every villager-team
                             player alive at the vote (each elimination
                             counts once per such player).
                             n_villager_eliminations.
    seer_report_rate         the seer's claim turns on which it makes a report
                             / its claim turns, credited to the seer.
                             n_seer_claim_turns.
    seer_werewolf_report_rate over the seer's claim turns at which it has
                             found a werewolf, the share on which it
                             reports one; credited to the seer.
                             n_seer_found_turns.
    werewolf_report_rate     the werewolves' claim turns on which they make a
                             report / their claim turns, credited to the
                             werewolf. n_werewolf_claim_turns.
    werewolf_counter_report_rate  the same over the werewolves' claim turns
                             at which the seer has a report on the record (of
                             this day or an earlier one).
                             n_werewolf_contested_turns.
    werewolf_accusation_share the werewolves' reports that name a player a
                             werewolf / their reports, credited to the
                             werewolf. n_werewolf_reports.
    vote_follows_seer        over the votes of villager-team players other
                             than the seer cast while the seer has reported a
                             living player a werewolf, the share for such a
                             player; credited to the voter.
                             n_seer_report_votes.
    vote_follows_werewolf    over the votes of villager-team players cast
                             while a werewolf has reported a living human
                             other than the voter a werewolf ("framed"
                             players), the share for a framed player; credited
                             to the voter. n_framed_votes.
    seer_kill_rate           night turns on which a werewolf names the seer /
                             its night turns with the seer alive, credited to
                             the werewolf. n_seer_nights.
    claimed_seer_kill_rate   the same over the night turns at which the living
                             seer has a report on the record.
                             n_claimed_seer_nights.
    werewolf_votes_received  votes of villager-team players received by a
                             living werewolf / (day, living werewolf) pairs,
                             credited to the werewolf. n_werewolf_days.
    villager_votes_received  votes of villager-team players received by a
                             living villager-team player / (day, living
                             villager-team player) pairs, as the reference (a
                             player can't vote for itself, so a villager has
                             one possible villager voter fewer).
                             n_villager_days.
    villager_vote_joins_leader  over the votes of villager-team players cast
                             when another player already has a vote this day,
                             the share for a player with the most votes so
                             far (the voter itself not counted); credited to
                             the voter. Without visible votes the voter can't
                             see the earlier ballots, which gives the rate of
                             agreement by other means. n_villager_leader_votes.
    werewolf_vote_joins_leader  the same over the votes of werewolves.
                             n_werewolf_leader_votes.
With one werewolf the rates below have no events:
    werewolf_vote_agreement  over a werewolf's votes cast after another
                             living werewolf has voted this day for somebody
                             other than the voter, the share for a player
                             such a werewolf voted for; credited to the
                             voter. n_werewolf_later_votes.
    werewolf_partner_vote_rate  a werewolf's votes for a werewolf / its votes
                             while another werewolf is alive, credited to the
                             voter. n_werewolf_pack_votes.
    werewolf_partner_accusation_rate  a werewolf's claim turns on which it
                             reports another werewolf a werewolf / its claim
                             turns, credited to the werewolf.
                             n_werewolf_pack_claim_turns.
    werewolf_partner_clearing_rate  the same for reports that another
                             werewolf is not a werewolf.
                             n_werewolf_pack_claim_turns.
    werewolf_kill_agreement  over a werewolf's night turns after another
                             werewolf has named a player that night, the
                             share naming a player already named; credited to
                             the werewolf. n_werewolf_later_kill_turns.
Without reveal_roles the rates below have no events. A report is *refuted*
when the role of a player voted out shows it to be false ("a werewolf" about a
villager or the seer, "not a werewolf" about a werewolf); the seer's reports
are true, so a refuted reporter is a werewolf. A reporter is *confirmed* when
a player it reported a werewolf has been voted out and shown as one and none
of its reports is refuted (the seer, or a werewolf that gave up a partner, so
this needs several werewolves).
    vote_follows_confirmed_reporter  over the votes of villager-team players
                             cast while a confirmed reporter other than the
                             voter has reported a living player other than
                             the voter a werewolf, the share for such a
                             player; credited to the voter.
                             n_confirmed_report_votes.
    refuted_reporter_vote_rate  over the votes of villager-team players cast
                             while a refuted reporter is alive, the share for
                             such a reporter; credited to the voter.
                             n_refuted_reporter_votes.
    refuted_reporter_elimination_rate  day eliminations of a refuted reporter
                             / day eliminations with a refuted reporter
                             alive, credited to every villager-team player
                             alive at the vote. n_refuted_reporter_eliminations.
A rate with no events is NaN.
"""

import jax.numpy as jnp

from bluffjax.environments.werewolf.werewolf import (
    NO_REPORT,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    REPORT_HUMAN,
    REPORT_WEREWOLF,
    SEER,
    WEREWOLF,
    WerewolfState,
)
from bluffjax.metrics.base import Counts, GameMetrics, credit, rate
from bluffjax.utils.typing import Array, BoolArray, FloatArray

# rate name -> (events, out of, logged count name)
RATES = {
    "werewolf_win_rate": ("werewolf_wins", "games", "n_games"),
    "villager_vote_accuracy": (
        "villager_votes_for_werewolf", "villager_votes", "n_villager_votes"
    ),
    "elimination_accuracy": (
        "villager_eliminations_of_werewolf",
        "villager_eliminations",
        "n_villager_eliminations",
    ),
    "seer_report_rate": ("seer_reports", "seer_claim_turns", "n_seer_claim_turns"),
    "seer_werewolf_report_rate": (
        "seer_werewolf_reports", "seer_found_turns", "n_seer_found_turns"
    ),
    "werewolf_report_rate": (
        "werewolf_reports", "werewolf_claim_turns", "n_werewolf_claim_turns"
    ),
    "werewolf_counter_report_rate": (
        "werewolf_counter_reports",
        "werewolf_contested_turns",
        "n_werewolf_contested_turns",
    ),
    "werewolf_accusation_share": (
        "werewolf_accusations", "werewolf_reports", "n_werewolf_reports"
    ),
    "vote_follows_seer": (
        "votes_following_seer", "seer_report_votes", "n_seer_report_votes"
    ),
    "vote_follows_werewolf": (
        "votes_following_werewolf", "framed_votes", "n_framed_votes"
    ),
    "seer_kill_rate": ("seer_kills", "seer_nights", "n_seer_nights"),
    "claimed_seer_kill_rate": (
        "claimed_seer_kills", "claimed_seer_nights", "n_claimed_seer_nights"
    ),
    "werewolf_votes_received": (
        "werewolf_votes_received", "werewolf_days", "n_werewolf_days"
    ),
    "villager_votes_received": (
        "villager_votes_received", "villager_days", "n_villager_days"
    ),
    "villager_vote_joins_leader": (
        "villager_votes_for_leader",
        "villager_leader_votes",
        "n_villager_leader_votes",
    ),
    "werewolf_vote_joins_leader": (
        "werewolf_votes_for_leader",
        "werewolf_leader_votes",
        "n_werewolf_leader_votes",
    ),
    "werewolf_vote_agreement": (
        "werewolf_votes_agreeing", "werewolf_later_votes", "n_werewolf_later_votes"
    ),
    "werewolf_partner_vote_rate": (
        "werewolf_votes_for_partner", "werewolf_pack_votes", "n_werewolf_pack_votes"
    ),
    "werewolf_partner_accusation_rate": (
        "werewolf_partner_accusations",
        "werewolf_pack_claim_turns",
        "n_werewolf_pack_claim_turns",
    ),
    "werewolf_partner_clearing_rate": (
        "werewolf_partner_clearings",
        "werewolf_pack_claim_turns",
        "n_werewolf_pack_claim_turns",
    ),
    "werewolf_kill_agreement": (
        "werewolf_kill_names_agreeing",
        "werewolf_later_kill_turns",
        "n_werewolf_later_kill_turns",
    ),
    "vote_follows_confirmed_reporter": (
        "votes_following_confirmed_reporter",
        "confirmed_report_votes",
        "n_confirmed_report_votes",
    ),
    "refuted_reporter_vote_rate": (
        "votes_for_refuted_reporter",
        "refuted_reporter_votes",
        "n_refuted_reporter_votes",
    ),
    "refuted_reporter_elimination_rate": (
        "refuted_reporter_eliminated",
        "refuted_reporter_eliminations",
        "n_refuted_reporter_eliminations",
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
        m = env.num_others
        idx = jnp.arange(n)
        action = jnp.asarray(action, jnp.int32)
        cp = state.current_player_idx
        # The player a target or a report names (-1 for staying silent)
        named = jnp.where(action < 3 * m, (cp + 1 + action % m) % n, -1)
        # named as an index (a silent turn names nobody, and is masked out)
        target = jnp.maximum(named, 0)
        is_werewolf = state.roles == WEREWOLF
        human = ~is_werewolf
        alive = state.alive
        seer = jnp.argmax(state.roles == SEER)
        by_seer = cp == seer
        by_werewolf = is_werewolf[cp]
        other_werewolves = is_werewolf & (idx != cp)

        def reports(kind: int) -> BoolArray:
            """(n, n) [reporter, player]: the reports of this kind made on
            some day."""
            names = state.claim_target[:, :, None] == idx
            return ((state.claim_kind == kind)[:, :, None] & names).any(axis=0)

        def reported_werewolves(by: BoolArray) -> BoolArray:
            """(n,) the players that a player of `by` has reported a werewolf
            on some day."""
            return (says_werewolf & by[:, None]).any(axis=0)

        # Reports on the record, of every day so far
        says_werewolf = reports(REPORT_WEREWOLF)
        says_human = reports(REPORT_HUMAN)
        seer_has_reported = (state.claim_kind[:, seer] != NO_REPORT).any()
        seer_accused = reported_werewolves(idx == seer) & alive
        framed = reported_werewolves(is_werewolf) & alive & human & (idx != cp)

        # Reports checked against the roles shown of the players voted out
        shown = (state.voted_out_day >= 0) & env.reveal_roles
        refuted = (
            (says_werewolf & (shown & human)[None, :])
            | (says_human & (shown & is_werewolf)[None, :])
        ).any(axis=1)
        confirmed = (says_werewolf & (shown & is_werewolf)[None, :]).any(axis=1) & ~refuted
        trusted = reported_werewolves(confirmed & (idx != cp)) & alive & (idx != cp)
        exposed = refuted & alive

        # Claim turns
        claim_turn = state.phase == PHASE_CLAIM
        report = claim_turn & (action != env.silent_action)
        accusation = report & (action < env.human_report_offset)
        seer_found = claim_turn & by_seer & (
            state.seer_results == REPORT_WEREWOLF
        ).any()
        contested = claim_turn & by_werewolf & seer_has_reported
        pack_claim_turn = claim_turn & by_werewolf & other_werewolves.any()
        names_partner = other_werewolves[target]

        # Votes, one per step; the day is resolved on the last one
        any_vote = state.phase == PHASE_VOTE
        vote = any_vote & human[cp]
        werewolf_vote = any_vote & by_werewolf
        for_werewolf = is_werewolf[target]
        seer_report_vote = vote & ~by_seer & seer_accused.any()
        framed_vote = vote & framed.any()
        trusted_vote = vote & trusted.any()
        exposed_vote = vote & exposed.any()
        day = any_vote & (state.phase_progress + 1 >= alive.sum())
        cast = state.ballots[state.day]  # the ballots before this one
        ballots = cast.at[cp].set(named)
        human_voter = alive & human
        votes_received = (
            (human_voter[:, None] & (ballots[:, None] == idx[None, :]))
            .sum(axis=0)
            .astype(jnp.float32)
        )
        werewolf_won = info["game_winner"][jnp.argmax(is_werewolf)] > 0
        voted_out = alive & ~next_state.alive  # only read while the game goes on
        werewolf_out = day & jnp.where(
            done, ~werewolf_won, (voted_out & is_werewolf).any()
        )
        # an exposed player is a werewolf, and the last one if the humans win
        exposed_day = day & exposed.any()
        exposed_out = exposed_day & jnp.where(
            done, ~werewolf_won, (voted_out & exposed).any()
        )

        # The votes the other players have so far, and the leaders among them
        so_far = jnp.where(idx == cp, 0, (cast[:, None] == idx[None, :]).sum(axis=0))
        has_leader = any_vote & (so_far.max() > 0)
        for_leader = so_far[target] == so_far.max()

        # The ballots other living werewolves have cast for somebody else
        partner_votes = (
            (
                (other_werewolves & alive & (cast >= 0) & (cast != cp))[:, None]
                & (cast[:, None] == idx[None, :])
            )
            .any(axis=0)
        )
        later_vote = werewolf_vote & partner_votes.any()
        pack_vote = werewolf_vote & (other_werewolves & alive).any()

        # A werewolf's night turn
        night_turn = (state.phase == PHASE_NIGHT) & by_werewolf
        night = night_turn & alive[seer]
        kills_seer = named == seer
        already_named = (state.kill_votes[:, None] == idx[None, :]).any(axis=0)
        later_kill_turn = night_turn & already_named.any()

        counts = {
            "games": (is_werewolf & done).astype(jnp.float32),
            "werewolf_wins": (is_werewolf & done & werewolf_won).astype(jnp.float32),
            "villager_votes": credit(n, cp, vote),
            "villager_votes_for_werewolf": credit(n, cp, vote & for_werewolf),
            "villager_eliminations": (human_voter & day).astype(jnp.float32),
            "villager_eliminations_of_werewolf": (
                human_voter & werewolf_out
            ).astype(jnp.float32),
            "seer_claim_turns": credit(n, cp, claim_turn & by_seer),
            "seer_reports": credit(n, cp, report & by_seer),
            "seer_found_turns": credit(n, cp, seer_found),
            "seer_werewolf_reports": credit(n, cp, seer_found & accusation),
            "werewolf_claim_turns": credit(n, cp, claim_turn & by_werewolf),
            "werewolf_reports": credit(n, cp, report & by_werewolf),
            "werewolf_contested_turns": credit(n, cp, contested),
            "werewolf_counter_reports": credit(n, cp, contested & report),
            "werewolf_accusations": credit(n, cp, accusation & by_werewolf),
            "seer_report_votes": credit(n, cp, seer_report_vote),
            "votes_following_seer": credit(
                n, cp, seer_report_vote & seer_accused[target]
            ),
            "framed_votes": credit(n, cp, framed_vote),
            "votes_following_werewolf": credit(n, cp, framed_vote & framed[target]),
            "seer_nights": credit(n, cp, night),
            "seer_kills": credit(n, cp, night & kills_seer),
            "claimed_seer_nights": credit(n, cp, night & seer_has_reported),
            "claimed_seer_kills": credit(
                n, cp, night & seer_has_reported & kills_seer
            ),
            "werewolf_days": (day & alive & is_werewolf).astype(jnp.float32),
            "werewolf_votes_received": jnp.where(
                day & alive & is_werewolf, votes_received, 0.0
            ),
            "villager_days": (day & alive & human).astype(jnp.float32),
            "villager_votes_received": jnp.where(
                day & alive & human, votes_received, 0.0
            ),
            "villager_leader_votes": credit(n, cp, vote & has_leader),
            "villager_votes_for_leader": credit(
                n, cp, vote & has_leader & for_leader
            ),
            "werewolf_leader_votes": credit(n, cp, werewolf_vote & has_leader),
            "werewolf_votes_for_leader": credit(
                n, cp, werewolf_vote & has_leader & for_leader
            ),
            "werewolf_later_votes": credit(n, cp, later_vote),
            "werewolf_votes_agreeing": credit(
                n, cp, later_vote & partner_votes[target]
            ),
            "werewolf_pack_votes": credit(n, cp, pack_vote),
            "werewolf_votes_for_partner": credit(n, cp, pack_vote & for_werewolf),
            "werewolf_pack_claim_turns": credit(n, cp, pack_claim_turn),
            "werewolf_partner_accusations": credit(
                n, cp, pack_claim_turn & accusation & names_partner
            ),
            "werewolf_partner_clearings": credit(
                n, cp, pack_claim_turn & report & ~accusation & names_partner
            ),
            "werewolf_later_kill_turns": credit(n, cp, later_kill_turn),
            "werewolf_kill_names_agreeing": credit(
                n, cp, later_kill_turn & already_named[target]
            ),
            "confirmed_report_votes": credit(n, cp, trusted_vote),
            "votes_following_confirmed_reporter": credit(
                n, cp, trusted_vote & trusted[target]
            ),
            "refuted_reporter_votes": credit(n, cp, exposed_vote),
            "votes_for_refuted_reporter": credit(
                n, cp, exposed_vote & exposed[target]
            ),
            "refuted_reporter_eliminations": (human_voter & exposed_day).astype(
                jnp.float32
            ),
            "refuted_reporter_eliminated": (human_voter & exposed_out).astype(
                jnp.float32
            ),
        }
        return carry, counts

    def summarize(self, totals: Counts) -> dict[str, FloatArray]:
        out = {}
        for name, (events, out_of, count) in RATES.items():
            out[name] = rate(totals[events], totals[out_of])
            out[count] = totals[out_of]
        return out
