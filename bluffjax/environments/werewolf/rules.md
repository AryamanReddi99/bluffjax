# Werewolf

## Sources


- [Werewolf Game Rules - Wolfcha](https://www.wolf-cha.com/guides/werewolf-rules)
- [Mafia (party game) - Wikipedia](https://en.wikipedia.org/wiki/Mafia_(party_game))


## Objective

Werewolf is a hidden-role social deduction game played in alternating **night** and **day** rounds by two hidden teams:

- **Villager team** (villagers, seer): win by identifying and eliminating (via day vote) every werewolf before the werewolves eliminate or outnumber them.
- **Werewolf team**: win by secretly killing villager-team members at night until werewolves equal or outnumber the remaining players.

Players do not know each other's roles at the start except werewolves, who know their fellow werewolves.

## Setup

A standard game seats a mix of ordinary villagers plus a handful of special roles:

- **Werewolves** - the informed minority; they act at night to kill one player per night.
- **Seer** (a.k.a. detective/fortune-teller) - a villager-team special role who may secretly investigate one player per night to learn whether they are a werewolf.
- **Villagers** - ordinary villager-team players with no special night action; they participate only in day discussion/voting.

Each day, all surviving players discuss and vote to eliminate one suspected werewolf.

## Gameplay

**Night phase.** All players "sleep" (are inactive) except those with a role action, who act in turn, each privately:
1. The seer picks a player to investigate and privately learns whether that player is a werewolf.
2. The werewolves choose one victim to kill.

The victim dies and is revealed as dead at the start of the next day.

**Day phase.** Surviving players discuss openly (accusing, defending,
sharing seer information, etc.), then hold a vote. The player with the most votes is eliminated (executed) and their role is typically revealed. Tied votes are commonly resolved by revote, discussion round, or random tiebreak depending on house rules.

**Win conditions.** The game alternates night -> day -> night -> ... until either:
- All werewolves have been eliminated (**villager team wins**), or
- Werewolves equal or outnumber the remaining players (**werewolf team wins**).

## Environment Rules

**Players and roles.** `Werewolf(num_agents=6, num_werewolves=1,
visible_votes=False, reveal_roles=False)` (the defaults): exactly `num_werewolves` werewolves, 1
seer and `num_agents - num_werewolves - 1` villagers (1, 1 and 4 by default).
The seer and the villagers are the *humans* (the villager team). The roles
are dealt uniformly at random to the player indices every episode. A
configuration needs `num_werewolves >= 1` and
`num_agents >= 2 * num_werewolves + 2`; otherwise the constructor raises.
Every werewolf knows who the other werewolves are; nobody else knows any role
but their own. Role ids: villager `0`, werewolf `1`, seer `2`.

**Phases.** A game cycles `NIGHT -> CLAIM -> VOTE -> NIGHT -> ...` until a
team has won. Night `d` and the day that follows it share the *day index*
`d = 0, 1, ...` (`state.day`). `state.phase` and the observation's phase
one-hot (3) use these values:

| Phase | Value | Who acts, in what order | Legal actions |
|---|---|---|---|
| `PHASE_NIGHT` | 0 | the seer (if it is alive and has somebody to check), then every living werewolf, once, in seat order from the night's reference seat | a target |
| `PHASE_CLAIM` | 1 | the living seer and the living werewolves, once each, in seat order from the day's first speaker | a report or silence |
| `PHASE_VOTE` | 2 | every living player, once, in seat order from the day's first speaker | another living player |

Villagers act only in the vote. Dead players never get a turn.

**Turn order.** The player index is only an internal ordering; "seat order
from seat `s`" means `s, s + 1, ...` going round the table in increasing
index with wrap-around. At reset a seat is drawn uniformly at random. It is
the *reference seat* of night `0`; the reference seat of each later night is
the seat after the previous day's first speaker (the player who spoke first
that day, whether or not it is still alive). The first speaker of a day is
the first living player in seat order from the reference seat of the night
before it (the reference seat itself included), found when the day starts,
i.e. after the night's kill. In a night the seer acts first (if it has a
turn), then the living werewolves in seat order from the night's reference
seat (the reference seat itself included). The claim turns go to the living seer and the living werewolves in the
order in which they sit from the day's first speaker (the first speaker
itself included). The vote turns go round all living players from the day's
first speaker. The first player to act in a game is the seer.

**Actions.** One discrete action space. With `m = num_agents - 1` (the other
players), `num_actions = 3m + 1` (16 for 6 players). Players are named by a
*relative* index: action offset `j = 0 .. m-1` names the player `j + 1` seats
after the acting player (a player never names itself).

| Actions | Meaning | Legal in |
|---|---|---|
| `0 .. m-1` | target the player `j + 1` seats on: check / name for the kill at night, vote | night, vote |
| `m .. 2m-1` | report "I am the seer and the player `j + 1` seats on is a werewolf" | claim |
| `2m .. 3m-1` | report "I am the seer and the player `j + 1` seats on is not a werewolf" | claim |
| `3m` | stay silent | claim |

`get_avail_actions` gives the legal actions of the player to act (none once
the game is over):

- **Seer (night):** any other living player it has not checked yet. The seer
  learns whether that player is a werewolf; its results are kept for the
  whole game. If the seer is dead, or every other living player has already
  been checked, the seer gets no turn that night.
- **Werewolf (night):** any living human (a living player that is not a
  werewolf). A later werewolf may name the same player as an earlier one.
- **Seer (claim):** for each player it has checked (living or dead), the
  report that matches its result ("is a werewolf" if it found a werewolf,
  "is not a werewolf" otherwise), or silence. The seer cannot make a report
  it has no result for.
- **Werewolf (claim):** either report about any other player, living or
  dead, werewolf or human, or silence. The env never checks a werewolf's
  reports.
- **Vote:** any other living player (a werewolf may vote for a werewolf).

A player makes at most one report per day, and may repeat on a later day a
report it has made before. Every report is public as soon as it is made and
stays on the record, with its day, for the rest of the game.

**Night resolution** (on the step of the last living werewolf). The player
that the living werewolves named most often dies, ties broken uniformly at
random among the players named most often. With one werewolf that is the
player it named. The seer's check of the same night has already happened: a
seer killed that night has learned its result, though it never acts again.
Only werewolves ever see which players were named (see the observation).

**Vote resolution** (on the last vote). The player with the most votes is
eliminated, ties broken uniformly at random. Every living player votes, so
somebody is always eliminated. With `reveal_roles=False` the eliminated
player's role is **not** revealed; with `reveal_roles=True` it is public from
then on (villager, werewolf or seer). The role of a player killed at night is
never revealed. With `visible_votes=False` the ballots are hidden while the vote
is going on and public once it is over. With `visible_votes=True` every
ballot is public as soon as it is cast: a voter sees the votes cast before
its own.

**Winning and rewards.** After every night and every vote: the humans win if
no werewolf is alive; the werewolves win if the living werewolves are at
least as many as the living humans (with one werewolf: at most one human is
alive). The game ends at once; every player of the winning team gets `+10`
and every player of the losing team `-10` on that step, alive or not. All
other rewards are `0`.

**Episode length.** Every night kills one human and every vote removes one
player, so night `d` starts with `num_agents - 2d` living players and day
`d` with `num_agents - 2d - 1`. `num_days` is the largest number of days and
`num_nights` the largest number of nights that any course of the game can
have (over all outcomes of the votes); `num_nights` is `num_days` or
`num_days + 1`, and a night with index `num_days` always ends the game. A
night takes at most `1 + W` steps and a day at most `1 + W + A` steps, with
`W` living werewolves and `A` living players (the seer's turn and one turn
per werewolf; one vote per living player). The horizon (`max_game_length`,
reported as `env.horizon`) is the largest sum of these bounds over any
course of the game, the seer counted as acting in every night and every
day. Written as a recursion over the living werewolves `W` and humans `H`
at the start of a night:

    L(W, H): steps = 1 + W; H = H - 1
             if W >= H: return (days 0, nights 1, steps)
             steps = steps + 1 + W + (W + H)
             continue with L(W - 1, H) if W - 1 > 0,
                       and L(W, H - 1) if W < H - 1
             return (1 + max days, 1 + max nights, steps + max steps)
             (each maximum over the continuations, 0 if there is none)

and `(num_days, num_nights, horizon) = L(num_werewolves, num_agents -
num_werewolves)`. With one werewolf, `num_days = (num_agents - 2) // 2`,
`num_nights = (num_agents - 1) // 2` and
`horizon = 2 * num_nights + sum_{d < num_days} (num_agents - 2d + 1)`.
Examples `(num_agents, num_werewolves) -> (num_days, num_nights, horizon)`:
`(6, 1) -> (2, 2, 16)`, `(7, 1) -> (2, 3, 20)`, `(6, 2) -> (2, 2, 18)`,
`(7, 2) -> (2, 3, 22)`, `(8, 2) -> (3, 3, 31)`, `(10, 3) -> (4, 4, 50)`.
Every game ends with a winner within the horizon. There is no timeout and no
draw.

**Observation** of the player to act, all players relative to it (relative
index `0` is itself and relative index `j` the player `j` seats after it, for
both the player axes and the players a field names), with `n = num_agents`.
The fields, in this order, flattened in row-major order:

1. Own role, one-hot (3): villager, werewolf, seer.
2. Phase, one-hot (3).
3. Day index, one-hot (`num_nights`).
4. Deaths (`n x (num_days + num_nights - 1)`): per player, first `num_days`
   bits "killed in night `d`" for `d = 0 .. num_days-1`, then
   `num_nights - 1` bits "voted out on day `d`" for `d = 0 .. num_nights-2`.
   A living player has all zeros. (These are the deaths a player can still
   act after: a kill in a night with index `num_days` and a vote on a day
   with index `num_nights - 1` end the game.)
5. Revealed roles, **only if `reveal_roles=True`** (`n x 3`; the field is
   absent otherwise): per player, the one-hot of its role (villager,
   werewolf, seer) if field 4 shows it as voted out, all zero otherwise (a
   living player, a player killed at night).
6. Seer results (`n x 2`): per player `[checked and not a werewolf, checked
   and a werewolf]`; all zero for an unchecked player and for every player
   unless the observer is the seer.
7. The pack, **only if `num_werewolves >= 2`** (`2n`; the field is absent
   with one werewolf), all zero unless the observer is a werewolf: first the
   `n` entries of the other werewolves, then the `n` entries of the kill
   names.
   - other werewolves (`n`): `1` for every other werewolf, alive or dead
     (`0` for the observer itself);
   - kill names (`n`): for each player, the number (a count, `0, 1, 2, ...`)
     of werewolves that have
     named it in the night of the current day index: during the night the
     names given so far (so the first werewolf to act sees zeros), during
     the day that follows all of that night's names. The names of earlier
     nights are not shown.
8. Claims (`num_days x n x 2n`): per day and claimer, `[report "j is a
   werewolf" one-hot over the named player j (n), report "j is not a
   werewolf" one-hot over j (n)]`; all zero if that player made no report
   that day.
9. First speakers (`num_days x n`): per day, one-hot of its first speaker;
   all zero for a day that has not begun (day `d` begins after night `d`).
10. Ballots, per day and voter the one-hot of the player voted for, all zero
   for a player that has not voted that day:
   - `visible_votes=False`: `(num_nights - 1) x n x n`, days
     `d = 0 .. num_nights-2`; a day's ballots are all zero until its vote
     is over (the ballots of the vote in progress are not shown).
   - `visible_votes=True`: `num_days x n x n`, days `d = 0 .. num_days-1`;
     every ballot is shown from the step after it is cast, also those of
     the vote in progress.

`obs_dim = 6 + num_nights + n (num_days + num_nights - 1) + R + 2n + P
+ 2 n^2 num_days + n num_days + n^2 B` with `R = 3n` if `reveal_roles` and
`0` otherwise, `P = 2n` if `num_werewolves >= 2` and `0` otherwise, and
`B = num_days` with visible votes and `num_nights - 1` without: 230 for the
default game, 266 for 6 players and one werewolf with visible votes, 617 and
681 for 8 players and 2 werewolves without and with visible votes, and 705
for 8 players and 2 werewolves with visible votes and revealed roles.

Every field but the observer's role, the seer's results and the pack is
public. With them the observation holds the whole of what the observer has
seen in the game, but for the kill names of earlier nights: who died when
and how, the revealed roles, every report and when it was made, the order of
speaking and every vote it has been shown.

## Simplifications

- **No natural-language discussion.** Free-form argument and persuasion are
  replaced by one discrete public channel, a seer report per day, and the
  public record of the votes.
- **Only the seer and the werewolves can make a report, and the seer's
  reports are true.** Villagers have no private information and cannot claim
  to be the seer; the seer cannot misreport a check. A werewolf can report
  anything, so a report is either the seer's truth or a werewolf's bluff.
- **One seer and no other special roles** (no doctor, hunter, witch, ...).
  The default game has one werewolf and therefore no werewolf team play;
  `num_werewolves` adds it.
- **The werewolves agree on the kill by naming players in turn**, a later
  werewolf seeing the earlier names, with a random choice among the players
  named most often instead of a discussion.
- **Votes are cast in turn**, hidden until the vote is over by default;
  `visible_votes` shows each ballot as it is cast, so that an early vote can
  sway the later ones.
- **Vote ties are broken by uniform random noise**, not by a revote, PK
  (player-kill) speech round, or "no elimination" rule as in some rulesets
  (e.g. Wolfcha's tied-players revote). Every day eliminates a player.
- **Roles are not revealed** at death by default; `reveal_roles` shows the
  role of every player voted out (never that of a player killed at night),
  so that a report about that player can be checked.
- **Reward structure is a simple terminal team-outcome signal** (`+10`/`-10`
  split strictly along werewolf-vs-human lines), with no shaping for
  individual actions (e.g., no bonus for a correct vote).
