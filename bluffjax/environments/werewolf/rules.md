# Werewolf

## Sources


- [Werewolf Game Rules - Wolfcha](https://www.wolf-cha.com/guides/werewolf-rules)
- [Mafia (party game) - Wikipedia](https://en.wikipedia.org/wiki/Mafia_(party_game))


## Objective

Werewolf is a hidden-role social deduction game played in alternating **night** and **day** rounds by two hidden teams:

- **Villager team** (villagers, doctor, seer): win by identifying and eliminating (via day vote) every werewolf before the werewolves eliminate or outnumber them.
- **Werewolf team**: win by secretly killing villager-team members at night until werewolves equal or outnumber the remaining players.

Players do not know each other's roles at the start except werewolves, who know their fellow werewolves.

## Setup

A standard game seats a mix of ordinary villagers plus a handful of special roles:

- **Werewolves** - the informed minority; they know each other's identities and act as a team at night to kill one player per night.
- **Doctor** (a.k.a. healer) - a villager-team special role who may protect one player per night from the werewolves' kill.
- **Seer** (a.k.a. detective/fortune-teller) - a villager-team special role who may secretly investigate one player per night to learn whether they are a werewolf.
- **Villagers** - ordinary villager-team players with no special night action; they participate only in day discussion/voting.

Each day, all surviving players discuss and vote to eliminate one suspected werewolf.

## Gameplay

**Night phase.** All players "sleep" (are inactive) except those with a role action, who act in turn, each privately:
1. The doctor picks a player to protect from the werewolves' kill that night.
2. The werewolves collectively choose one victim to kill.
3. The seer picks a player to investigate and privately learns whether that player is a werewolf.

If the werewolves' chosen victim matches the doctor's protected player, the
victim survives; otherwise they die and are revealed as dead at the start of
the next day.

**Day phase.** Surviving players discuss openly (accusing, defending,
sharing seer information, etc.), then hold a vote. The player with the most votes is eliminated (executed) and their role is typically revealed. Tied votes are commonly resolved by revote, discussion round, or random tiebreak depending on house rules.

**Win conditions.** The game alternates night -> day -> night -> ... until either:
- All werewolves have been eliminated (**villager team wins**), or
- Werewolves equal or outnumber the remaining players (**werewolf team wins**).

## Environment Rules

**Players and roles.** `Werewolf(num_agents=8, num_werewolves=2)` (the
defaults): `num_werewolves` werewolves, exactly 1 doctor, 1 seer, and
`num_agents - 2 - num_werewolves` villagers (4 by default). The doctor, the
seer and the villagers are the *humans* (the villager team). The roles are
dealt uniformly at random to the player indices every episode. A
configuration needs `num_werewolves >= 1` and more humans than werewolves
(`2 * num_werewolves < num_agents`); otherwise the constructor raises.
Werewolves know each other; nobody else knows any role but their own.

**Phases.** A game cycles `NIGHT -> CLAIM -> ACCUSE_1 -> ACCUSE_2 -> VOTE ->
NIGHT -> ...` until a team has won. `state.phase` and the observation's phase
one-hot (5) use these values:

| Phase | Value | Who acts, in what order | Legal actions |
|---|---|---|---|
| `PHASE_NIGHT` | 0 | the living doctor, seer and werewolves, in `night_order` | a target (no no-op) |
| `PHASE_CLAIM` | 1 | every living player, once, in seat order from the day's first speaker | a claim or no claim |
| `PHASE_ACCUSE_1` | 2 | the same | another living player, or pass |
| `PHASE_ACCUSE_2` | 3 | the same | another living player, or pass |
| `PHASE_VOTE` | 4 | the same | another living player (no pass) |

Dead players never get a turn.

**Turn order.** The player index is only an internal ordering. At reset the
first speaker of the first day is drawn uniformly at random, and the night
order is `night_order = [doctor, seer, werewolf_0, ..., werewolf_{k-1}]`, the
werewolves in an order drawn at reset. Each day's first speaker is the first
living player at or after the seat after the previous day's first speaker
(for the first day, at or after the drawn one); the claim, both accusation
rounds and the vote all go round the living players in seat order from it.
At night the living night actors act in `night_order`.

**Actions.** One discrete action space, `num_actions = 3n + 2` (26 for
`n = num_agents = 8`). Players are named by a *relative* index `j`: the
player `j` seats after the acting player (`0` is itself).

| Actions | Meaning | Legal in |
|---|---|---|
| `0 .. n-1` | target `j`: protect / check / attack at night, accuse, vote | night, accuse, vote |
| `n .. 2n-1` | claim "I am the seer and player `j` is a werewolf" | claim |
| `2n .. 3n-1` | claim "I am the seer and player `j` is not a werewolf" | claim |
| `3n` | claim "I am the doctor" | claim |
| `3n + 1` | no-op: no claim (claim phase), pass (accuse phases) | claim, accuse |

`get_avail_actions` gives the legal actions of the player to act (none once the
game is over):

- **Doctor (night):** any living player, itself included, to protect.
- **Seer (night):** any other living player, to check. `seer_results[target]`
  becomes `+1` if that player is a werewolf and `-1` otherwise (`0` =
  unchecked). The results are kept for the whole game.
- **Werewolf (night):** any living human, to attack (never itself or another
  werewolf). Each living werewolf picks one.
- **Claim:** a seer claim about any *other living* player (either report),
  the doctor claim, or no claim. Any player may make any claim, true or
  false; the env never checks a claim. A claim replaces the player's previous
  one; no claim keeps it. Every player's latest claim is public and stays so
  after the player dies.
- **Accuse (each round):** any other living player, or pass. Accusations are
  public and have no effect on the vote count.
- **Vote:** any other living player.

**Night resolution** (on the last living night actor's step). The victim is
the living werewolves' most picked target, ties broken uniformly at random;
it dies unless it is the player the doctor protected (the doctor can save
itself). A dead doctor or seer simply doesn't act.

**Vote resolution** (on the last vote). The player with the most votes is
eliminated, ties broken uniformly at random. Every living player votes, so
somebody is always eliminated. The eliminated player's role is **not**
revealed. The day's votes become public (the observation's last votes) once
the vote is over.

**Winning and rewards.** After every night and every vote: the humans win if
no werewolf is alive; the werewolves win if the living werewolves are at
least as many as the living humans. The game ends at once; every player of
the winning team gets `+10` and every player of the losing team `-10` on that
step, alive or not. All other rewards are `0`.

**Episode length.** Every vote eliminates a player, and a day starts only
with `A >= 3` living players (otherwise a team has already won), so a game
has at most `n - 2` days, each preceded by one night. A day with `A` living
players takes `4A` steps (a claim, two accusations and a vote each) and a
night at most `2 + num_werewolves`. Hence every game ends with a winner
within

    horizon = sum_{A=3..n} 4A + (n - 2)(2 + num_werewolves) = (n - 2)(2n + num_werewolves + 8)

steps (`max_game_length`; 156 for 8 players and 2 werewolves), which the env
reports as `env.horizon`. There is no timeout and no draw.

**Observation** of the player to act, all players relative to it (index 0 is
itself, for both the player axes and the players a field names), with
`n = num_agents`; `obs_dim = 9 + 6n + 5n^2` (377 for `n = 8`):

1. Own role, one-hot (4): villager, werewolf, doctor, seer.
2. Phase, one-hot (5).
3. Living players (`n`).
4. Werewolf teammates (`n`): the other werewolves, all zero unless the
   observer is a werewolf.
5. Seer results (`3n`): per player a one-hot of `{-1, 0, +1}` (human,
   unchecked, werewolf); all zero unless the observer is the seer.
6. Latest claims (`n x (2n + 1)`): per claimer, `[doctor claim, seer claim
   "j is a werewolf" one-hot over j (n), seer claim "j is not a werewolf"
   one-hot over j (n)]`; all zero if it has made no claim.
7. Accusations (`2 x n x n`): `[round, accuser, accused]` of the current day
   (during the night, of the day before; cleared at the start of each day).
8. Last votes (`n x n`): `[voter, voted for]` of the last completed vote
   (zero before the first vote; the votes of the vote in progress are not
   shown).

## Simplifications

- **No natural-language discussion.** Free-form argument and persuasion are
  replaced by three discrete public channels: one role claim per player per
  day (with the seer's report as part of a seer claim), two rounds of
  accusations, and the public record of the last vote. Only a player's latest
  claim is shown, not its history.
- **Vote ties are broken by uniform random noise**, not by a revote, PK
  (player-kill) speech round, or "no elimination" rule as in some rulesets
  (e.g. Wolfcha's tied-players revote). Every day eliminates a player.
- **Roles are not revealed** at death.
- **Fixed, minimal role set.** Only villager/werewolf/doctor/seer exist - no
  hunter, witch, bodyguard, cupid, minion, tanner, or other special roles.
- **Reward structure is a simple terminal team-outcome signal** (`+10`/`-10`
  split strictly along werewolf-vs-human lines), with no shaping for
  individual actions (e.g., no bonus for a correct accusation or a
  successful save).
