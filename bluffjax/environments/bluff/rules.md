# Bluff / Cheat / I Doubt It — Rules

This document describes (1) the real-world card game this environment is modeled
after, and (2) the exact game mechanics implemented in `bluff.py`, so that the
differences between the two are explicit.

## References
- Parlett, David. *The A-Z of Card Games*. Oxford Paperback Reference. Oxford: Oxford University Press, 2004. ISBN 978-0-19-860870-7.
- [Cheat / I Doubt It — pagat.com](https://www.pagat.com/beating/cheat.html)


## Objective

Be the first player to get rid of every card in your hand.

## Setup

- A standard 52-card deck (no jokers) is normally used for up to 6 players.
- The deck is shuffled and dealt out as evenly as possible to all players (any remainder cards are added to the central pile).
- Players keep their hands hidden from each other, though hand sizes are visible.

## Gameplay

Play proceeds clockwise in rounds. Each round:

1. **Claim.** The active player announces a rank and a quantity (e.g. "two
   Sevens") and places that many cards face-down on the central pile. In the
   classic variant, the announced rank must be the next rank up from
   the previous round's rank (Ace, 2, 3, ..., King, Ace, ...); players are free
   to lie about whether their face-down cards actually match the announced rank.
2. **Challenge.** Any other player who suspects a lie may call "Cheat!" or 
   "I doubt it!" before the next player plays. The challenged cards are then 
   revealed to everyone.
3. **Resolution.** If the revealed cards do *not* all match the claimed rank,
   the claim was a lie and the player who made it must take the entire pile
   into their hand. If the cards *do* match, the challenge was wrong and the
   challenger takes the entire pile instead. The loser of a challenge starts
   the next round.
4. **No challenge.** If nobody challenges before the next play, the cards stay
   on the pile (uninspected) and play simply continues to the next player /
   next rank.
5. **Game end.** The first player to empty their hand (and not be forced to
   take back the pile as a result of a challenge on that final play) wins.


## Environment Rules

### Default configuration: `num_agents=3`, `num_decks=1`, `num_ranks=13`, `num_suits=4`, `horizon=100` (a single standard 52-card deck, no jokers, 3 players). The training configs (`bluffjax/examples/bluff/`) use 4 players, 7 ranks and `horizon=5000`.

**Setup.** The deck is shuffled and dealt in equal shares to the players. The
`deck_size % num_agents` leftover cards start face down in the central pile. A
starting player is chosen uniformly at random.

**Claims.** A claim is "k cards of rank r", with k from 1 to 4. The claimant
puts k cards from their hand face down on the pile; they may be of any ranks
(bluffing is unrestricted at the card level, but the number of cards is
always exactly k). The claimed rank is:
- on a **free lead** (the first claim of the game and the first claim after
  every challenge): any rank, named by the claimant;
- otherwise: one rank above the previous claim's rank (King wraps to Ace).

A claim takes several steps of the claimant:
- **Phase 0 (free leads only): name the rank.**
- **Phase 1: build the claim.** Each step puts one card of the hand on the
  pile, or stops. The first step must put a card down. The claim is complete
  when the claimant stops, and without a stop after the 4th card or after
  the claimant's last card. Its size is the number of cards put down.

**Challenges (phase 2).** Starting with the player after the claimant, each
other player in turn order chooses to challenge or pass, one step each:
- The **first** challenge resolves the claim: the claimed cards are turned
  over for everyone to see. If they are all of the claimed rank, the
  **challenger** takes the whole pile into their hand; otherwise the
  **claimant** does. The pile is then empty and the winner of the challenge
  makes the next claim, a free lead.
- If everyone passes, the cards stay on the pile and the next player in turn
  order makes the next claim, at the next rank up.

**Going out.** A player goes out when they have no cards left once their
claim has been resolved: nobody challenged it, or the challenge failed. A
player caught lying on their last cards picks up the pile and play goes on.

**End of the game.** The game ends when a player goes out (`done` and
`absorbing` are set). A game still going after `horizon` environment steps
(the step limit) is cut off: `done` without `absorbing`, no outcome and no
reward. A player who goes out on the last step has gone out.

**Rewards.** Zero-sum and paid only on the step a player goes out. Player i gets
`1 - num_agents * (cards in i's hand) / (cards in all hands)`: +1 for the
player who went out, 0 for a player holding an equal share of the cards left
in hands, and less the more cards a player holds (at worst
`1 - num_agents`). The pile's cards count for nobody. Every other step pays 0.

**Actions.** `2 * num_ranks + 3`, each decision with its own indices: name
the rank at offset a (`[0, R)`), put down a card of rank offset a - R
(`[R, 2R)`), stop (`2R`), challenge (`2R + 1`), pass (`2R + 2`).

**Ranks are relative.** Rank-indexed actions and observation blocks are
rotated so that offset 0 is the reference rank (the rank being claimed, or
after a challenge the rank that was challenged; before the first claim of the
game, absolute ranks). The full observation layout, with what each player
records of the cards seen entering the other hands, is documented in
`bluff.py`.

## Simplifications vs. the Standard Game
- **Scoring by cards left.** The standard game only has a winner; here the
  others are also scored by their share of the cards left in hands.
- **Step limit.** A game is cut off after `horizon` steps, without an outcome.
- **No lying about quantity.** The player always plays exactly as many
  physical cards as they claimed to play; the only bluffing dimension is
  *rank*, not *count* (some real-world variants also allow miscounting).
- **Single challenger resolves the round.** Potential challengers are polled
  once, sequentially, in fixed turn order starting after the player who just
  moved; the first to challenge immediately resolves it.
  Players later in that order never get an independent chance to challenge the
  same play. This differs from the free-for-all nature of real-world
  "anyone can call it out" play.
- **No jokers or wildcards**, and no support for descending/repeating rank
  variants — only the fixed-increment ascending sequence described above.
- **Uneven deal leftover seeds the pile, not a player's hand.** With the
  default 3 players and a 52-card deck, `52 // 3 = 17` cards go to each player
  and the 1 remaining card starts already sitting in the central pile before
  any round is played.
