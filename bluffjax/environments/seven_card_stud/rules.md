# Seven Card Stud - Rules

## Sources

- [Seven Card Stud - poker rules, pagat.com](https://www.pagat.com/poker/variants/7stud.html)
- [Seven-Card Stud Rules - PokerNews](https://www.pokernews.com/poker-rules/seven-card-stud.htm)


## Objective
 
Seven Card Stud is a fixed-limit, non-community-card poker game. Each player is dealt seven private cards over five betting rounds (some face down, some face up). At showdown, each player forms the best possible 5-card poker hand out of their 7 cards; the best hand (or last player remaining after all others fold) wins the pot.

## Setup

- **Deck**: standard 52-card deck, no community cards, no burn cards.
- **Players**: no fixed limit in the standard game, though heads-up (2 players) and short-handed tables are common; a maximum of 7 players can be dealt a full 7 cards from a single 52-card deck.
- **Ante**: every player posts a small mandatory ante before any cards are dealt.
- **Initial deal ("3rd street")**: each player receives two cards face down (hole cards) and one card face up (the "door card").

## Gameplay

### Bring-in (3rd street)
After the initial deal, the player showing the lowest-ranked door card must post a forced "bring-in" bet, which is smaller than a full small bet. Ties among lowest cards are broken by suit rank, low to high: clubs, diamonds, hearts, spades. The bring-in player may post the minimum bring-in or "complete" (bet the full small bet); the next player, acting clockwise, may then fold, call, or raise.

### Streets and dealing
- **3rd street**: 2 down + 1 up, bring-in, first betting round.
- **4th street**: one more up card dealt to each remaining player; betting round.
- **5th street**: one more up card dealt; betting round (big bet now applies).
- **6th street**: one more up card dealt; betting round.
- **7th street ("the river")**: one final card dealt face down to each remaining player; final betting round; showdown follows.

By 7th street each surviving player has 7 cards: 3 hidden (two from 3rd street, one from 7th street) and 4 exposed up cards.

### Action order
On 3rd street, action starts with the bring-in player's forced post, and betting then proceeds clockwise starting from the next player. On every subsequent street (4th-7th), the player whose exposed up cards make the best poker hand acts first (evaluated only on the visible up cards - pairs, trips, etc. count, but incomplete straights/flushes do not); action then proceeds clockwise. How ties in the best-shown hand are broken varies between rule sets; PokerKit's `FixedLimitSevenCardStud`, for example, gives the tie to the tied player in the lowest seat.

### Small bet vs. big bet
Fixed-limit stud uses two bet sizes: a small bet on 3rd and 4th street, and a big bet (double the small bet) from 5th street onward.

### Raise cap
Betting is capped at one bet plus a fixed number of raises per round (commonly three or four, house-dependent), often uncapped once only two players remain.

### Showdown and hand ranking
Remaining players reveal their two hidden hole cards (7th street's down card stays private if the player folded or wins uncontested but is shown at a called showdown) and form the best 5-card hand out of their 7 cards, using standard poker hand rankings, best to worst:

1. Straight flush
2. Four of a kind
3. Full house
4. Flush
5. Straight
6. Three of a kind
7. Two pair
8. One pair
9. High card

Ties at showdown split the pot evenly.

## Environment Rules

The module docstring of `seven_card_stud.py` is the reference; this section restates it.

- **Players**: 2 to 16 (`num_agents`, default 2).
- **Forced bets**: every player antes `ante=0.5` in `reset()` (`chips_in` starts at `ante` for everyone). Bets are `small_bet=1` on 3rd and 4th street and `big_bet=2` from 5th street on, with at most `allowed_raise_num=4` bets, completions and raises per street.
- **Dealing**: cards come from one shuffled deck, street by street, with no burn cards. `reset()` deals 3rd street only (two face-down hole cards and a face-up door card to every player). When a betting round ends, the next street is dealt to the players still in the hand: one face-up card on 4th, 5th and 6th street, one face-down card on 7th street. Individual cards go out clockwise from the bring-in's left.
- **Running out of cards**: when the deck can't give every player still in the hand a card and keep one card for each later street, that street is dealt as a single face-up community card that all of them use. With up to 7 players this never happens; with 8 it can only happen on 7th street; with 9 or 10 it can also happen on 6th street.
- **Bring-in**: the player with the lowest door card (rank 2 low, ace high; suits break ties, clubs < diamonds < hearts < spades, i.e. `card // 13`) is the bring-in and makes the first decision of the hand. Nothing beyond the antes is posted in `reset()`. At that decision exactly two actions are legal: `call` posts the bring-in (`bring_in=0.5`, total in `ante + bring_in = 1.0`) and `raise` completes to one small bet above the ante (total in `ante + small_bet = 1.5`). The bring-in can't fold or check there.
- **3rd-street betting**: play goes clockwise from the bring-in. After a posted bring-in, the first raise completes it the same way (to `ante + small_bet`, not `bring_in + small_bet`); a completion is the street's first raise, and each later raise adds a small bet. The posted bring-in is an opening bet, so the bring-in has no option: when every other player has called it or folded, the street ends without the bring-in acting again. After a completion or raise the bring-in acts again when the action comes back to it. Nobody can check on 3rd street.
- **4th to 7th street**: the best hand showing acts first. Face-up cards are ranked by pairs, two pair, trips and quads, then high cards (straights and flushes don't count); a 7th-street community card makes it a five-card board, ranked as a poker hand. Ties go to the tied player who comes first clockwise after the bring-in. The first player checks or bets; each bet or raise adds one bet (small bet on 4th street, big bet from 5th). A street ends once every player still in has acted since the last bet or raise and matched it.
- **Actions**: `0=call` (at the bring-in's first decision: post the bring-in), `1=raise` (bet, raise or complete), `2=fold`, `3=check`. Call is legal when facing a bet and at the bring-in's first decision; raise while the street has had fewer than 4 raises; fold everywhere except the bring-in's first decision, also when checking is free; check when not facing a bet, except at the bring-in's first decision.
- **End of hand and showdown**: the hand ends when one player is left or after 7th-street betting. At a showdown every player still in has 7 cards; `_compare_hands` scores each one's best five-card hand (`_score_seven_card_hand`) and the pot is split evenly among the best hands.
- **Rewards**: paid when the hand ends, in chips (not normalised): the pot share won minus the player's own chips in (ante, bring-in, bets). Folded players lose what they put in; 0 on every other step.
- **Episodes**: one hand per episode; `step()` auto-resets when the hand is over. `horizon=100_000` is an env-level step cap, not a stud rule.

### Worked example (heads-up, default parameters)

1. `reset()`: both players ante, `chips_in = [0.5, 0.5]`, 3rd street is dealt and the player with the lower door card, the bring-in, is to act. Its legal actions are `call` (post the bring-in) and `raise` (complete).
2. If it posts the bring-in (`chips_in` of the bring-in becomes 1.0), the other player can call (to 1.0), complete (`raise`, to 1.5) or fold; it can't check. If it calls, 3rd street ends without the bring-in acting again.
3. If instead it completes (to 1.5), the other player can call, raise (to 2.5) or fold, and betting continues as usual.
4. When 3rd-street betting is over, 4th street is dealt (one face-up card each) and the better two-card board acts first (ties: the player after the bring-in, i.e. the non-bring-in player heads-up). Bets are 1 on 4th street and 2 on 5th, 6th and 7th street.
5. After 7th-street betting, the best five-of-seven hand wins the pot; each reward is the chips won minus the chips put in.

## Simplifications

- **No persistent bankroll and no stacks.** Every hand starts from the same antes; players can always afford to call and raise, so there are no all-ins or side pots.
- **Fixed raise cap of 4 regardless of the number of players.** No heads-up exception (PokerKit's `FixedLimitSevenCardStud` uses the same cap of 4).
- **No "big bet on 4th street with an open pair" option.** Small bet on 3rd and 4th street, big bet from 5th, always.
- **Best-hand-showing ties go to the first tied player clockwise after the bring-in.** There is no dealer button to break ties by position, so the bring-in, which the cards decide, takes its place and no seat index is favoured. This is the same rule as PokerKit's (lowest seat) once seats are numbered from the bring-in's left.
- **Folding is allowed when checking is free** (PokerKit allows this in cash-game mode only).
- **No burn cards.**
- **Community card when the deck runs short** (8 or more players), as described above.
