# Five Card Draw - Rules

## Sources

- [Pagat.com: Five Card Draw Poker](https://www.pagat.com/poker/variants/5draw.html) - fetched 2026-07-27
- [PokerStars: Five Card Draw](https://www.pokerstars.com/poker/games/draw/) - fetched 2026-07-27


## Objective

Win chips by holding the best five-card poker hand at showdown, or by being
the last player left after all opponents fold.

## Setup

- Standard 52-card deck, no jokers/wild cards.
- Traditionally any number of players; modern casino/online versions (e.g.
  PokerStars) are typically short-handed with a dealer button and blinds.
- Forced bets: home games use an ante from every player; casino/online play
  uses a small blind + big blind posted by the two seats left of the button.
- Each player is dealt five private cards, face down, one at a time.

## Gameplay

1. **Pre-draw betting round.** Action starts left of the big blind (or the
   dealer, in ante games). Players fold, check/call, or bet/raise in turn.
   The round ends once all live players have matched the current bet.
2. **The draw.** Starting left of the button, each player discards some
   number of cards and receives that many replacements from the deck. A
   player may discard zero ("standing pat"). House rules vary: many home
   games cap discards at three (four if showing an ace); other rule sets
   (e.g. PokerStars) allow discarding and replacing all five. If the deck
   runs short, discards are reshuffled to continue dealing.
3. **Post-draw betting round.** A second round follows the draw, again
   starting from the first live player after the button; betting limits
   often double vs. round one in fixed-limit games.
4. **Showdown.** Remaining players reveal hands (usually starting with the
   last aggressor); best hand wins, ties split the pot equally. If only one
   player remains at any point, they win the pot uncontested, no showdown.
5. **Standard hand ranking** (best to worst): straight flush (royal flush =
   ace-high case), four of a kind, full house, flush, straight, three of a
   kind, two pair, one pair, high card. Can be played limit, pot-limit, or
   no-limit depending on house rules.

## Environment Rules

The module docstring of `five_card_draw.py` is the reference; this section restates it.

**Parameters:** 2 to 10 players (`num_agents`, default 2), equal stacks of
`init_chips=100`, blinds of 1 and 2, `horizon=100_000` (an env-level step
cap; a hand ends long before it). One hand per episode, no bankroll across
hands.

**Seats.** The small blind is drawn uniformly at random every hand and the
next player posts the big blind (both credited to `chips_in` and
`round_raised` in `reset()`). Heads-up the small blind is the dealer; with 3
or more players the dealer sits just before the small blind.

**Stages** (`state.stage`): `0` = pre-draw betting, `1` = draw, `2` =
post-draw betting.

- Pre-draw betting starts with the player after the big blind
  (`(small_blind_idx + 2) % num_agents`; heads-up that is the small blind).
- The draw goes one player at a time, starting with the first player still
  in the hand after the dealer (heads-up the big blind, otherwise the small
  blind). Every player still in draws, all-in players included.
- Post-draw betting starts with the first player after the dealer who can
  still bet. If fewer than two players can bet (the others are all-in), the
  hand goes to showdown right after the draw.
- A betting round ends once every player who can still bet (not folded, not
  all-in) has acted since the last raise.

**Action space is `Discrete(37)`:**

- **Actions 0-4 (betting; legal only in stages 0 and 2):**
  - `0` - **Check / Call.** Puts in `max_round - player_round` (0 is a
    check). Always legal.
  - `1` - **Raise half the pot.** Puts in `floor(pot / 2)` more chips, where
    `pot = sum(chips_in)` is everything put in this hand.
  - `2` - **Raise the pot.** Puts in `pot` more chips.
  - `3` - **All-in.** Puts in all remaining chips.
  - `4` - **Fold.** Always legal, also when checking is free.

  The amounts are added on top of the player's own chips in this round
  ("put in X more", not "raise to X"). A size is legal exactly when the
  player has the chips and it raises the highest bet of the round; there is
  no minimum-raise rule (see Simplifications) and no cap on the number of
  raises.

- **Actions 5-36 (draw; legal only in stage 1):** `pattern = action - 5`
  (0-31) over the player's 5 sorted cards; bit `j` (`j=0` the lowest card id)
  is `1` = keep, `0` = discard. Action `5` discards all five, action `36`
  stands pat. All 32 patterns are legal. Discards are replaced from the top
  of the stock (`shuffled_deck[deck_idx:]`).

**Running out of cards.** When the stock runs out, the discards of the
players who drew earlier are shuffled into a new stock; folded hands are not
put back. The drawing player's own discards are shuffled in only if that is
still too few cards, which can happen only with 10 players (2 cards left
after the deal).

**Observation** (`obs_dim = 67 + 7 * num_agents`, for the player to act;
seat `j` is the player `j` places after it, seat 0 is itself):

- `[0, 52)`: own cards (multi-hot; card id = `13 * suit + r`, with
  `r = 0` for the ace and `r = rank - 1` for 2 to king).
- `52`: own chips in the pot; `53`: the highest chips in the pot of any
  player (both divided by the starting stack `init_chips`, so in [0, 1];
  rewards stay in chips).
- `[54, 57)`: stage one-hot.
- `57 + 6 * j + c`: seat `j` drew `c` cards (`c = 0` to 5); all 0 for a seat
  that hasn't drawn (yet, or because it folded).
- `57 + 6 * num_agents + 5 * r + k`: betting round `r` (0 pre-draw, 1
  post-draw) has had `k` bets and raises (actions 1-3; blinds don't count),
  `k = 0` to 3, and `k = 4` for 4 or more.
- `67 + 6 * num_agents + p`: the player to act sits `p` places after the
  small blind.

**Showdown and rewards.** `_compare_five_card_hands` scores each live
player's 5-card hand with the standard 9-category ranking, kicker
tie-breaks and the A-2-3-4-5 wheel (`poker_utils.py`). The pot splits
equally among tied winners; a player left alone takes the pot without
showdown. Rewards are paid when the hand ends, in chips: chips won minus
chips put in (zero-sum).

## Simplifications

- **No jokers.**
- **Single hand per episode**, no button rotation or bankroll across hands,
  equal stacks (so no side pots).
- **A fixed menu of bet sizes, not free no-limit amounts.** A raise puts in
  exactly half the pot, the pot, or all remaining chips.
- **No no-limit minimum raise.** Any menu size that raises the highest bet
  is legal, even if the raise is smaller than the previous raise or the big
  blind. For example, heads-up with 2 and 4 in, the half-pot raise goes to 5
  (a raise of 1 over 4, where the standard minimum is 6); with three players
  and the blinds of 1 and 2 in, the first player's pot raise puts in 3
  chips, a raise to 3 (standard minimum 4). Likewise "raise the pot" puts in `pot` more
  chips, not the standard pot-sized raise (call plus the pot after the call).
- **No cap on the number of raises** beyond running out of chips.
- **Discard 0-5 cards**, no "at most 3 unless showing an ace" rule.
- **Fold is legal when checking is free.**
- **No burn card before the draw.** When the stock runs out only earlier
  drawers' discards are reshuffled (see above), not folded hands or burns.
