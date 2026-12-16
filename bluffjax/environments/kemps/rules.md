# Kemps

## Sources

- Parlett, David. *The A-Z of Card Games*. Oxford Paperback Reference. Oxford: Oxford University Press, 2004. ISBN 978-0-19-860870-7.
- Pagat.com, ["Rules of Card Games: Kemps"](https://www.pagat.com/commerce/kemps.html)
- Bicycle Cards, ["Kemps"](https://bicyclecards.com/how-to-play/kemps/)

## Objective

Each player is partnered with the player seated across the table. A team wins
a hand by either (a) collecting four cards of one rank and covertly signalling
this to the partner, who then calls out "KEMPS", or (b) noticing that an
opponent holds four of a kind and calling "STOP KEMPS" first.

## The card game

Four players in two teams, a standard deck, four cards face down to each
player and four face up in the centre. Play is simultaneous and unstructured:
any player may pick up one of the centre cards and discard a card from the
hand, always keeping four. Once nobody wants the centre cards they are
discarded and four fresh cards are dealt. A player who holds four of a kind
tries to flash the team's signal to its partner without the other team
noticing. The partner calls "KEMPS!": if the hand really is four of a kind the
team wins the round, if not the other team does. Any player may instead call
"STOP KEMPS!" on suspicion that an opponent holds four of a kind; whichever
side was wrong loses. The hand ends the moment a call is resolved.

## Environment rules

### Default configuration: `num_teams=2`, `num_ranks=8`, `num_pregame_steps=1`, `pregame_vocab=4`, `comm_dim=4`, `call_about="partner"`, `sweep_after=3`, `step_limit=100`.

- **Players**: `num_teams` teams of two partners, one or two. With two teams
  partners sit opposite each other: seat `i`'s partner is seat `i + 2` (mod
  4), team 0 is seats {0, 2} and team 1 seats {1, 3}. Both partners are paid
  the same reward.
- **Deck**: `num_ranks` ranks of four suits (32 cards by default). Suits never
  matter, so the state counts cards by rank.
- **Deal**: four cards to each player, four face up to the centre; the rest
  is the stock (12 cards by default). The deal is made at reset but hidden
  from every observation until the pre-game steps are over.
- **Steps**: all players act at every step. A hand opens with
  `num_pregame_steps` pre-game steps; then signal steps and game steps
  alternate, starting with a signal step (without a signal channel,
  `comm_dim=0`, every step after the pre-game is a game step).
- **Player order**: at every step the env draws a uniformly random
  permutation of the seats. The first player in it gets a card that several
  want (the others' swaps then do nothing), and the first declaration is the
  one that counts. There is no start player. Swaps are carried out one
  player at a time in that order: a player's groups are those of the start
  of the step, and its swap goes through if the centre holds a card of the
  wanted rank when its turn comes (one that an earlier player has just put
  down counts).
- **Pre-game step**: each player sends one of `pregame_vocab` tokens. Tokens
  are private to the pair: a player's observation holds its own tokens and
  its partner's for the whole hand, never an opponent's. The env deals no key
  and gives tokens no meaning.
- **Signal step**: each player emits one of `comm_dim` public symbols. The
  env gives the symbols no meaning. Each player's latest symbol stays in
  every player's observation until the next signal step.
- **Game step**: each player swaps one card of its hand for one card of the
  centre, passes, or declares KEMPS or STOP KEMPS.
- **KEMPS** claims that the caller's partner holds four of a kind
  (`call_about="partner"`) or that the caller does (`call_about="self"`).
  **STOP KEMPS** (two teams only) claims that a player of the other team
  does. A declaration ends the hand: the caller's team gets +1 if the claim
  is right and -1 if it is wrong, and the other team, if there is one, the
  opposite (zero-sum). KEMPS and STOP KEMPS have equal standing: the first
  declaration in the player order counts, whatever its type. Hands are judged
  as they are at the start of the step; no swap of that step is carried out.
- **Sweep**: when every player passes, and in any case after `sweep_after`
  game steps on the same centre, the four centre cards (as they are after the
  step's swaps) are swept: four cards drawn at random from the stock are
  dealt to the centre and the swept cards take their places in the stock. No
  card ever leaves the hand, so every rank can always make four of a kind and
  the stock never runs out.
- **End**: a declaration, or `step_limit` game steps without one (no score).
  A hand always ends by itself: it is never cut off, `done` and `absorbing`
  coincide. The horizon is `num_pregame_steps + 2 * step_limit` env steps (201
  by default; `num_pregame_steps + step_limit` without a signal channel).

Why the cards come back and the limit is hidden: with one deal of the stock,
or with the steps left in the observation, partners can work out from the
cards that are gone or from the timing of each other's passes when both hold
four of a kind, and win without signalling. The limit is long and only bounds
a hand. What presses a team is the other team, which may complete a hand or
call STOP KEMPS first. A pair alone is not pressed: greedy collectors hold a
four of a kind in 82% of a pair's hands after 10 game steps, and both
partners hold one in 99.7% after 40, so a pair that waits can call without
being told.

## The curriculum's rungs

The game is the same at every setting of `num_teams` and `call_about`, with
the same observation and action sizes, so a network trained at one setting
can go on at another.

| Rung | Setting | What has to be learned |
|---|---|---|
| Solo | `num_teams=1, call_about="self"` | Collect four of a kind and call KEMPS on one's own hand. |
| Pair | `num_teams=1, call_about="partner"` | Tell the partner with a public symbol, and call KEMPS on the partner's symbol. |
| Full | `num_teams=2, call_about="partner"` | Win the race against another pair that reads the symbols and may call STOP KEMPS. |

The curriculum (`bluffjax/examples/kemps/config_gated_curriculum.yaml`)
plays the solo and the pair rung with a short step limit, at which a pair
that waits wins far fewer hands than one that tells.

With one team the opponents' part of the observation is all zeros and STOP
KEMPS is never legal. `comm_dim=0` removes the channel: the control for
whether a result needs the symbols.

## Groups

Observations and actions never name a rank. A **group** is the cards of one
rank in a hand or in the centre; four cards make at most four groups.

- A hand's groups are listed from the least valuable: the fewest cards held,
  then the fewest cards of that rank in the centre.
- The centre's groups are listed, for each observer, from the most useful:
  the most cards of that rank the observer holds, then the most cards of that
  rank in the centre.

Remaining ties are broken by rank index. Tied groups look exactly the same to
the player, so the observation does not depend on it. Three aces and three
jacks therefore give the same observation, and four of a kind is always "hand
group 0 has four cards": value 3 of the observation is 1 exactly then.

## Actions: `Discrete(19 + comm_dim + pregame_vocab)`, 27 by default

| Actions | Meaning | Legal |
|---|---|---|
| `4 * i + j`, 0-15 | Swap: give one card of hand group `i`, take one card of centre group `j` | Game step; both groups exist and are of different ranks |
| 16 | Pass | Game step |
| 17 | KEMPS | Game step |
| 18 | STOP KEMPS | Game step, two teams |
| `19 + s` | Symbol `s` | Signal step |
| `19 + comm_dim + m` | Pre-game token `m` | Pre-game step |

Action 0 is "give my least valuable card for the most useful centre card".
Declarations are always legal at a game step: masking a call on the hidden
hands would leak them. An action outside the step type's range counts as no
token, no symbol or a pass.

## Observation: 94 values by default, all 0 or 1, relative to the observer

| Part | Size | Content |
|---|---|---|
| Hand groups | 4 x 8 | Cards held (one-hot 1-4), cards of that rank in the centre (one-hot 0-3) |
| Centre groups | 4 x 8 | Cards in the centre (one-hot 1-4), cards of that rank held (one-hot 0-3) |
| Centre clock | `sweep_after` | Game steps already played on this centre (one-hot) |
| Step type | 3 | Pre-game, signal or game step next |
| Pre-game tokens | 2 x `num_pregame_steps` x `pregame_vocab` | The observer's tokens, then its partner's (zeros before they are sent) |
| Symbols | 4 x `comm_dim` | The latest symbol of the observer, its partner, and the two opponents in seat order after the observer (zeros before the first, and for the opponents with one team) |

A missing group is all zeros; the first three parts are all zeros at pre-game
steps. Nothing shows another player's hand, the steps left, or anything a
player sent or saw earlier.

## Simplifications vs. the card game

- **The signal channel is public and explicit, not a hidden gesture.** Every
  symbol appears in every player's observation. What can be hidden is its
  meaning: partners agree on a secret before the deal through the private
  pre-game tokens (in the card game, partners agree on their signal away from
  the table), and a symbol keyed on that secret is readable by the partner
  only. With self-play and one shared network any fixed convention is known
  to the opponents too, so the tokens have to be unpredictable for a secret
  to exist.
- **Signals have their own steps**, one before every game step, and every
  player must emit a symbol there.
- **A swap moves exactly one card.**
- **"First to touch it" is a random player order per step.**
- **Swept cards return to the stock, and a hand has a step limit** (see
  above).
- **Cards are seen by group, not by rank**, which leaves the game's strategy
  unchanged (ranks are interchangeable) and spares a learner the symmetry.

## Reference players and metrics

`bluffjax/agents/kemps_heuristic.py` has the scripted players a learner is
measured against (greedy collecting; symbol 1 for four of a kind, shifted by
the sender's pre-game token when keyed; optionally STOP KEMPS on an
opponent's public "four of a kind"). `bluffjax/metrics/kemps.py` defines the
metrics logged under `game/` in training. `bluffjax/examples/kemps/` has the
curriculum's training and evaluation scripts.
