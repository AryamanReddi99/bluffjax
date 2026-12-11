# Kemps

## Sources

- Parlett, David. *The A-Z of Card Games*. Oxford Paperback Reference. Oxford: Oxford University Press, 2004. ISBN 978-0-19-860870-7.
- Pagat.com, ["Rules of Card Games: Kemps"](https://www.pagat.com/commerce/kemps.html)
- Bicycle Cards, ["Kemps"](https://bicyclecards.com/how-to-play/kemps/)


## Objective

Each player is partnered with the player seated across the table.
A team wins a hand by either (a) collecting four cards of one rank and
covertly signaling this to their partner, who then calls out "KEMPS", or
(b) noticing an opposing team has four-of-a-kind and calling "STOP KEMPS"
first.

## Setup

- Usually 4 players (scales up to 4-12 players / 2-6 teams of two in principle).
- A standard 52-card deck (a second deck for larger groups in some
  variants).
- 4 cards face-down to each player and 4 cards face-up in a
  row in the center.

## 4. Gameplay

Play is simultaneous and unstructured. Any player may pick
up one of the four face-up center cards and
immediately discard a card from their hand, always keeping
exactly 4 cards. Once nobody
wants the exposed center cards, they are discarded for the round and four fresh cards are dealt.

Once a player holds four-of-a-kind, they try to covertly flash their
signal to their partner without the opposing team noticing. The partner,
recognizing it, calls "KEMPS!", revealing their hand: if it really is
four-of-a-kind they win the round; if wrong, the calling team wins
instead. Any player may instead call "CAUGHT!" on suspicion that an
opponent has four-of-a-kind; the accused reveals their hand, and whichever
side was wrong loses. The hand ends the instant a call is
resolved. Some variants count to a specific number of rounds per game.

## Environment Rules

### Default configuration: `num_agents=4`, `num_ranks=13`, `num_suits=4`, `hand_size=4`, `num_pregame_steps=2`, `pregame_vocab=8`, `comm_dim=2`, `signal_history=4`, `max_game_steps=200`.

**Teams/partners.** `num_agents = n` must be even and at least 4; there are `k = n / 2` teams. Partner = `(agent_idx + k) % n`, team = `agent_idx % k`: partners sit opposite each other and every player sits between two opponents. At the default `n = 4`: team 0 = {0, 2}, team 1 = {1, 3}.

**Dealing.** The deck (`num_ranks * num_suits` cards, card `c` has rank `c // num_suits`) is shuffled at reset; `hand_size` private cards are dealt to each player, the next 4 form the face-up centre and the rest a face-down stock, drawn as the centre is refreshed. The deal is made at reset but hidden from every observation until the pre-game steps are over.

**Step types.** There are no turns: at every step all players act at once. A hand is a sequence of steps of three types, fixed by the step's index `t` (env steps since the start of the hand, `Kemps.step_type`):
- **pre-game steps**, `t < num_pregame_steps`: every player sends a private token in `[0, pregame_vocab)`;
- then **signal steps** and **game steps** alternate, starting with a signal step: `t - num_pregame_steps` even is a signal step, odd a game step. At a signal step every player emits a public signal in `[0, comm_dim)`; at a game step every player plays a game action.

Every game randomises who goes first: there is no start player, and at every step (of every type) the env draws a uniformly random permutation of the seats, the step's player order, which orders the swaps and decides which simultaneous declaration counts.

**Action encoding.** One `Discrete(num_actions)` space for all step types, in disjoint ranges:
- `[0, num_game_actions)`, game actions, `num_game_actions = num_ranks^2 + 1 + k`:
  - `a < num_ranks^2`: **swap**, `lose_rank = a // num_ranks`, `gain_rank = a % num_ranks`: put the hand's card of `lose_rank` with the lowest card id into the centre and take the centre's card of `gain_rank` with the lowest card id (both chosen before either moves) (`lose_rank == gain_rank` is a legal, pointless swap);
  - `a == num_ranks^2` (`action_noop`): **NOOP**;
  - `a == num_ranks^2 + 1` (`action_kemps`): **KEMPS**, claims that the caller's partner holds four of a kind;
  - `a == num_ranks^2 + 1 + d`, `d = 1..k-1`: **STOP KEMPS d** (CAUGHT), claims that a player of the team of the player `d` seats after the caller (seats `i + d` and `i + d + k`) holds four of a kind. With two teams there is one, `d = 1`, against the opposing team.
- `[signal_offset, signal_offset + comm_dim)`, `signal_offset = num_game_actions`: signal `a - signal_offset`;
- `[pregame_offset, pregame_offset + pregame_vocab)`, `pregame_offset = signal_offset + comm_dim`: pre-game token `a - pregame_offset`.

Pre-game tokens and signals have separate ranges so that the two vocabularies can differ in size and a network never confuses a private token with a public signal.

**Legal actions** (`get_avail_actions`): only the range of the current step type, and none once the hand is over. Pre-game step: every token. Signal step: every signal. Game step: a swap is legal iff the hand holds a card of `lose_rank` and the centre one of `gain_rank`; NOOP, KEMPS and every STOP KEMPS are always legal (anyone may call at any time; masking calls on the hidden hands would leak them). An action outside the step type's range (masked, so never sampled from a masked policy) counts as no token at a pre-game or signal step and as NOOP at a game step.

**Pre-game steps.** Each player's token is recorded; nothing else changes. Pre-game tokens are private to the pair: a player's observation holds its own tokens and its partner's, for the whole hand, and never an opponent's. The environment deals no key and gives no meaning to tokens or signals; any convention (for example signals keyed on the pair's tokens) has to be learned.

**Signal steps.** Each player's signal is pushed onto its signal history (the last `signal_history` signals); nothing else changes. Signals are public: every player sees every player's history.

**Game steps.** If nobody declares and not everyone chose NOOP, swaps are applied one player at a time in the step's player order; a swap that is no longer possible when its turn comes (another player took the card) does nothing. If *every* player chose NOOP, the centre is swept and 4 new cards dealt from the stock; if the stock can't supply 4 more, the hand ends in a scoreless draw (Real Deal). If any player declared KEMPS or STOP KEMPS, no swap happens: the declaration is resolved and the hand ends.

**Declaration resolution.** Only one declaration counts: that of the first declarer in the step's player order, whatever the type (KEMPS and STOP KEMPS have equal standing). It is judged on the hands at the start of the step (that step's swaps don't happen). The losing team gets a letter:
- **KEMPS**: right if the caller's partner holds four of a kind; then every other team gets a letter, otherwise the caller's team.
- **STOP KEMPS d**: right if either player of the accused team holds four of a kind; then the accused team gets the letter, otherwise the caller's team.

**Rewards.** With letters `l_t` in {0, 1} for each team, team `t` gets `k / (k - 1) * (mean(l) - l_t)`, paid to both partners at the step that ends the hand: zero-sum, `+1` for the winners and `-1` for the losers with two teams. All other steps give 0 to everyone.

**End of a hand, truncation.** A hand ends (`done`, and `absorbing` for every player) on a resolved declaration or a Real Deal. A hand that reaches `max_game_steps` game steps without ending is **truncated**: `done` with reward 0 for everyone but *not* absorbing, so that learners bootstrap instead of treating the cut as a draw outcome. The horizon in env steps is `num_pregame_steps + 2 * max_game_steps` (`env.horizon`, 402 by default); the step that reaches it is always a game step, so a hand has at most `max_game_steps` game steps whatever the number of pre-game steps. A declaration or Real Deal at the last game step is a true end (absorbing). `env.step` resets automatically when `done`.

**Observations** (`obs_from_state`, shape `(n, obs_dim)`, relative to the observer). Concatenation of:
1. own hand, `deck_size` binary (all zeros at pre-game steps);
2. the 4 centre cards, `deck_size` binary, public (all zeros at pre-game steps);
3. the type of the next step, one-hot over (pre-game, signal, game);
4. the pair's pre-game tokens, `(2, num_pregame_steps, pregame_vocab)` one-hot: row 0 the observer's own tokens, row 1 its partner's; all zeros for pre-game steps not yet taken;
5. the signal histories, `(n, signal_history, comm_dim)` one-hot: row `j` is the player `j` seats after the observer (row 0 the observer, row `k` the partner), column 0 the latest signal step; all zeros before a player's first signal.

`obs_dim = 2 * deck_size + 3 + 2 * num_pregame_steps * pregame_vocab + n * signal_history * comm_dim` (171 by default) and `num_actions = num_ranks^2 + 1 + k + comm_dim + pregame_vocab` (182 by default).

## Simplifications vs. the standard real-world game

- **The signal channel is public and explicit, not a hidden gesture.** In
  the real game, catching a signal is a perception problem - a covert,
  deniable gesture opponents must actually notice. Here every signal appears
  in *every* player's observation; the raw value is never hidden from
  opponents, so there is no "the other team failed to notice" outcome. What
  can be hidden is its *meaning*: partners agree on a secret before the deal
  through the private pre-game tokens (in the real game, partners agree on
  their signal away from the table), and a signal keyed on that secret is
  readable by the partner only. With self-play and one shared network, any
  fixed convention is known to the opponents too, so the pre-game tokens
  have to be unpredictable for a secret to exist.
- **Signals have their own steps.** A signal step precedes every game step,
  and every player must emit a signal there (there is no "no signal"
  option), rather than the real game's free signalling at any moment.
- **Swap moves exactly one card at a time**; some real-world descriptions
  allow taking multiple center cards in one move.
- **"First to touch it" is replaced by a random per-step player order.**
- **Hands are cut off** after `max_game_steps` game steps (a truncation, not
  an outcome of the game).
