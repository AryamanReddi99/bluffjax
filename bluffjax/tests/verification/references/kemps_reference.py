"""Independent, plain-Python reference implementation of the Kemps environment described in
bluffjax/environments/kemps/rules.md.

Written only from rules.md, for differential testing against the JAX environment. Slow on purpose: every
rule is a few lines that can be read against the spec. Plain Python + numpy only.

Interface
---------
env = KempsReference(num_teams=2, num_ranks=8, num_pregame_steps=1, pregame_vocab=4, comm_dim=4,
                     call_about="partner", sweep_after=3, step_limit=100)
env.reset_from_deal(deal)               # deal: dict, see below
env.legal_actions()                     # bool (num_agents, num_actions); all False once the hand is done
env.observation()                       # float32 (num_agents, obs_dim), each row relative to its observer
rewards = env.step(actions, chooser)    # float32 (num_agents,)
env.num_agents, env.obs_dim, env.num_actions, env.horizon, env.done, env.step_type

State (all public, by rank, suits never matter):
  env.hands[i][r]   cards of rank r in player i's hand          env.centre[r]  cards of rank r in the centre
  env.stock[r]      cards of rank r in the stock                env.centre_clock  game steps played on this centre
  env.tokens[i][s]  token player i sent at pre-game step s, or None
  env.symbols[i]    player i's latest symbol, or None           env.t / env.game_steps  env / game steps played
  env.end_reason    None, "kemps", "stop_kemps" or "step_limit"

The deal
--------
deal = {"hands": [[rank, rank, rank, rank] per player], "centre": [4 ranks], "stock": [ranks of the rest]}
Ranks are ints 0..num_ranks-1. Every rank must appear exactly four times in hands + centre + stock. The
stock is a multiset: its order carries no meaning.

The chooser
-----------
`step(actions, chooser)` calls `chooser(kind, options)` for every random event of the step:
  "player_order": options = list(range(num_agents)); must return a permutation of it, the step's player
                  order (first to act first). Called once at EVERY step, of every type, before anything else.
  "sweep_draw":   called only when a sweep happens in this step; options = the current stock as a sorted
                  list of ranks (before the swept cards join it); must return the list of the four ranks
                  drawn from the stock (a sub-multiset of options). Those four cards become the new centre
                  and the swept centre cards join the stock.

Ambiguities
-----------
Points where rules.md is ambiguous or silent, and the reading chosen here. The same labels tag the code.

Seats and teams
[A1]  One team: rules.md gives the seating for two teams only. With one team there are two seats, 0 and 1,
      partners of each other. In general partner(i) = (i + num_teams) mod num_agents, team(i) = i mod
      num_teams, which is "i + 2 (mod 4)" and teams {0, 2}, {1, 3} with two teams.
[A2]  "The two opponents in seat order after the observer" (symbols block): the seats met going up from the
      observer, (i + 1) mod 4 then (i + 3) mod 4. For seat 3 that is seat 0 then seat 2, not "0, 2 sorted by
      absolute seat" (same thing here) and not "2 then 0"; for seat 2 it is seat 3 then seat 1.

Groups
[A3]  Remaining ties between groups "are broken by rank index": the LOWER rank index comes first, in the
      hand's list and in the centre's list alike (the centre list sorts its two counts descending, but the
      rank tie-break is still ascending). This never changes an observation but it does decide which rank a
      swap action moves.
[A4]  Groups are computed from the cards as they are at the start of the step (what the observation
      showed). An action's groups are turned into ranks once, before any swap of the step; a swap is then
      "give one card of rank g, take one card of rank c" and is not re-read against the changed centre.
[A5]  "Centre group j" in a swap action is group j of the acting player's own listing of the centre (the
      centre's groups are listed "for each observer").

Observation
[A6]  Order inside a hand group's 8 values: first the one-hot of cards held (index = cards - 1, so 4 values
      for 1..4), then the one-hot of cards of that rank in the centre (index = cards, 0..3). This is fixed
      by "value 3 of the observation is 1 exactly [with four of a kind]". Centre groups mirror it: first
      cards in the centre (index = cards - 1), then cards of that rank the observer holds (index = cards).
      A group that exists therefore has exactly two ones; group k of a part starts at 8 * k.
[A7]  Centre clock: one-hot of size sweep_after, index = game steps already played on the current centre
      (0 right after the deal and right after a sweep). It never reaches sweep_after because the centre is
      swept at the end of that step [A17].
[A8]  Step type one-hot: index 0 pre-game, 1 signal, 2 game, the type of the step about to be played.
[A9]  Pre-game tokens block: flattened as [who][pre-game step][token], who = observer then partner; the
      row of pre-game step s is the one-hot of the token sent at that step, zeros until it is sent.
[A10] Symbols block: flattened as [player][symbol], players = observer, partner, opponent (i + 1),
      opponent (i + 3) [A2]. Always 4 * comm_dim wide; with one team the last two rows are zeros.
[A11] Before the deal is revealed: the hand groups, centre groups and centre clock are all zeros exactly
      when the step about to be played is a pre-game step. The observation that follows the last pre-game
      step already shows the cards. Step type and tokens are shown as usual. With num_pregame_steps=0 the
      reset observation shows the cards.
[A12] Observation once the hand is done: built by the same rules from the final state. The cards are those
      left by the last step [A19] [A20], and the step type is the one that would have come next (the step
      counter advances on the last step too). rules.md does not say what a terminal observation holds.

Actions
[A13] Illegal or out-of-range actions. Pre-game step: anything but a token action is "no token" (the row
      stays zeros). Signal step: anything but a symbol action is "no symbol": the player's latest symbol is
      cleared (zeros), not kept from the previous signal step. Game step: anything that is not a legal
      game action is a pass. That covers token and symbol actions, numbers outside [0, num_actions), a
      swap whose hand group or centre group does not exist or whose two groups are of the same rank, and
      STOP KEMPS with one team. Such a pass counts as a pass for "every player passes" [A16].
[A14] Symbols are zeros before the first signal step and are otherwise untouched by game steps and sweeps:
      a symbol stays until the same player's action at the next signal step replaces (or clears) it.

Game step: order of events
[A15] Order: (1) the player order is drawn; (2) actions are read against the start-of-step cards [A4];
      (3) declarations; if there is none, (4) swaps in player order, (5) the centre clock and the game-step
      count advance, (6) sweep if due, (7) step limit.
[A16] Swaps are carried out one player at a time in the player order, each on the centre left by the
      players before it. A swap goes through if the centre still holds a card of the wanted rank when the
      player's turn comes, otherwise it does nothing. So with two cards of a rank in the centre, two
      players who want that rank both get one; and a card that an earlier player has just given to the
      centre can be taken by a later player who asked for that rank. (The other reading, in which only the
      cards lying in the centre at the start of the step can be taken, differs in that last case only.)
      The card given is always available: nobody else touches a player's hand. A swap that does nothing
      is still not a pass: "every player passes" looks at the actions chosen [A13], not at their effect.
[A17] Sweep: after the swaps the centre clock goes up by one; the centre is swept if every player passed
      at this step or the clock has reached sweep_after. The four new cards are drawn from the stock as it
      is BEFORE the swept cards join it, so a swept card cannot come straight back. The clock restarts at
      0. An all-pass sweep can happen at any clock value. With sweep_after=1 every game step sweeps.
[A18] Declarations: "four of a kind" is a hand of four cards of one rank. KEMPS is right iff the judged
      player (partner or caller, per call_about) holds it; STOP KEMPS is right iff at least one of the two
      players of the other team holds it. Only the first declaration in the player order is judged; later
      ones of the same step are ignored, whatever they are and whoever is right. Rewards: +1 to both
      players of the caller's team if right, -1 if wrong, the opposite to the other team if there is one.
[A19] A step with a declaration: the hand ends at once on the start-of-step cards. No swap is carried out
      (by anyone, including players who did not declare), the centre clock does not advance and no sweep
      happens, even if this was the centre's sweep_after-th step; "sweep_draw" is not called. The env-step
      and game-step counters do advance.
[A20] Step limit: the step_limit-th game step is played in full, including its swaps and its sweep if one
      is due ("sweep_draw" is called), and then the hand ends with zero reward. A declaration at that step
      counts as usual: the limit only ends hands "without one".
[A21] `done` is set by a declaration or the step limit only, so it is always a true end (never a cut-off);
      the hand cannot be stepped after it and legal_actions() is all False.
"""

from typing import Callable

import numpy as np

PREGAME, SIGNAL, GAME = 0, 1, 2  # step types, in the order of the observation's one-hot [A8]

HAND_SIZE = 4
CENTRE_SIZE = 4
CARDS_PER_RANK = 4
MAX_GROUPS = 4  # four cards make at most four groups
GROUP_OBS = 8  # values per group in the observation

ACTION_PASS = 16
ACTION_KEMPS = 17
ACTION_STOP_KEMPS = 18
SIGNAL_OFFSET = 19  # symbol s is action 19 + s; token m is action 19 + comm_dim + m

Chooser = Callable[[str, list[int]], list[int]]


class KempsReference:
    def __init__(
        self,
        num_teams: int = 2,
        num_ranks: int = 8,
        num_pregame_steps: int = 1,
        pregame_vocab: int = 4,
        comm_dim: int = 4,
        call_about: str = "partner",
        sweep_after: int = 3,
        step_limit: int = 100,
    ) -> None:
        assert num_teams in (1, 2)
        assert call_about in ("partner", "self")
        assert num_pregame_steps >= 0 and pregame_vocab >= 0 and comm_dim >= 0
        assert sweep_after >= 1 and step_limit >= 1
        self.num_teams = num_teams
        self.num_ranks = num_ranks
        self.num_pregame_steps = num_pregame_steps
        self.pregame_vocab = pregame_vocab
        self.comm_dim = comm_dim
        self.call_about = call_about
        self.sweep_after = sweep_after
        self.step_limit = step_limit

        self.num_agents = 2 * num_teams
        self.deck_size = CARDS_PER_RANK * num_ranks
        self.stock_size = self.deck_size - HAND_SIZE * self.num_agents - CENTRE_SIZE
        assert self.stock_size >= CENTRE_SIZE, "the stock must hold a full new centre"

        # Actions: 16 swaps, pass, KEMPS, STOP KEMPS, then the symbols, then the pre-game tokens.
        self.pregame_offset = SIGNAL_OFFSET + comm_dim
        self.num_actions = 19 + comm_dim + pregame_vocab

        # Observation: hand groups, centre groups, centre clock, step type, tokens, symbols.
        self.obs_dim = (
            MAX_GROUPS * GROUP_OBS
            + MAX_GROUPS * GROUP_OBS
            + sweep_after
            + 3
            + 2 * num_pregame_steps * pregame_vocab
            + 4 * comm_dim
        )

        # Signal and game steps alternate; without a channel every step after the pre-game is a game step.
        if comm_dim > 0:
            self.horizon = num_pregame_steps + 2 * step_limit
        else:
            self.horizon = num_pregame_steps + step_limit

        self.done = True  # until reset_from_deal

    # ------------------------------------------------------------------ seats

    def partner(self, player: int) -> int:
        return (player + self.num_teams) % self.num_agents  # [A1]

    def team(self, player: int) -> int:
        return player % self.num_teams  # [A1]

    def opponents(self, player: int) -> list[int]:
        """The players of the other team, in seat order after `player`; none with one team [A2]."""
        if self.num_teams == 1:
            return []
        return [(player + 1) % self.num_agents, (player + 3) % self.num_agents]

    # ------------------------------------------------------------------ step types

    def step_type_at(self, t: int) -> int:
        """Type of env step number t (0 = the first step of the hand)."""
        if t < self.num_pregame_steps:
            return PREGAME
        if self.comm_dim == 0:
            return GAME
        # Signal and game steps alternate, starting with a signal step.
        if (t - self.num_pregame_steps) % 2 == 0:
            return SIGNAL
        return GAME

    @property
    def step_type(self) -> int:
        """Type of the step about to be played (after the hand is done: of the step that would come) [A12]."""
        return self.step_type_at(self.t)

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, deal: dict) -> None:
        hands = [[int(r) for r in hand] for hand in deal["hands"]]
        centre = [int(r) for r in deal["centre"]]
        stock = [int(r) for r in deal["stock"]]
        assert len(hands) == self.num_agents
        assert all(len(hand) == HAND_SIZE for hand in hands)
        assert len(centre) == CENTRE_SIZE
        assert len(stock) == self.stock_size
        all_cards = [r for hand in hands for r in hand] + centre + stock
        assert all(0 <= r < self.num_ranks for r in all_cards)
        for rank in range(self.num_ranks):
            assert all_cards.count(rank) == CARDS_PER_RANK, "every rank must appear exactly four times"

        # Cards are counted by rank: hands[i][r], centre[r], stock[r].
        self.hands = [[hand.count(r) for r in range(self.num_ranks)] for hand in hands]
        self.centre = [centre.count(r) for r in range(self.num_ranks)]
        self.stock = [stock.count(r) for r in range(self.num_ranks)]

        self.t = 0  # env steps played
        self.game_steps = 0  # game steps played
        self.centre_clock = 0  # game steps played on the current centre [A7]
        # tokens[i][s]: the token player i sent at pre-game step s; None = not sent yet, or no token [A13].
        self.tokens = [[None] * self.num_pregame_steps for _ in range(self.num_agents)]
        # symbols[i]: player i's latest symbol; None = none yet [A14], or no symbol at the last signal step [A13].
        self.symbols = [None] * self.num_agents

        self.done = False
        self.end_reason = None  # "kemps", "stop_kemps" or "step_limit" once done
        self.last_player_order = None

    # ------------------------------------------------------------------ groups

    def hand_groups(self, player: int) -> list[int]:
        """Ranks of the player's hand groups, from the least valuable.

        Fewest cards held, then fewest cards of that rank in the centre, then lowest rank index [A3].
        """
        hand = self.hands[player]
        ranks = [r for r in range(self.num_ranks) if hand[r] > 0]
        return sorted(ranks, key=lambda r: (hand[r], self.centre[r], r))

    def centre_groups(self, observer: int) -> list[int]:
        """Ranks of the centre's groups as listed for `observer`, from the most useful.

        Most cards of that rank the observer holds, then most cards of that rank in the centre, then lowest
        rank index [A3].
        """
        hand = self.hands[observer]
        ranks = [r for r in range(self.num_ranks) if self.centre[r] > 0]
        return sorted(ranks, key=lambda r: (-hand[r], -self.centre[r], r))

    def has_four_of_a_kind(self, player: int) -> bool:
        return any(count == 4 for count in self.hands[player])  # [A18]

    # ------------------------------------------------------------------ legal actions

    def swap_ranks(self, player: int, action: int) -> tuple[int, int] | None:
        """(rank given, rank taken) of swap action 4 * i + j for this player, or None if it is not legal."""
        i, j = action // 4, action % 4
        hand_groups = self.hand_groups(player)
        centre_groups = self.centre_groups(player)  # the player's own listing of the centre [A5]
        if i >= len(hand_groups) or j >= len(centre_groups):
            return None  # a group does not exist
        if hand_groups[i] == centre_groups[j]:
            return None  # same rank
        return hand_groups[i], centre_groups[j]

    def legal_actions(self) -> np.ndarray:
        legal = np.zeros((self.num_agents, self.num_actions), dtype=bool)
        if self.done:
            return legal  # [A21]
        step_type = self.step_type
        for player in range(self.num_agents):
            if step_type == PREGAME:
                for m in range(self.pregame_vocab):
                    legal[player, self.pregame_offset + m] = True
            elif step_type == SIGNAL:
                for s in range(self.comm_dim):
                    legal[player, SIGNAL_OFFSET + s] = True
            else:
                for action in range(16):
                    legal[player, action] = self.swap_ranks(player, action) is not None
                legal[player, ACTION_PASS] = True
                legal[player, ACTION_KEMPS] = True  # always legal: masking it would leak the hidden hands
                legal[player, ACTION_STOP_KEMPS] = self.num_teams == 2
        return legal

    # ------------------------------------------------------------------ observation

    def observation(self) -> np.ndarray:
        obs = np.zeros((self.num_agents, self.obs_dim), dtype=np.float32)
        for observer in range(self.num_agents):
            obs[observer] = self.observation_of(observer)
        return obs

    def observation_of(self, observer: int) -> np.ndarray:
        P, V, C = self.num_pregame_steps, self.pregame_vocab, self.comm_dim
        hand = self.hands[observer]
        cards_shown = self.step_type != PREGAME  # the deal is hidden until the pre-game steps are over [A11]

        # Hand groups: cards held (one-hot 1-4), then cards of that rank in the centre (one-hot 0-3) [A6].
        hand_part = np.zeros((MAX_GROUPS, GROUP_OBS), dtype=np.float32)
        if cards_shown:
            for k, rank in enumerate(self.hand_groups(observer)):
                hand_part[k, hand[rank] - 1] = 1.0
                hand_part[k, 4 + self.centre[rank]] = 1.0

        # Centre groups: cards in the centre (one-hot 1-4), then cards of that rank held (one-hot 0-3) [A6].
        centre_part = np.zeros((MAX_GROUPS, GROUP_OBS), dtype=np.float32)
        if cards_shown:
            for k, rank in enumerate(self.centre_groups(observer)):
                centre_part[k, self.centre[rank] - 1] = 1.0
                centre_part[k, 4 + hand[rank]] = 1.0

        # Centre clock: game steps already played on this centre [A7].
        clock_part = np.zeros(self.sweep_after, dtype=np.float32)
        if cards_shown:
            clock_part[self.centre_clock] = 1.0

        # Step type: pre-game, signal or game step next [A8].
        type_part = np.zeros(3, dtype=np.float32)
        type_part[self.step_type] = 1.0

        # Pre-game tokens: the observer's, then its partner's; never an opponent's [A9].
        token_part = np.zeros((2, P, V), dtype=np.float32)
        for row, player in enumerate([observer, self.partner(observer)]):
            for s in range(P):
                if self.tokens[player][s] is not None:
                    token_part[row, s, self.tokens[player][s]] = 1.0

        # Symbols: observer, partner, then the two opponents in seat order after the observer [A10].
        symbol_part = np.zeros((4, C), dtype=np.float32)
        players = [observer, self.partner(observer)] + self.opponents(observer)  # two rows stay zero with one team
        for row, player in enumerate(players):
            if self.symbols[player] is not None:
                symbol_part[row, self.symbols[player]] = 1.0

        return np.concatenate(
            [
                hand_part.ravel(),
                centre_part.ravel(),
                clock_part,
                type_part,
                token_part.ravel(),
                symbol_part.ravel(),
            ]
        )

    # ------------------------------------------------------------------ step

    def step(self, actions: list[int], chooser: Chooser) -> np.ndarray:
        assert not self.done, "the hand is over; call reset_from_deal"  # [A21]
        actions = [int(a) for a in actions]
        assert len(actions) == self.num_agents

        # The player order is drawn at every step, of every type, before anything else.
        order = [int(p) for p in chooser("player_order", list(range(self.num_agents)))]
        assert sorted(order) == list(range(self.num_agents)), "player_order must be a permutation"
        self.last_player_order = order

        rewards = np.zeros(self.num_agents, dtype=np.float32)
        step_type = self.step_type
        if step_type == PREGAME:
            self.pregame_step(actions)
        elif step_type == SIGNAL:
            self.signal_step(actions)
        else:
            rewards = self.game_step(actions, order, chooser)
        self.t += 1  # also on the last step of the hand [A12]
        return rewards

    def pregame_step(self, actions: list[int]) -> None:
        """Each player sends one token, seen by itself and its partner only."""
        for player in range(self.num_agents):
            token = actions[player] - self.pregame_offset
            if 0 <= token < self.pregame_vocab:
                self.tokens[player][self.t] = token
            else:
                self.tokens[player][self.t] = None  # no token [A13]

    def signal_step(self, actions: list[int]) -> None:
        """Each player emits one public symbol, which replaces its previous one."""
        for player in range(self.num_agents):
            symbol = actions[player] - SIGNAL_OFFSET
            if 0 <= symbol < self.comm_dim:
                self.symbols[player] = symbol
            else:
                self.symbols[player] = None  # no symbol: the old one does not stay [A13]

    def game_step(self, actions: list[int], order: list[int], chooser: Chooser) -> np.ndarray:
        rewards = np.zeros(self.num_agents, dtype=np.float32)

        # Read every action against the cards as they are at the start of the step [A4] [A15].
        kemps = [False] * self.num_agents
        stop_kemps = [False] * self.num_agents
        swaps = [None] * self.num_agents  # (rank given, rank taken)
        passes = [False] * self.num_agents
        for player in range(self.num_agents):
            action = actions[player]
            if action == ACTION_KEMPS:
                kemps[player] = True
            elif action == ACTION_STOP_KEMPS and self.num_teams == 2:
                stop_kemps[player] = True
            elif 0 <= action < 16 and self.swap_ranks(player, action) is not None:
                swaps[player] = self.swap_ranks(player, action)
            else:
                passes[player] = True  # pass, or anything that is not a legal game action [A13]

        self.game_steps += 1

        # Declarations: the first one in the player order counts, whatever its type [A18].
        declarers = [player for player in order if kemps[player] or stop_kemps[player]]
        if declarers:
            caller = declarers[0]
            if kemps[caller]:
                judged = self.partner(caller) if self.call_about == "partner" else caller
                right = self.has_four_of_a_kind(judged)
                self.end_reason = "kemps"
            else:
                right = any(self.has_four_of_a_kind(opponent) for opponent in self.opponents(caller))
                self.end_reason = "stop_kemps"
            for player in range(self.num_agents):
                same_team = self.team(player) == self.team(caller)
                rewards[player] = 1.0 if same_team == right else -1.0
            # The hand ends on the start-of-step cards: no swap, no clock tick, no sweep [A19].
            self.done = True
            return rewards

        # Swaps, one player at a time in the player order [A16].
        for player in order:
            if swaps[player] is None:
                continue
            give, take = swaps[player]
            if self.centre[take] == 0:
                continue  # players before this one took every card of that rank: the swap does nothing
            self.hands[player][give] -= 1
            self.centre[give] += 1
            self.centre[take] -= 1
            self.hands[player][take] += 1

        # Sweep: when every player passes, and in any case after sweep_after game steps on the same centre [A17].
        self.centre_clock += 1
        if all(passes) or self.centre_clock == self.sweep_after:
            self.sweep(chooser)

        # End: step_limit game steps without a declaration, no score [A20].
        if self.game_steps == self.step_limit:
            self.done = True
            self.end_reason = "step_limit"
        return rewards

    def sweep(self, chooser: Chooser) -> None:
        """Four cards drawn from the stock become the centre; the swept cards take their places in the stock."""
        options = [rank for rank in range(self.num_ranks) for _ in range(self.stock[rank])]  # sorted
        drawn = [int(r) for r in chooser("sweep_draw", options)]
        assert len(drawn) == CENTRE_SIZE
        assert all(0 <= r < self.num_ranks for r in drawn)
        for rank in range(self.num_ranks):
            assert drawn.count(rank) <= self.stock[rank], "sweep_draw must be a sub-multiset of the stock"
        swept = self.centre
        # The draw is made from the stock before the swept cards join it [A17].
        self.stock = [self.stock[r] - drawn.count(r) + swept[r] for r in range(self.num_ranks)]
        self.centre = [drawn.count(r) for r in range(self.num_ranks)]
        self.centre_clock = 0
