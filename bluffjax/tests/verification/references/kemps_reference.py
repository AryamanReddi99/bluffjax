"""Plain-Python reference implementation of the Kemps environment described in rules.md.

Written only from rules.md, for differential testing. Slow on purpose: every rule is a few lines that can be
read against the spec. Interpretations of unclear points are listed in AMBIGUITIES.md (tagged [A1], [A2], ...).

Interface
---------
env = KempsReference(num_agents=4, num_ranks=13, num_suits=4, hand_size=4, num_pregame_steps=2,
                     pregame_vocab=8, comm_dim=2, signal_history=4, max_game_steps=200)
env.reset_from_deal(deal)          # deal: dict, see below
env.legal_actions()                # bool (num_agents, num_actions); all False once done
env.observation()                  # float32 (num_agents, obs_dim), relative to each observer
rewards = env.step(actions, chooser)   # float32 (num_agents,)
env.done, env.absorbing, env.truncated, env.step_type, env.obs_dim, env.num_actions, env.horizon

The deal
--------
`deal` is a dict with keys
  "hands":  sequence of num_agents sequences, hands[i] = the hand_size card ids dealt to player i;
  "centre": sequence of the 4 card ids of the first face-up centre;
  "stock":  sequence of the remaining card ids, in draw order (stock[0] is drawn first).
Every card id 0..deck_size-1 must appear exactly once in hands + centre + stock. `deal_from_deck(deck)` builds
this dict from one shuffled deck order (player 0's hand first, then player 1's, ..., then the centre, then
the stock) [A1].

The chooser
-----------
`step(actions, chooser)` calls `chooser(kind, options)` for every random event of the step. There is one kind:
  "player_order": options = list(range(num_agents)); must return a permutation of it, the step's player
                  order (first element acts first). Drawn once at EVERY step, of every type, as rules.md says
                  the env does, even though pre-game and signal steps do not use it [A2].
"""

import numpy as np

PREGAME, SIGNAL, GAME = 0, 1, 2  # step types, in the order of the observation's one-hot
CENTRE_SIZE = 4


def deal_from_deck(deck, num_agents=4, hand_size=4):
    """Split one shuffled deck order into the `deal` dict of reset_from_deal [A1]."""
    deck = [int(c) for c in deck]
    hands = [deck[i * hand_size:(i + 1) * hand_size] for i in range(num_agents)]
    start = num_agents * hand_size
    return {"hands": hands, "centre": deck[start:start + CENTRE_SIZE], "stock": deck[start + CENTRE_SIZE:]}


class KempsReference:
    def __init__(self, num_agents=4, num_ranks=13, num_suits=4, hand_size=4, num_pregame_steps=2,
                 pregame_vocab=8, comm_dim=2, signal_history=4, max_game_steps=200):
        assert num_agents % 2 == 0 and num_agents >= 4
        self.num_agents = num_agents
        self.num_ranks = num_ranks
        self.num_suits = num_suits
        self.hand_size = hand_size
        self.num_pregame_steps = num_pregame_steps
        self.pregame_vocab = pregame_vocab
        self.comm_dim = comm_dim
        self.signal_history = signal_history
        self.max_game_steps = max_game_steps

        n = num_agents
        self.num_teams = n // 2
        k = self.num_teams
        self.deck_size = num_ranks * num_suits
        assert n * hand_size + CENTRE_SIZE <= self.deck_size

        # Action layout.
        self.num_swaps = num_ranks * num_ranks
        self.action_noop = num_ranks * num_ranks
        self.action_kemps = num_ranks * num_ranks + 1
        self.num_game_actions = num_ranks * num_ranks + 1 + k  # KEMPS + (k - 1) STOP KEMPS
        self.signal_offset = self.num_game_actions
        self.pregame_offset = self.signal_offset + comm_dim
        self.num_actions = self.pregame_offset + pregame_vocab

        self.obs_dim = (2 * self.deck_size + 3 + 2 * num_pregame_steps * pregame_vocab
                        + n * signal_history * comm_dim)
        self.horizon = num_pregame_steps + 2 * max_game_steps

        self.done = True  # until reset_from_deal

    # ------------------------------------------------------------------ helpers on seats and cards

    def partner(self, i):
        return (i + self.num_teams) % self.num_agents

    def team(self, i):
        return i % self.num_teams

    def rank(self, card):
        return card // self.num_suits

    def has_four_of_a_kind(self, player):
        """True iff the player's hand holds at least four cards of one rank [A3]."""
        counts = {}
        for card in self.hands[player]:
            counts[self.rank(card)] = counts.get(self.rank(card), 0) + 1
        return any(c >= 4 for c in counts.values())

    def lowest_card_of_rank(self, cards, rank):
        """The lowest card id of the given rank among `cards`, or None [A4]."""
        matches = sorted(c for c in cards if self.rank(c) == rank)
        return matches[0] if matches else None

    def step_type_at(self, t):
        if t < self.num_pregame_steps:
            return PREGAME
        return SIGNAL if (t - self.num_pregame_steps) % 2 == 0 else GAME

    @property
    def step_type(self):
        """Type of the next step (the step that `step` will play), from the env-step index t."""
        return self.step_type_at(self.t)

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, deal):
        hands = [[int(c) for c in h] for h in deal["hands"]]
        centre = [int(c) for c in deal["centre"]]
        stock = [int(c) for c in deal["stock"]]
        assert len(hands) == self.num_agents and all(len(h) == self.hand_size for h in hands)
        assert len(centre) == CENTRE_SIZE
        all_cards = [c for h in hands for c in h] + centre + stock
        assert sorted(all_cards) == list(range(self.deck_size)), "deal must use every card exactly once"

        self.hands = hands
        self.centre = centre
        self.stock = stock
        self.discard = []  # swept centre cards, out of play for the rest of the hand

        self.t = 0           # env steps since the start of the hand
        self.game_steps = 0  # game steps played so far
        # tokens[i][s] = token player i sent at pre-game step s, or None (not yet taken / no token).
        self.tokens = [[None] * self.num_pregame_steps for _ in range(self.num_agents)]
        # signals[i] = player i's signal history, latest first, at most signal_history entries;
        # an entry is a signal in [0, comm_dim) or None for "no signal" at that signal step [A6].
        self.signals = [[] for _ in range(self.num_agents)]

        self.done = False
        self.absorbing = False
        self.truncated = False
        self.letters = None         # per-team letters once the hand ended by a declaration or Real Deal
        self.end_reason = None      # "kemps", "stop_kemps", "real_deal", "truncated"
        self.last_player_order = None

    # ------------------------------------------------------------------ legal actions

    def legal_actions(self):
        legal = np.zeros((self.num_agents, self.num_actions), dtype=bool)
        if self.done:
            return legal
        st = self.step_type
        for i in range(self.num_agents):
            if st == PREGAME:
                legal[i, self.pregame_offset:self.pregame_offset + self.pregame_vocab] = True
            elif st == SIGNAL:
                legal[i, self.signal_offset:self.signal_offset + self.comm_dim] = True
            else:
                hand_ranks = {self.rank(c) for c in self.hands[i]}
                centre_ranks = {self.rank(c) for c in self.centre}
                for lose in range(self.num_ranks):
                    for gain in range(self.num_ranks):
                        if lose in hand_ranks and gain in centre_ranks:
                            legal[i, lose * self.num_ranks + gain] = True
                legal[i, self.action_noop:self.num_game_actions] = True  # NOOP, KEMPS, every STOP KEMPS
        return legal

    # ------------------------------------------------------------------ observation

    def observation(self):
        n, P, V, H, C = (self.num_agents, self.num_pregame_steps, self.pregame_vocab,
                         self.signal_history, self.comm_dim)
        obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        hidden = self.t < self.num_pregame_steps  # deal hidden while the next step is a pre-game step [A5]
        for i in range(n):
            hand = np.zeros(self.deck_size, dtype=np.float32)
            centre = np.zeros(self.deck_size, dtype=np.float32)
            if not hidden:
                for c in self.hands[i]:
                    hand[c] = 1.0
                for c in self.centre:
                    centre[c] = 1.0

            step_type = np.zeros(3, dtype=np.float32)
            step_type[self.step_type] = 1.0

            tokens = np.zeros((2, P, V), dtype=np.float32)
            for row, player in enumerate([i, self.partner(i)]):
                for s in range(P):
                    if self.tokens[player][s] is not None:
                        tokens[row, s, self.tokens[player][s]] = 1.0

            signals = np.zeros((n, H, C), dtype=np.float32)
            for j in range(n):
                player = (i + j) % n
                for col, sig in enumerate(self.signals[player]):
                    if sig is not None:
                        signals[j, col, sig] = 1.0

            obs[i] = np.concatenate([hand, centre, step_type, tokens.ravel(), signals.ravel()])
        return obs

    # ------------------------------------------------------------------ step

    def step(self, actions, chooser):
        assert not self.done, "hand is over; call reset_from_deal"
        actions = [int(a) for a in actions]
        assert len(actions) == self.num_agents
        n = self.num_agents

        order = list(chooser("player_order", list(range(n))))
        assert sorted(order) == list(range(n)), "player_order must be a permutation"
        self.last_player_order = order

        rewards = np.zeros(n, dtype=np.float32)
        st = self.step_type

        if st == PREGAME:
            s = self.t
            for i in range(n):
                a = actions[i] - self.pregame_offset
                self.tokens[i][s] = a if 0 <= a < self.pregame_vocab else None

        elif st == SIGNAL:
            for i in range(n):
                a = actions[i] - self.signal_offset
                sig = a if 0 <= a < self.comm_dim else None
                self.signals[i] = ([sig] + self.signals[i])[:self.signal_history]

        else:
            # Anything outside [0, num_game_actions) is NOOP.
            game_actions = [a if 0 <= a < self.num_game_actions else self.action_noop for a in actions]
            self.game_steps += 1
            declarers = [i for i in order if game_actions[i] >= self.action_kemps]
            if declarers:
                letters = self.resolve_declaration(declarers[0], game_actions[declarers[0]])
                rewards = self.end_hand(letters)
            elif all(a == self.action_noop for a in game_actions):
                if len(self.stock) < CENTRE_SIZE:
                    self.end_reason = "real_deal"
                    rewards = self.end_hand([0] * self.num_teams)
                else:
                    self.discard += self.centre
                    self.centre = self.stock[:CENTRE_SIZE]
                    self.stock = self.stock[CENTRE_SIZE:]
            else:
                for i in order:
                    a = game_actions[i]
                    if a < self.num_swaps:
                        self.apply_swap(i, a // self.num_ranks, a % self.num_ranks)

        self.t += 1
        if not self.done and self.t >= self.horizon:
            self.done = True
            self.truncated = True
            self.absorbing = False
            self.end_reason = "truncated"
            rewards = np.zeros(n, dtype=np.float32)
        return rewards

    def apply_swap(self, player, lose_rank, gain_rank):
        """One player's swap, given the hand and centre as they are when its turn comes [A4]."""
        lose_card = self.lowest_card_of_rank(self.hands[player], lose_rank)
        gain_card = self.lowest_card_of_rank(self.centre, gain_rank)
        if lose_card is None or gain_card is None:
            return  # no longer possible: does nothing
        self.hands[player].remove(lose_card)
        self.centre.remove(gain_card)
        self.hands[player].append(gain_card)
        self.centre.append(lose_card)

    def resolve_declaration(self, caller, action):
        """Letters per team for the counting declaration, judged on the hands at the start of the step."""
        letters = [0] * self.num_teams
        if action == self.action_kemps:
            self.end_reason = "kemps"
            if self.has_four_of_a_kind(self.partner(caller)):
                for t in range(self.num_teams):
                    if t != self.team(caller):
                        letters[t] = 1
            else:
                letters[self.team(caller)] = 1
        else:
            self.end_reason = "stop_kemps"
            d = action - self.action_kemps  # 1..k-1
            accused = [(caller + d) % self.num_agents, (caller + d + self.num_teams) % self.num_agents]
            if any(self.has_four_of_a_kind(p) for p in accused):
                letters[self.team(accused[0])] = 1
            else:
                letters[self.team(caller)] = 1
        return letters

    def end_hand(self, letters):
        """True end of the hand (absorbing); returns each player's team reward."""
        self.done = True
        self.absorbing = True
        self.truncated = False
        self.letters = list(letters)
        k = self.num_teams
        mean = sum(letters) / k
        team_reward = [k / (k - 1) * (mean - letters[t]) for t in range(k)]
        return np.array([team_reward[self.team(i)] for i in range(self.num_agents)], dtype=np.float32)
