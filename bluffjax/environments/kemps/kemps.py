"""
Kemps environment.

A partnership card game with simultaneous moves; one hand is one episode. The
rules follow pagat.com (https://www.pagat.com/commerce/kemps.html) and
Wikipedia ("Kemps (card game)"). The full rules of the environment are in
rules.md; in short:

- One or two teams of two partners. With two teams partners sit opposite each
  other: seat i's partner is seat i + num_teams (mod the number of seats).
- The deck has num_ranks ranks of four suits. Each player is dealt four cards,
  four cards are dealt face up to the centre, the rest form the stock. Suits
  never matter, so the state only counts cards by rank.
- There are no turns: at every step all players act at once. A hand has three
  kinds of step, each with its own range of the one discrete action space:
    pre-game steps (the first num_pregame_steps steps, before the deal is
        seen): every player sends a token in 0..pregame_vocab-1 that only its
        partner sees; both partners see the pair's tokens for the whole hand;
    then signal steps and game steps alternate, starting with a signal step
    (without a signal channel, comm_dim = 0, every step is a game step):
    signal step: every player emits a public symbol in 0..comm_dim-1, seen by
        everybody;
    game step: every player swaps one hand card for one centre card, passes,
        or declares KEMPS or STOP KEMPS.
- KEMPS claims that the caller's partner holds four of a kind
  (call_about="partner") or that the caller does (call_about="self"); STOP
  KEMPS claims that a player of the other team does (two teams only). A
  declaration ends the hand: the caller's team gets +1 if the claim is right
  and -1 if it is wrong, and the other team, if there is one, the opposite.
  Only one declaration counts, the first declarer's in the step's player
  order; it is judged on the hands at the start of the step.
- The centre is swept and refilled from the stock when every player passes,
  and in any case after sweep_after game steps on the same four cards. The
  swept cards are shuffled back into the stock, so the stock never runs out.
- A hand without a declaration ends with no score after step_limit game
  steps. The observation never says how many steps are left. A hand always
  ends by itself: it is never cut off.

The same game is played at every setting of num_teams and call_about, with
the same observation and action sizes, so that a network trained at one
setting can go on at another: with one team the opponents' part of the
observation is all zeros and STOP KEMPS is never legal.

Observations and actions name cards by group, never by rank. A group is the
cards of one rank in a hand or in the centre (four cards make at most four
groups), and groups are listed in an order that depends only on counts: a
hand's groups from the least valuable (the fewest copies held), the centre's
from the most useful to the observer (the most copies held). Three aces and
three jacks give the same observation, and "give my least valuable card for
the most useful centre card" is the same action whatever the ranks are.

Seat indices are an internal ordering only: the deal and the step's player
order are uniformly random (there is no start player), and the observation is
relative to the observer.
"""

import jax
import jax.numpy as jnp
from flax import struct
from functools import partial
from bluffjax.utils.typing import (
    Any,
    FloatArray,
    IntArray,
    BoolArray,
    PRNGKeyArray,
)
from bluffjax.environments.env import ParallelEnv
from bluffjax.environments.spaces import Discrete

# Step types, in the order of the observation's step-type one-hot.
PREGAME, SIGNAL, GAME = 0, 1, 2
NUM_STEP_TYPES = 3

MAX_TEAMS = 2
NUM_SUITS = 4  # four of a kind is every suit of one rank
HAND_SIZE = 4
NUM_CENTER = 4
NUM_GROUPS = 4  # four cards have at most four ranks
GROUP_FEATURES = 2 * NUM_GROUPS  # copies (1..4), the other side's copies (0..3)


@struct.dataclass
class KempsState:
    """Kemps state: cards are counted by rank."""

    hand_counts: IntArray  # (num_agents, num_ranks) cards of each rank in each hand
    center_counts: IntArray  # (num_ranks,) centre cards of each rank
    stock: IntArray  # ranks of the stock's cards
    center_age: IntArray  # game steps played on the current centre
    # (num_agents, num_pregame_steps) token sent at each pre-game step, -1 not yet
    pregame_tokens: IntArray
    signals: IntArray  # (num_agents,) each player's latest symbol, -1 none
    absorbing: BoolArray
    done: bool
    timestep: int


class Kemps(ParallelEnv):
    """Kemps parallel environment: one or two teams of two, simultaneous moves.

    Action space: one Discrete(num_actions) for every step type, in disjoint
    ranges (the legal-action mask allows only the step type's own range):
        [0, 16): swap 4 * i + j: give a card of hand group i, take a card of
            centre group j;
        16 (action_pass): pass; 17 (action_kemps): KEMPS;
        18 (action_stop): STOP KEMPS;
        [signal_offset, signal_offset + comm_dim): symbol s;
        [pregame_offset, pregame_offset + pregame_vocab): pre-game token m.
    """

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
        if num_teams not in (1, MAX_TEAMS):
            raise ValueError(f"num_teams must be 1 or {MAX_TEAMS}, got {num_teams}")
        num_agents = 2 * num_teams
        stock_size = num_ranks * NUM_SUITS - num_agents * HAND_SIZE - NUM_CENTER
        if stock_size < NUM_CENTER:
            raise ValueError(
                f"Deck too small: {num_ranks} ranks leave a stock of {stock_size} cards, "
                f"and a refill of the centre takes {NUM_CENTER}"
            )
        if num_pregame_steps < 0:
            raise ValueError("num_pregame_steps must be at least 0")
        if pregame_vocab < 1:
            raise ValueError("pregame_vocab must be at least 1")
        if comm_dim < 0:
            raise ValueError("comm_dim must be at least 0 (0: no signal steps)")
        if call_about not in ("partner", "self"):
            raise ValueError(f"call_about must be 'partner' or 'self', got {call_about}")
        if sweep_after < 1:
            raise ValueError("sweep_after must be at least 1")
        if step_limit < 1:
            raise ValueError("step_limit must be at least 1")
        self.steps_per_game_step = 2 if comm_dim > 0 else 1
        super().__init__(
            num_agents=num_agents,
            horizon=num_pregame_steps + step_limit * self.steps_per_game_step,
        )
        self.num_teams = num_teams
        self.num_ranks = num_ranks
        self.num_pregame_steps = num_pregame_steps
        self.pregame_vocab = pregame_vocab
        self.comm_dim = comm_dim
        self.call_about = call_about
        self.sweep_after = sweep_after
        self.step_limit = step_limit
        self.team = self.agent_idxs % num_teams
        self.partner = (self.agent_idxs + num_teams) % num_agents
        # (num_agents, num_agents) the seats as each player sees them: itself,
        # its partner, then the opponents in seat order after itself.
        offsets = [0, num_teams] + [d + s for d in range(1, num_teams) for s in (0, num_teams)]
        self.seen_seats = (self.agent_idxs[:, None] + jnp.array(offsets)[None, :]) % num_agents
        self.num_swaps = NUM_GROUPS * NUM_GROUPS
        self.action_pass = self.num_swaps
        self.action_kemps = self.num_swaps + 1
        self.action_stop = self.num_swaps + 2
        self.signal_offset = self.num_swaps + 3
        self.pregame_offset = self.signal_offset + comm_dim
        self.num_actions = self.pregame_offset + pregame_vocab
        self.obs_dim = (
            2 * NUM_GROUPS * GROUP_FEATURES
            + sweep_after
            + NUM_STEP_TYPES
            + 2 * num_pregame_steps * pregame_vocab
            + 2 * MAX_TEAMS * comm_dim
        )

    def step_type(self, timestep: IntArray) -> IntArray:
        """PREGAME, SIGNAL or GAME: the type of the step taken at `timestep`
        (env steps since the start of the hand)."""
        after = timestep - self.num_pregame_steps
        if self.comm_dim == 0:
            return jnp.where(after < 0, PREGAME, GAME)
        return jnp.where(after < 0, PREGAME, jnp.where(after % 2 == 0, SIGNAL, GAME))

    def game_step_index(self, timestep: IntArray) -> IntArray:
        """Number of game steps before the step at `timestep`: at a game step,
        its index among the hand's game steps (0 for the first)."""
        return jnp.maximum(timestep - self.num_pregame_steps, 0) // self.steps_per_game_step

    def step_order(self, rng: PRNGKeyArray) -> IntArray:
        """(num_agents,) the player order of env.step(rng, state, action),
        first to act first: who swaps first and whose declaration counts.
        (ParallelEnv.step splits rng into the keys of the step and the reset;
        step_env splits the step's into the keys of the order and the refill.)
        """
        rng_step, _ = jax.random.split(rng)
        order_key, _ = jax.random.split(rng_step)
        return jax.random.permutation(order_key, self.num_agents)

    def hand_groups(self, held: IntArray, center: IntArray) -> IntArray:
        """(4,) the ranks of the groups of a hand with rank counts `held`,
        least valuable first: the fewest copies held, then the fewest copies
        in the centre (then the lowest rank); -1 where the hand has fewer
        groups."""
        key = held * (NUM_CENTER + 1) + center
        key = key * self.num_ranks + jnp.arange(self.num_ranks)
        key = jnp.where(held > 0, key, jnp.iinfo(jnp.int32).max)
        order = jnp.argsort(key)[:NUM_GROUPS]
        return jnp.where(held[order] > 0, order, -1)

    def center_groups(self, held: IntArray, center: IntArray) -> IntArray:
        """(4,) the ranks of the centre's groups as the player with rank
        counts `held` sees them, most useful first: the most copies held,
        then the most copies in the centre (then the lowest rank); -1 where
        the centre has fewer groups."""
        key = (HAND_SIZE - held) * (NUM_CENTER + 1) + (NUM_CENTER - center)
        key = key * self.num_ranks + jnp.arange(self.num_ranks)
        key = jnp.where(center > 0, key, jnp.iinfo(jnp.int32).max)
        order = jnp.argsort(key)[:NUM_GROUPS]
        return jnp.where(center[order] > 0, order, -1)

    def _groups(self, state: KempsState) -> tuple[IntArray, IntArray]:
        """Every player's hand groups and centre groups, each (num_agents, 4)."""
        hand = jax.vmap(self.hand_groups, in_axes=(0, None))(
            state.hand_counts, state.center_counts
        )
        center = jax.vmap(self.center_groups, in_axes=(0, None))(
            state.hand_counts, state.center_counts
        )
        return hand, center

    def _group_features(
        self, groups: IntArray, copies: IntArray, other_copies: IntArray
    ) -> FloatArray:
        """(4 * GROUP_FEATURES,) per group: its copies (one-hot over 1..4) and
        the copies of its rank on the other side (one-hot over 0..3); all
        zeros where there is no group."""
        exists = groups >= 0
        rank = jnp.maximum(groups, 0)
        features = jnp.concatenate(
            [
                jax.nn.one_hot(copies[rank] - 1, NUM_GROUPS),
                jax.nn.one_hot(other_copies[rank], NUM_GROUPS),
            ],
            axis=1,
        )
        return (features * exists[:, None]).reshape(-1)

    @partial(jax.jit, static_argnums=(0,))
    def obs_from_state(self, state: KempsState) -> FloatArray:
        """
        Observation per agent: (num_agents, obs_dim), relative to the
        observer and with no rank or suit in it.
        - Hand groups, least valuable first: (4, 8): copies held (one-hot
          1..4), copies of that rank in the centre (one-hot 0..3)
        - Centre groups, most useful first: (4, 8): copies in the centre
          (one-hot 1..4), copies of that rank held (one-hot 0..3)
        - Game steps played on this centre: (sweep_after,) one-hot
        (these three are all zeros at pre-game steps: the deal is not seen
        yet)
        - Step type of the next step: (3,) one-hot, pre-game / signal / game
        - The pair's pre-game tokens: (2, num_pregame_steps, pregame_vocab)
          one-hot, row 0 the observer's own, row 1 its partner's; all zeros
          for a pre-game step not taken yet. Opponents' tokens are never
          shown.
        - Latest symbols: (4, comm_dim) one-hot, row 0 the observer's own,
          row 1 its partner's, rows 2 and 3 the opponents' in seat order
          after the observer; all zeros before a player's first symbol and,
          with one team, for the opponents
        """
        n = self.num_agents
        in_play = self.step_type(state.timestep) != PREGAME
        hand_groups, center_groups = self._groups(state)
        hand = jax.vmap(self._group_features, in_axes=(0, 0, None))(
            hand_groups, state.hand_counts, state.center_counts
        )
        center = jax.vmap(self._group_features, in_axes=(0, None, 0))(
            center_groups, state.center_counts, state.hand_counts
        )
        age = jnp.broadcast_to(
            jax.nn.one_hot(state.center_age, self.sweep_after), (n, self.sweep_after)
        )
        step_type = jax.nn.one_hot(self.step_type(state.timestep), NUM_STEP_TYPES)
        pair_tokens = jnp.stack(
            [state.pregame_tokens, state.pregame_tokens[self.partner]], axis=1
        )  # (n, 2, num_pregame_steps)
        symbols = jnp.zeros((n, 2 * MAX_TEAMS, self.comm_dim))
        symbols = symbols.at[:, :n].set(
            jax.nn.one_hot(state.signals[self.seen_seats], self.comm_dim)
        )
        return jnp.concatenate(
            [
                hand * in_play,
                center * in_play,
                age * in_play,
                jnp.broadcast_to(step_type, (n, NUM_STEP_TYPES)),
                jax.nn.one_hot(pair_tokens, self.pregame_vocab).reshape(n, -1),
                symbols.reshape(n, -1),
            ],
            axis=1,
        ).astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: KempsState) -> BoolArray:
        """(num_agents, num_actions): the range of the next step's type.

        Pre-game step: every token. Signal step: every symbol. Game step: a
        swap needs hand group i and centre group j to exist and to be of
        different ranks; pass and KEMPS are always legal, STOP KEMPS whenever
        there is another team (anyone may call at any time, and masking a
        call on the hidden hands would leak them). Once the hand is over no
        action is legal.
        """
        n = self.num_agents
        hand_groups, center_groups = self._groups(state)
        lose = hand_groups[:, :, None]
        gain = center_groups[:, None, :]
        swap_valid = ((lose >= 0) & (gain >= 0) & (lose != gain)).reshape(n, -1)
        calls = jnp.broadcast_to(jnp.array([True, True, self.num_teams > 1]), (n, 3))
        step_type = self.step_type(state.timestep)
        game = jnp.concatenate([swap_valid, calls], axis=1) & (step_type == GAME)
        signal = jnp.full((n, self.comm_dim), step_type == SIGNAL)
        pregame = jnp.full((n, self.pregame_vocab), step_type == PREGAME)
        return jnp.concatenate([game, signal, pregame], axis=1) & ~state.done

    def _rank_counts(self, ranks: IntArray) -> IntArray:
        """Number of cards of each rank, shape (num_ranks,)."""
        return jnp.bincount(ranks, length=self.num_ranks)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: PRNGKeyArray) -> tuple[KempsState, FloatArray]:
        """Shuffle, deal four cards to each player and four to the centre
        (hidden from the observations until the pre-game steps are over)."""
        ranks = jax.random.permutation(rng, self.num_ranks * NUM_SUITS) // NUM_SUITS
        num_dealt = self.num_agents * HAND_SIZE
        hands = ranks[:num_dealt].reshape(self.num_agents, HAND_SIZE)
        state = KempsState(
            hand_counts=jax.vmap(self._rank_counts)(hands),
            center_counts=self._rank_counts(ranks[num_dealt : num_dealt + NUM_CENTER]),
            stock=ranks[num_dealt + NUM_CENTER :],
            center_age=jnp.int32(0),
            pregame_tokens=jnp.full(
                (self.num_agents, self.num_pregame_steps), -1, dtype=jnp.int32
            ),
            signals=jnp.full(self.num_agents, -1, dtype=jnp.int32),
            absorbing=jnp.zeros(self.num_agents, dtype=bool),
            done=False,
            timestep=0,
        )
        return state, self.obs_from_state(state)

    def _apply_swaps(
        self, state: KempsState, game_action: IntArray, order: IntArray
    ) -> tuple[IntArray, IntArray]:
        """Hands and centre after the swap actions, applied one player at a
        time in `order`. Each player's groups are those of its observation,
        the state at the start of the step; a swap whose centre card is gone
        when its turn comes does nothing."""
        hand_groups, center_groups = self._groups(state)
        hands, center = state.hand_counts, state.center_counts
        for turn in range(self.num_agents):
            seat = order[turn]
            action = game_action[seat]
            is_swap = action < self.num_swaps
            swap = jnp.where(is_swap, action, 0)
            lose = hand_groups[seat, swap // NUM_GROUPS]
            gain = center_groups[seat, swap % NUM_GROUPS]
            valid = is_swap & (lose >= 0) & (gain >= 0) & (lose != gain)
            lose, gain = jnp.maximum(lose, 0), jnp.maximum(gain, 0)
            valid = valid & (center[gain] >= 1)
            delta = valid * (
                jax.nn.one_hot(gain, self.num_ranks, dtype=jnp.int32)
                - jax.nn.one_hot(lose, self.num_ranks, dtype=jnp.int32)
            )
            hands = hands.at[seat].add(delta)
            center = center - delta
        return hands, center

    def _declaration(
        self, state: KempsState, game_action: IntArray, order: IntArray
    ) -> tuple[BoolArray, FloatArray]:
        """Whether anyone declared, and the rewards of the first declaration
        in `order`."""
        is_call = (game_action == self.action_kemps) | (game_action == self.action_stop)
        caller = order[jnp.argmax(is_call[order])]
        has_four = (state.hand_counts >= HAND_SIZE).any(axis=1)
        own_side = self.team == self.team[caller]
        claimed = caller if self.call_about == "self" else self.partner[caller]
        right = jnp.where(
            game_action[caller] == self.action_kemps,
            has_four[claimed],
            (has_four & ~own_side).any(),
        )
        callers_reward = jnp.where(right, 1.0, -1.0)
        rewards = jnp.where(own_side, callers_reward, -callers_reward)
        return is_call.any(), rewards.astype(jnp.float32)

    def _tokens_in_range(self, action: IntArray, offset: int, size: int) -> IntArray:
        """action - offset where it is in [offset, offset + size), else -1."""
        token = action - offset
        return jnp.where((token >= 0) & (token < size), token, -1)

    def _step_in_order(
        self, state: KempsState, action: IntArray, order: IntArray, refill_key: PRNGKeyArray
    ) -> tuple[KempsState, FloatArray, FloatArray, BoolArray, bool, dict[str, Any]]:
        """step_env with a given player order (first to act first);
        refill_key draws the refill of a swept centre.

        An action outside the step type's range (masked out by
        get_avail_actions) counts as no token at a pre-game step, no symbol
        at a signal step and a pass at a game step.
        """
        step_type = self.step_type(state.timestep)
        is_game = step_type == GAME

        # Pre-game step: record the tokens.
        pregame_idx = jnp.clip(state.timestep, 0, max(self.num_pregame_steps - 1, 0))
        tokens = self._tokens_in_range(action, self.pregame_offset, self.pregame_vocab)
        pregame_tokens = jnp.where(
            (step_type == PREGAME)
            & (jnp.arange(self.num_pregame_steps) == pregame_idx)[None, :],
            tokens[:, None],
            state.pregame_tokens,
        )

        # Signal step: record the symbols.
        symbol = self._tokens_in_range(action, self.signal_offset, self.comm_dim)
        signals = jnp.where(step_type == SIGNAL, symbol, state.signals)

        # Game step: a declaration ends the hand; otherwise swaps, then maybe
        # a sweep.
        legal = (action >= 0) & (action < self.signal_offset)
        if self.num_teams == 1:
            legal = legal & (action != self.action_stop)
        game_action = jnp.where(is_game & legal, action, self.action_pass)
        any_call, call_rewards = self._declaration(state, game_action, order)

        hands, center = self._apply_swaps(state, game_action, order)
        age = state.center_age + 1
        all_pass = (game_action == self.action_pass).all()
        played = is_game & ~any_call
        sweep = played & (all_pass | (age >= self.sweep_after))
        # The refill is four cards of the stock drawn at random; the swept
        # cards take their places.
        drawn = jax.random.choice(refill_key, state.stock.shape[0], (NUM_CENTER,), replace=False)
        swept = jnp.repeat(jnp.arange(self.num_ranks), center, total_repeat_length=NUM_CENTER)
        out_of_time = is_game & (self.game_step_index(state.timestep) + 1 >= self.step_limit)
        over = any_call | out_of_time
        next_state = state.replace(
            hand_counts=jnp.where(played, hands, state.hand_counts),
            center_counts=jnp.where(
                sweep,
                self._rank_counts(state.stock[drawn]),
                jnp.where(played, center, state.center_counts),
            ),
            stock=jnp.where(sweep, state.stock.at[drawn].set(swept), state.stock),
            center_age=jnp.where(sweep, 0, jnp.where(played, age, state.center_age)),
            pregame_tokens=pregame_tokens,
            signals=signals,
            absorbing=jnp.broadcast_to(over, (self.num_agents,)),
            done=over,
            timestep=state.timestep + 1,
        )
        rewards = jnp.where(any_call, call_rewards, 0.0)
        return next_state, self.obs_from_state(next_state), rewards, next_state.absorbing, over, {}

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        rng: PRNGKeyArray,
        state: KempsState,
        action: IntArray,
    ) -> tuple[
        KempsState,
        FloatArray,
        FloatArray,
        BoolArray,
        bool,
        dict[str, Any],
    ]:
        """One step. action: (num_agents,), in the range of the step's type
        (see the class docstring).

        The player order for this step (who swaps first, whose declaration
        counts) is a uniformly random permutation of the seats, drawn at
        every step whatever its type.
        """
        order_key, refill_key = jax.random.split(rng)
        order = jax.random.permutation(order_key, self.num_agents)
        return self._step_in_order(state, action, order, refill_key)

    def observation_space(self) -> Discrete:
        return Discrete(self.obs_dim)

    def action_space(self) -> Discrete:
        return Discrete(self.num_actions)
