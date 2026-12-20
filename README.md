<p align="center">
  <img src="bluffjax/graphics/bluffjax.gif" alt="BluffJAX" width="600"/>
</p>

<h3 align="center">Adversarial imperfect-information games in JAX.</h3>

<p align="center">
  Poker, bluffing and social deduction, compiled end to end with XLA.<br/>
  <code>jit</code> it, <code>vmap</code> it over thousands of tables, and collect hundreds of millions of samples per second.
</p>

<p align="center">
  <a href="https://aryamanreddi99.github.io/bluffjax/"><img src="https://img.shields.io/badge/%E2%96%B6%20play%20the%20demo-in%20your%20browser-000080?style=for-the-badge" alt="Play the demo"/></a>
  <a href="https://arxiv.org/abs/2610.07686"><img src="https://img.shields.io/badge/arXiv-2610.07686-b31b1b?style=for-the-badge" alt="arXiv 2610.07686"/></a>
  <img src="https://img.shields.io/badge/python-3.12+-3776ab?style=for-the-badge" alt="Python 3.12+"/>
  <img src="https://img.shields.io/badge/JAX-0.7.2-8a2be2?style=for-the-badge" alt="JAX 0.7.2"/>
</p>

BluffJAX is a suite of ten adversarial imperfect-information games for reinforcement learning research, written in pure JAX so the whole game runs on your accelerator. It has the well-studied benchmarks (Kuhn, Leduc and Texas Hold'em) and five games that have never been studied in RL before: **Bluff**, **Kemps**, multi-round **Werewolf**, **5-Card Draw** and **7-Card Stud**. Baselines are included as well: CFR, Deep CFR, PPO, PQN, NFSP variants and ReBeL.

## 🃏 Play it in your browser

**[aryamanreddi99.github.io/bluffjax](https://aryamanreddi99.github.io/bluffjax/)**: sit down at any of the ten tables and play against bots. There's nothing to install and no server. Each game's real BluffJAX `reset`, `step_env` and `get_avail_actions` are exported with `jax.export` to StableHLO and compiled to WebAssembly in your browser by [whlo](https://github.com/noahfarr/whlo), so the rules you play by are the exact rules your agents train on. (The bots are simple heuristics, not trained policies. That part is up to you.)

<table>
  <tr>
    <td width="50%"><a href="https://aryamanreddi99.github.io/bluffjax/"><img src="bluffjax/graphics/readme/demo_lobby.png" alt="The demo lobby with all ten games"/></a></td>
    <td width="50%"><a href="https://aryamanreddi99.github.io/bluffjax/#bluff"><img src="bluffjax/graphics/readme/demo_bluff.png" alt="A hand of Bluff in the demo: call bluff or believe it"/></a></td>
  </tr>
  <tr>
    <td align="center"><em>Pick a table</em></td>
    <td align="center"><em>Bot 1 claims three 8s. Call bluff?</em></td>
  </tr>
</table>

## ✨ Why BluffJAX?

<img src="bluffjax/graphics/readme/design.png" alt="BluffJAX design criteria" width="400" align="right"/>

- **⚡ Fast.** Game logic is written for XLA, so it jit-compiles, vectorizes and stays on the GPU. One RTX 6000 Ada reaches about **2×10⁸ samples/s**, and four GPUs exceed **5×10⁸**.
- **🎭 Built around deception.** Lying about your cards, signalling a partner under the noses of your opponents, hiding a role. These are the mechanics where today's RL baselines still struggle.
- **🧩 Simple.** `make`, `reset`, `step`, `get_avail_actions`. Episode resets happen inside `step`, so a rollout is just a `lax.scan`.
- **🛠 Extensible.** Every game subclasses a generic `AECEnv` or `ParallelEnv`, so adding a new one means writing the rules, not the plumbing.
- **🔁 Reproducible.** Baseline algorithms give you a fixed bar to measure against.

<br clear="right"/>

## 🎲 The games

Click a game to play it.

<table align="center">
<tr>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#kuhn_poker"><img src="bluffjax/graphics/kuhn.png" alt="Kuhn Poker" width="150"/></a><br/><sub><b>Kuhn Poker</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#leduc_holdem"><img src="bluffjax/graphics/leduc.png" alt="Leduc Hold'em" width="150"/></a><br/><sub><b>Leduc Hold'em</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#texas_limit_holdem"><img src="bluffjax/graphics/hul.png" alt="Texas Limit Hold'em" width="150"/></a><br/><sub><b>Texas Limit Hold'em</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#texas_nolimit_holdem"><img src="bluffjax/graphics/hunl.png" alt="Texas No-Limit Hold'em" width="150"/></a><br/><sub><b>Texas No-Limit Hold'em</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#five_card_draw"><img src="bluffjax/graphics/five.png" alt="5-Card Draw" width="150"/></a><br/><sub><b>5-Card Draw</b></sub></td>
</tr>
<tr>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#seven_card_stud"><img src="bluffjax/graphics/seven.png" alt="7-Card Stud" width="150"/></a><br/><sub><b>7-Card Stud</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#goofspiel"><img src="bluffjax/graphics/goof.png" alt="Goofspiel" width="150"/></a><br/><sub><b>Goofspiel</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#werewolf"><img src="bluffjax/graphics/werewolf.png" alt="Werewolf" width="150"/></a><br/><sub><b>Werewolf</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#bluff"><img src="bluffjax/graphics/bluff.png" alt="Bluff" width="150"/></a><br/><sub><b>Bluff</b></sub></td>
  <td align="center"><a href="https://aryamanreddi99.github.io/bluffjax/#kemps"><img src="bluffjax/graphics/kemps.png" alt="Kemps" width="150"/></a><br/><sub><b>Kemps</b></sub></td>
</tr>
</table>

| Game | ID | Players (n) | Obs. size | Actions | API | Metric |
|---|---|:-:|:-:|:-:|:-:|---|
| Kuhn Poker | `kuhn_poker` | 2 | 9 | 2 | AEC | exploitability |
| Leduc Hold'em | `leduc_holdem` | 2 | 24 | 3 | AEC | exploitability |
| Texas Limit Hold'em | `texas_limit_holdem` | 2–10 | 72+n | 4 | AEC | chips/hand |
| Texas No-Limit Hold'em | `texas_nolimit_holdem` | 2–10 | 74+n | 5 | AEC | chips/hand |
| 5-Card Draw 🆕 | `five_card_draw` | 2–10 | 67+7n | 37 | AEC | chips/hand |
| 7-Card Stud 🆕 | `seven_card_stud` | 2–10 | 76+262n | 4 | AEC | chips/hand |
| Goofspiel | `goofspiel` | ≥2 | N(n+2)+n | N (13; `num_cards`) | Parallel | win rate; exploitability for n = 2, N ≤ 6 |
| Bluff 🆕 | `bluff` | ≥2 | 274+115n | 29 | AEC | win rate |
| Werewolf 🆕 | `werewolf` | ≥2w+2 with w werewolves | 230 at n = 6 ([formula](bluffjax/environments/werewolf/rules.md)) | 3n−2 | AEC | win rate |
| Kemps 🆕 | `kemps` | 4 (2: one team) | 94 | 27 | Parallel | win rate |

<sub>🆕 not previously studied in RL. Sizes are for the default settings (for Kemps: 1 pre-game step with 4 private tokens, 4 public symbols; for Werewolf: 6 players, 1 werewolf, hidden votes, no revealed roles, and 705 observation entries with 8 players, 2 werewolves, visible votes and revealed roles).</sub>

The new games each test something different:

- **5-Card Draw**: players swap cards with the house between betting rounds, so the deception moves from bet sizes to the draw.
- **7-Card Stud**: hands are revealed card by card across several betting rounds, giving long horizons and dense public information.
- **Bluff** (a.k.a. Cheat, I Doubt It): race to empty your hand by playing cards face down. You may lie about them, but you must avoid getting caught over a long episode. Only the end of the game scores: the reward is zero-sum and terminal, +1 for the player who goes out and, for every other player, 1 − n × its share of the cards still in hands.
- **Werewolf**: the first JAX implementation of multi-round Werewolf with hidden roles (werewolves, a seer, villagers). Every day the seer and the werewolves may publicly report a player as a werewolf or as not one, and a report may be a lie; then everyone votes. The observation holds the whole public history of deaths, reports and votes. Options: several werewolves who know each other, ballots shown as they are cast, and the role of a voted-out player revealed.
- **Kemps**: teams of two try to collect four of a kind, then must signal their partner publicly without the opposing team noticing; partners can only agree on a secret through private messages exchanged before the deal.

**AEC vs. parallel.** In turn-based (AEC) games, `obs` and `action` belong to the player to move. In simultaneous-move (parallel) games, both have a leading `num_agents` axis. In both cases `reward` is a vector with one entry per agent.

## 🚀 Quick start

BluffJAX uses [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the exact dependency versions from `uv.lock` into `.venv`:

```bash
git clone https://github.com/AryamanReddi99/bluffjax.git
cd bluffjax
uv sync                  # CPU / Apple silicon
uv sync --extra cuda     # or this, on Linux with an NVIDIA GPU
```

This is the example from the paper: 1,000 agent actions in 16 parallel environments, as a single jit-compiled function. Save it as `example.py` and run `uv run python example.py`.

```python
import jax
import jax.numpy as jnp
import bluffjax

env = bluffjax.make("kuhn_poker")  # Create an environment
rng = jax.random.key(seed=42)
rng, rng_reset = jax.random.split(rng)
rng_resets = jax.random.split(rng_reset, 16)  # 16 parallel environments
state, obs = jax.vmap(env.reset)(rng_resets)

def get_action(rng, obs, avail):
    # Your agent goes here. This one plays a uniformly random legal action.
    return jax.random.categorical(rng, jnp.where(avail, 0.0, -1e9))

def step(carry, unused):
    rng, state, obs = carry
    rng, rng_act, rng_step = jax.random.split(rng, 3)
    avail = jax.vmap(env.get_avail_actions)(state)
    action = jax.vmap(get_action)(jax.random.split(rng_act, 16), obs, avail)
    state, obs, rew, absorbing, done, info = jax.vmap(env.step)(
        jax.random.split(rng_step, 16), state, action
    )
    return (rng, state, obs), rew

def step_scan(rng, state, obs):
    return jax.lax.scan(step, (rng, state, obs), None, length=1000)

(_, final_state, final_obs), rew = jax.jit(step_scan)(rng, state, obs)
```

The same code runs unchanged for all ten games. Swap the ID and go:

- `env.reset(rng)` returns `(state, obs)`. `state` holds everything about the game: private hands, public cards, whose turn it is.
- `env.step(rng, state, action)` returns `(state, obs, reward, absorbing, done, info)`. When `done` is true, the returned state is already a fresh episode.
- `absorbing` marks each agent that has reached an absorbing state (some players drop out early). `done` is set when all agents have, or when the horizon is reached.
- `env.get_avail_actions(state)` returns the legal-action mask.

Games take keyword arguments to change the table size and difficulty:

```python
print(bluffjax.available_envs())
env = bluffjax.make("bluff", num_agents=4, num_decks=2)                 # bigger table, double deck
env = bluffjax.make("texas_nolimit_holdem", num_agents=6, init_chips=200)
env = bluffjax.make("kemps", num_teams=1, call_about="self")            # one pair on its own, the first rung of the curriculum
```

## 🔌 Wrappers

Coming from another library? [`bluffjax/wrappers`](bluffjax/wrappers) puts every game behind the [JaxMARL](https://github.com/FLAIROx/JaxMARL) and [PettingZoo](https://pettingzoo.farama.org) APIs. Install them with:

```bash
uv sync --extra wrappers
```

**JaxMARL.** `JaxMARLEnv` is a JaxMARL `MultiAgentEnv`: observations, actions, rewards and dones are dicts keyed by agent, it is still pure JAX, and JaxMARL's own wrappers such as `LogWrapper` work on it.

```python
import jax
import bluffjax
from bluffjax.wrappers import JaxMARLEnv

env = JaxMARLEnv(bluffjax.make("leduc_holdem"))
obs, state = env.reset(jax.random.key(0))
avail = env.get_avail_actions(state)  # {"agent_0": mask, "agent_1": mask}
actions = {agent: avail[agent].argmax() for agent in env.agents}
obs, state, rewards, dones, infos = env.step(jax.random.key(1), state, actions)
```

Turn-based games follow JaxMARL's Hanabi convention: every agent sends an action at every step, but only the action of the player to move is played. The others observe zeros and may only play the extra no-op (`env.noop_action`), so nobody sees another player's observation.

**PettingZoo.** `PettingZooAECEnv` wraps the turn-based games and `PettingZooParallelEnv` the simultaneous-move ones (also usable turn by turn through PettingZoo's `parallel_to_aec`). Observations are `{"observation", "action_mask"}` dicts of NumPy arrays, as in PettingZoo's classic games, and `reset(seed=...)` replays the same games for the same seed.

```python
import numpy as np
import bluffjax
from bluffjax.wrappers import PettingZooAECEnv

env = PettingZooAECEnv(bluffjax.make("kuhn_poker"))
env.reset(seed=42)
for agent in env.agent_iter():
    obs, reward, termination, truncation, info = env.last()
    action = None if termination or truncation else np.flatnonzero(obs["action_mask"])[0]
    env.step(action)
```

A game cut off at the horizon (Bluff) shows up as a truncation: `truncations` in PettingZoo, `infos["truncated"]` in JaxMARL. [`bluffjax/wrappers/demo.py`](bluffjax/wrappers/demo.py) runs each wrapper with random legal actions: `uv run --extra wrappers python bluffjax/wrappers/demo.py`.

## ⚡ Speed

Throughput grows log-linearly with the number of parallel environments. At 10,000 environments every game produces at least 10⁷ samples/s on a single GPU, and the lightest exceed 10⁸.

<p align="center">
  <img src="bluffjax/graphics/readme/throughput_memory.png" alt="Samples per second and peak memory against number of parallel environments, for all ten games" width="90%"/>
  <br/><sub>1000 random steps on an RTX 6000 Ada, mean of 10 seeds.</sub>
</p>

On the games other libraries share with BluffJAX, it matches or beats PGX, the GPU-based library. It is at least **10× faster than the CPU libraries** (OpenSpiel, RLCard, PettingZoo) from 1,000 environments up, and it is faster even with no parallelism at all.

<p align="center">
  <img src="bluffjax/graphics/readme/vs_libraries.png" alt="Throughput of BluffJAX, PGX, OpenSpiel, RLCard and PettingZoo on Kuhn, Leduc, Limit and No-Limit Hold'em" width="100%"/>
  <br/><sub>GPU: one RTX 6000 Ada. CPU: 16-core AMD Ryzen 9 with Python multiprocessing.</sub>
</p>

<details>
<summary><b>Scaling to multiple GPUs</b></summary>
<br/>
<p align="center">
  <img src="bluffjax/graphics/readme/multi_gpu.png" alt="Throughput on one vs four RTX 6000 Ada GPUs" width="90%"/>
  <br/><sub>Four GPUs give 2.3× the throughput on average (10,000 environments per GPU).</sub>
</p>
</details>

## 📈 Baselines

Training scripts live in [`bluffjax/examples/`](bluffjax/examples):

| | CFR | Deep CFR | PPO | PQN | PPO-NFSP | PQN-NFSP | ReBeL |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Kuhn Poker | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Leduc Hold'em | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | |
| Heads-up Limit / No-Limit Hold'em | | | | | ✅ | ✅ | ✅ |
| Goofspiel, Kemps, 5-Card Draw, 7-Card Stud, Werewolf, Bluff | | | | | ✅ | ✅ | |

```bash
uv run --extra baselines python bluffjax/examples/kuhn/kuhn_cfr.py         # tabular CFR
uv run --extra baselines python bluffjax/examples/kuhn/kuhn_ppo_nfsp.py    # PPO-NFSP in self-play
```

PPO-NFSP and PQN-NFSP run the same code ([`nfsp_common.py`](bluffjax/examples/nfsp_common.py)) with the same hyperparameters in every game. The evaluated policy is the average policy; the checkpoints hold the average policy and the best response.

`--extra baselines` adds the training dependencies: `distrax`, `optax`, `chex`, `hydra-core` and `wandb`. Each training script reads its `config_*.yaml` through Hydra, so you can override any key on the command line. A script trains `num_seeds` seeds in parallel on one GPU with `jax.vmap`. Add `wandb=true` to log them to [Weights & Biases](https://wandb.ai), one run per seed, grouped by job. Set `WANDB_MODE=offline` to keep the runs local. Wherever you launch from, scripts that save checkpoints write them to `checkpoints/<game>/`, and Hydra writes its config and log to `outputs/`, both at the repo root and gitignored.

On the solved games, exploitability is measured exactly. The uniform random policy scores 0.4583 on Kuhn and 2.3736 on Leduc, matching OpenSpiel. Two-player Goofspiel with `num_cards` N ≤ 6 also has an exact exploitability (in points, over every public state: 150 to 632,420 of them for N = 3 to 6), where uniform play scores (N² − 1) / 6.

<table>
  <tr>
    <td width="50%"><img src="bluffjax/graphics/readme/exploitability_kuhn.png" alt="Exploitability on Kuhn Poker"/></td>
    <td width="50%"><img src="bluffjax/graphics/readme/exploitability_leduc.png" alt="Exploitability on Leduc Hold'em"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Kuhn Poker</sub></td>
    <td align="center"><sub>Leduc Hold'em (legend applies to both)</sub></td>
  </tr>
</table>

<details>
<summary><b>Heads-up Texas Hold'em against a ReBeL opponent</b></summary>
<br/>
<table>
  <tr>
    <td width="50%"><img src="bluffjax/graphics/readme/holdem_limit.png" alt="Chips per hand in Limit Hold'em"/></td>
    <td width="50%"><img src="bluffjax/graphics/readme/holdem_nolimit.png" alt="Chips per hand in No-Limit Hold'em"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Limit</sub></td>
    <td align="center"><sub>No-Limit</sub></td>
  </tr>
</table>
<sub>Chips per hand against a ReBeL opponent trained for 5×10⁶ samples. Each algorithm trains in self-play for 10⁷ samples; 10 seeds; dashed line = break-even.</sub>
</details>

## 📝 Citation

```bibtex
@article{reddi2026bluffjax,
  title   = {BluffJAX: Adversarial Imperfect Information Games in JAX},
  author  = {Reddi, Aryaman and Peters, Jan and D'Eramo, Carlo},
  journal = {arXiv preprint arXiv:2610.07686},
  year    = {2026}
}
```
