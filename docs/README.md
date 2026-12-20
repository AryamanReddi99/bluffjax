# BluffJAX in the browser

Play all ten BluffJAX games against bots in a web page, running the real
BluffJAX JAX code client-side. Once GitHub Pages serves this folder, the demo
lives at https://aryamanreddi99.github.io/bluffjax/.

Each game's `reset`, `step_env` and `get_avail_actions` are exported with
`jax.export` to StableHLO and compiled to WebAssembly in the page by
[whlo](https://github.com/noahfarr/whlo). There is no server and no Python at
play time.

## Run it locally

```sh
cd docs && uv run python -m http.server 8000
# open http://localhost:8000/        (deep link to a game: /#werewolf)
```

You always sit in seat 0. The other seats are heuristic bots in `index.html`,
not trained policies: the scripted agents of `bluffjax/agents/`, which the
head-to-head evaluation plays as Heuristic. The Bluff, Kemps and Werewolf bots
are ports of `bluff_heuristic.py`, `kemps_heuristic.py` (keyed symbols, no
eavesdropping) and `werewolf_heuristic.py` (the informed village against the
counter-claiming werewolves); the other seven bots were written for this page
and `heuristics.py` is their port.

## Files

- `index.html`: the page, the renderer (each game is drawn from its named
  state fields) and the bots.
- `games/`: the exported StableHLO modules plus `index.json`, which names
  every state leaf.
- `vendor/whlo/`: a build of whlo (Apache-2.0, see `vendor/whlo/LICENSE`).
- `export_games.py`: regenerates `games/` from the environments.
- `verify/`: checks whlo against JAX, and the Bluff, Kemps and Werewolf bots
  against the JAX heuristics.

## After changing an environment

Re-export so the demo picks up the change. `uv run` uses the repo's locked
environment, so there is nothing else to install:

```sh
cd docs
JAX_PLATFORMS=cpu uv run python export_games.py          # all games, or: ... kuhn_poker bluff
```

A game whose demo needs constructor arguments other than the defaults lists
them in `ENV_KWARGS` in `export_games.py`. Bluff, Kemps and Werewolf are
exported at the settings of their training configs
(`bluffjax/examples/<game>/config_ppo.yaml`): Bluff with 4 players, 7 ranks and
a step limit of 5000, Werewolf with 8 players, 2 werewolves, visible votes and
revealed roles, Kemps at its defaults. Then check the exports still match JAX:

```sh
uv run python verify/make_ref.py kuhn_poker 600   # JAX rollout with random legal actions
node verify/check.mjs kuhn_poker                  # replay through whlo and compare
```

`check.mjs` compares the full state, rewards, done flags and legal-action
masks at every step. Without node, serve this folder and open
`verify/check.html?games=kuhn_poker,bluff` in a browser: it runs the same
comparison and prints a line per game. All ten games currently match JAX bit
for bit over 600 random legal moves each.

A new environment also needs a renderer and a bot in `index.html`; the
existing games show the pattern. The renderer, the rules text and the constants
at the top of a game's section in `index.html` are written for the exported
settings, so change them together with `ENV_KWARGS`.

## After changing a heuristic

The Bluff, Kemps and Werewolf bots in `index.html` have to be changed by hand
to follow `bluffjax/agents/`. Then check them against the JAX heuristics:

```sh
uv run python verify/make_bot_ref.py werewolf 8000   # the JAX heuristic's decisions in a rollout
# serve this folder and open verify/check_bots.html?games=werewolf
```

`make_bot_ref.py` records every decision of a rollout in which the players
follow the heuristic, some of the moves being random: the state, the seat, the
legal actions and how often the heuristic picks each action over 512 keys.
`check_bots.html` asks the page's bot 400 times on each of these states: it
must pick the same actions, each as often (a random choice within 0.2).

Standalone copy: https://github.com/noahfarr/bluffjax.wHLO
