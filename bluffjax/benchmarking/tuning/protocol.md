# Tuning protocol

Fixed before any tuning run, after Rudolph et al.: every method gets the same budget of random configurations, scored
the same way, and one configuration per method is then used unchanged in every game.

## Methods and games

- Methods: PPO, PQN, MMD (self-play, `examples/{ppo,pqn,mmd}_common.py`), PPO-NFSP, PQN-NFSP
  (`examples/nfsp_common.py`) and R-NaD (`examples/rnad_common.py`), each added here with its search space before any
  of its tuning runs.
- Tuning games: Leduc Hold'em and Goofspiel with 5 cards (`env_kwargs.num_cards=5`), the two games with an exact
  exploitability that are large enough to separate configurations.

## Configurations

- `search_spaces.py` lists, per method, every tuned hyperparameter with its default and its range: the default times
  (or, for discounts and trace decays, 1 minus the default's complement times) a power of 2, the exponent drawn
  uniformly from the listed set, independently per hyperparameter.
- `BASE` settings are applied to every game's config of the method, so one configuration means the same thing in every
  game. The defaults are the Leduc config values. NFSP keeps its Leduc-tuned learning-rate schedules and gamma 1.0
  (undiscounted, as in the NFSP paper); its spaces cover the best response's hyperparameters and the NFSP ones
  (anticipatory eta, SL learning rate, SL steps per update, reservoir capacity, and PPO-NFSP's SL target temperature).
  R-NaD's defaults are OpenSpiel's RNaDConfig. It takes one gradient step per learner step, and its run is matched
  to PPO's on both totals (`BASE`): 244128 learner steps, PPO's gradient steps (15258 updates × 4 epochs × 4
  minibatches), of 4096 transitions each, PPO's 999948288 environment steps. The batch is therefore not tuned; every
  game's config splits the 4096 transitions into `num_envs` × `num_steps_per_env_per_update`
  (`tests/test_tuning.py` checks the match in every game). Only the environment, its settings, that split, and
  PPO/MMD's `vf_clip` (0.2 × the standard deviation of one player's return under uniformly random play, a reward
  scale) stay per game.
- 32 configurations per method: configuration 0 is the default, configurations 1–31 are drawn with numpy
  `default_rng(20261211 + METHOD_INDEX[method])`. They are written out in `configs.json` (regenerate with
  `python -m bluffjax.benchmarking.tuning.search_spaces`; `tests/test_tuning.py` checks the file matches).

## Runs

- Each configuration runs in each tuning game for 3 seeds (`seed=1000 num_seeds=3`; the scripts derive the seeds as
  `jax.random.split(PRNGKey(seed), num_seeds)`) at the full budget of 1e9 environment steps, with half and full
  checkpoints. The exact exploitability is evaluated every 100 updates (R-NaD: every 2543 learner steps) and after
  the last one (evaluation has its own random stream and does not change training).
- All tuning runs use one GPU type (RTX 3090 on the SLURM cluster), except R-NaD's (below).

## Selection

- Score of a configuration (`score.py`): the final exploitability of each seed, divided by the exploitability of
  uniformly random play in that game (Leduc 2.373611, 5-card Goofspiel 4.0), averaged over the 3 seeds, then over the
  two games. Lower is better. For NFSP the evaluated policy is the average policy.
- A configuration whose run fails (for example diverges to NaN) in either game is scored as failed and is not
  selected; failures are reported.
- The configuration with the best score is frozen for the method and used unchanged in every game. One exception,
  made after the tuning: PPO in Bluff runs `gamma: 0.99` (`freeze.py`, `GAME_OVERRIDES`).
- Final runs use 10 fresh seeds (`seed=2000 num_seeds=10`), not the tuning seeds.

## R-NaD's tuning at the matched shape (2026-12-21)

R-NaD was first tuned (2026-12-12) with every game's batch sized to OpenSpiel's 256 episodes per learner step, which
gave it 780000 (5-card Goofspiel) and 888000 (Leduc) learner steps in the tuning games and 25000 to 1680000 in the
other games; configuration 0 was best (score 0.0851). Its learner steps were then matched to PPO's gradient steps
(Configurations, above) and the tuning was repeated unchanged at that shape (1024 envs × 4 steps in both tuning
games): the same 32 configurations, games, seeds and score. Configuration 13 is best (score 0.0713; configuration 0
scores 0.1006) and is the frozen one. These runs used RTX 3090, RTX PRO 6000 and A100 GPUs.

## Caveats, reported as they are

- NFSP's defaults come from an earlier Leduc tuning push, so it starts ahead.
- Hyperparameters tuned on small games may not transfer to the large poker games; the transfer is kept pure.
