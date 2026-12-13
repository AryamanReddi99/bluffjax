# Tuning of R-NaD (2026-12-12/13)

The tuning protocol of `bluffjax/benchmarking/tuning/protocol.md`, run as committed: 32 configurations
(`configs.json`), each in Leduc Hold'em and 5-card Goofspiel, 3 seeds (`seed=1000 num_seeds=3`), 1e9 environment
steps (Leduc 888000 learner steps of 280 envs x 4 steps; 5-card Goofspiel 780000 learner steps of 320 envs x 4 steps,
256 episodes per learner step), exact exploitability of the policy every 4000 (Leduc) and 5000 (Goofspiel) learner
steps and after the last.

- Machine: IAS SLURM cluster, RTX 3090 for every run (nodes gn01, gn03–gn05), SLURM array 270649 (64 tasks),
  commit 9e29bed. Started 2026-12-12 21:06, last run finished 2026-12-13 01:00. No run failed.
- Score (`score.py`): final exploitability ÷ that of uniform random play (Leduc 2.373611, 5-card Goofspiel 4.0),
  averaged over the 3 seeds, then over the two games. Lower is better.
- Frozen: the best configuration (`frozen.json`, written into every game's `config_rnad.yaml` by `freeze.py`).

| Method | Frozen config | Score | Leduc expl. | Goofspiel-5 expl. | Score of config 0 (default) | Runner-up | Configs below 1 |
|---|---|---|---|---|---|---|---|
| R-NaD | 0 | 0.0851 | 0.0746 | 0.5554 | 0.0851 | 0.0862 (c29) | 32 |

The best configuration is config 0, OpenSpiel's RNaDConfig defaults, so the per-game configs keep their settings.

## Files

- `scores.csv`: every configuration's score, its two per-game ratios and the mean final exploitability per game.
- `runs/rnad_<game>_c<config>/`: the run's resolved `config.yaml` and `exploitability.jsonl.gz`, every record of
  every seed that carries an exact evaluation (the full per-update logs and the checkpoints stay on the cluster
  under `~/dmlr-work/tuning/runs/`).
- `logs/270649_<task>.out.gz`: the SLURM output of every task (node, GPU, commit, the full command).
