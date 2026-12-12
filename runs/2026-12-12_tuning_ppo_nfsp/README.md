# Tuning of PPO-NFSP (2026-12-12)

The tuning protocol of `bluffjax/benchmarking/tuning/protocol.md`, run as committed: 32 configurations
(`configs.json`), each in Leduc Hold'em and 5-card Goofspiel, 3 seeds (`seed=1000 num_seeds=3`), 1e9 environment
steps, exact exploitability of the average policy every 100 updates and after the last.

- Machine: IAS SLURM cluster, RTX 3090 for every run (nodes gn01–gn05), SLURM array 270647 (64 tasks),
  commit 9e29bed. Started 2026-12-12 09:48, last run finished 17:07. No run failed.
- Score (`score.py`): final exploitability ÷ that of uniform random play (Leduc 2.373611, 5-card Goofspiel 4.0),
  averaged over the 3 seeds, then over the two games. Lower is better.
- Frozen: the best configuration (`frozen.json`, written into every game's `config_ppo_nfsp.yaml` by `freeze.py`).

| Method | Frozen config | Score | Leduc expl. | Goofspiel-5 expl. | Score of config 0 (default) | Runner-up | Configs below 1 |
|---|---|---|---|---|---|---|---|
| PPO-NFSP | 8 | 0.0572 | 0.0662 | 0.3457 | 0.0639 | 0.0604 (c11) | 32 |

The frozen configuration's `gae_lambda` is 0.7999999999999998, the value the search space's grid produced and the
tuning runs used; it is written unrounded so the final runs use exactly the tuned settings.

## Files

- `scores.csv`: every configuration's score, its two per-game ratios and the mean final exploitability per game.
- `runs/ppo_nfsp_<game>_c<config>/`: the run's resolved `config.yaml` and `exploitability.jsonl.gz`, every record of
  every seed that carries an exact evaluation (the full per-update logs and the checkpoints stay on the cluster
  under `~/dmlr-work/tuning/runs/`).
- `logs/270647_<task>.out.gz`: the SLURM output of every task (node, GPU, commit, the full command).
