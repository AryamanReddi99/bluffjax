# Tuning of PPO, PQN and MMD (2026-12-12)

The tuning protocol of `bluffjax/benchmarking/tuning/protocol.md`, run as committed: 32 configurations per method
(`configs.json`), each in Leduc Hold'em and 5-card Goofspiel, 3 seeds (`seed=1000 num_seeds=3`), 1e9 environment
steps, exact exploitability every 100 updates and after the last.

- Machine: IAS SLURM cluster, RTX 3090 for every run (nodes gn01–gn05), SLURM array 269970 (192 tasks),
  commit e632d82. Started 2026-12-12 01:35, last run finished ~10:30. No run failed.
- Score (`score.py`): final exploitability ÷ that of uniform random play (Leduc 2.373611, 5-card Goofspiel 4.0),
  averaged over the 3 seeds, then over the two games. Lower is better.
- Frozen: the best configuration per method (`frozen.json`, written into every game's `config_<method>.yaml` by
  `freeze.py`).

| Method | Frozen config | Score | Leduc expl. | Goofspiel-5 expl. | Score of config 0 (default) | Runner-up | Configs below 1 |
|---|---|---|---|---|---|---|---|
| PPO | 14 | 0.0980 | 0.2820 | 0.3086 | 1.0274 | 0.0980 (c28) | 17 |
| PQN | 29 | 0.9777 | 1.1833 | 5.8278 | 0.9821 | 0.9821 (c0) | 2 |
| MMD | 20 | 0.0559 | 0.1585 | 0.1799 | 0.6494 | 0.0703 (c25) | 19 |

PQN is evaluated as its greedy policy (argmax of Q), a deterministic policy, which in 5-card Goofspiel is more
exploitable than uniform play for every configuration.

## Files

- `scores.csv`: every configuration's score, its two per-game ratios and the mean final exploitability per game.
- `runs/<method>_<game>_c<config>/`: the run's resolved `config.yaml` and `exploitability.jsonl.gz`, every record of
  every seed that carries an exact evaluation (the full per-update logs, 17 GB, and the checkpoints stay on the
  cluster under `~/dmlr-work/tuning/runs/`).
- `logs/269970_<task>.out.gz`: the SLURM output of every task (node, GPU, commit, the full command).
