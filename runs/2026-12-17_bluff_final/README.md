# Bluff: final runs and evaluation on the redesigned game (2026-12-17/18)

The six methods on the redesigned Bluff (card-by-card claims, the share reward, the observation of
`bluffjax/environments/bluff/rules.md`) at 4 players, 7 ranks (28 cards) and a step limit of 5000: PPO, PQN, MMD,
PPO-NFSP, PQN-NFSP and R-NaD, 10 seeds (`seed=2000 num_seeds=10`) of 1e9 environment steps each, with a checkpoint at
half and at the end of training. Then one frozen-opponent exploiter of 1e9 steps against the full checkpoint of every
trained seed (60), ten exploiter seeds each against Random and against the Heuristic, and the head-to-head of the six
methods, the Heuristic and Random at both checkpoints. The Bluff rows of `runs/2026-12-13_final` are of the
earlier game (3 players, 13 ranks, step limit 500).

`summary/tables.md` has the tables: the head-to-head (return and how often the seat goes out first) with the
exploiter gain as a last column, the exploiter gain per seed, and the self-play behaviour of every method.

## Settings

Each method's frozen tuning configuration (`bluffjax/benchmarking/tuning/frozen.json`) as in
`bluffjax/examples/bluff/config_METHOD.yaml` of this commit, which differ from the other games' in:

- the env: `num_agents: 4`, `num_ranks: 7`, `horizon: 5000`. A game still going at the step limit is cut off and pays
  nothing (a truncation in training);
- `vf_clip: 0.16` for PPO, PPO-NFSP, MMD and the exploiter (0.2 x 0.79, the std of a game's return under random play
  at this size);
- PPO's discount: `gamma: 0.99` in place of the frozen 0.96 (`freeze.py`, `GAME_OVERRIDES`). The other methods keep
  theirs (PQN 0.995, MMD 0.9975, PPO-NFSP and PQN-NFSP 1.0);
- R-NaD's rollout shape, which is not part of its frozen settings: its training window holds a whole step limit
  before the new steps, so 8 envs x 5000 steps = 40,000 transitions per learner step and 25,000 learner steps = 1e9
  env steps (`runs/2026-12-13_final`, step limit 500: 128 envs x 500 steps, 15,600 learner steps).

## Results in short

- PPO, PQN, MMD and PPO-NFSP beat three Heuristics (return +0.17 to +0.42, going out first in 0.31 to 0.41 of the
  games against an equal share of 0.25) and Random (+0.97 to +0.99). Their exploiter gains are 0.18 to 0.28, against
  0.98 for the Heuristic and 1.00 for Random.
- PQN-NFSP fails in 9 of its 10 seeds: 68 to 90% of their self-play games are cut off at the step limit at the end
  of training and the exploiter gains 0.85 to 0.98; the tenth seed has gain 0.20.
- R-NaD stays close to Random: +0.59 against three Random, it never goes out first against PPO, PQN, MMD or PPO-NFSP,
  and the exploiter gains 1.00 in every seed. Whether its rollout shape or the number of learner steps is the cause
  was not tested.

## Side check, not part of the suite

`side/pqn_nfsp_gamma99/`: PQN-NFSP as above but with `gamma=0.99`, 5 seeds (`seed=2000 num_seeds=5`), 1e9 steps,
training only. All 5 seeds end with self-play games of 99 to 101 steps and none cut off. No exploiter or head-to-head
was run on it.

## Machines and code

- **Code:** the runs were made from a copy of the working tree before it was committed. Its `bluffjax/` is this
  commit's but for the Bluff configs, which then still held the earlier size: the settings above were passed on the
  command line (`scripts/game.sh`, `scripts/train_job.sh`). Every run's resolved `config.yaml` equals this commit's
  config with the run's `seed`, `num_seeds`, `save_dir` and `job_type`.
- **Training:** IAS SLURM cluster, one GPU per program: NVIDIA RTX A5000 for PPO, PQN, MMD, PPO-NFSP and PQN-NFSP,
  NVIDIA GeForce RTX 3090 for R-NaD; jobs 289922 to 289929. PPO-NFSP and PQN-NFSP ran as two programs of 5 seeds
  (`seed=2000` and `seed=2005`), because 10 seeds of their reservoir buffers do not fit a 24 GB card; the others as
  one program of 10 seeds. Started 2026-12-17 17:00 CET; 1 h 3 min (PQN) to 2 h 32 min (MMD), R-NaD 9 h 36 min.
- **Exploiters against the methods:** same cluster, RTX A5000 or RTX 3090 (the first line of each
  `logs/slurm/bs_x_*.out.gz` names the GPU), jobs 289930 to 289941, 12 to 15 minutes each. **Against Random and the
  Heuristic:** one program of 10 exploiter seeds each on an NVIDIA GeForce RTX 3080, 55 and 57 minutes.
- **Head-to-head:** same cluster, RTX A5000, job 290506, 54 minutes; 1000 mirrored deals per checkpoint pair.
- **Side check:** same cluster, RTX A5000, job 290516, 1 h 11 min.
- Every program exited 0. Checked: every run has its 10 half and 10 full checkpoints; each exploiter evaluation
  names the run and seed it should, trained for 1e9 steps and was evaluated on over 1e6 games; the head-to-head has
  10 checkpoints per method, and Random against Random returns +0.005 ± 0.024.

## Files

- `summary/tables.md`: the tables, written by `scripts/report.py` from the head-to-head output (with its per-game
  `.npz`), the exploiter evaluations and the full training logs.
- `runs/<method>/<run>/`: the run's resolved `config.yaml`, `results_thinned.jsonl.gz` (every 100th update and each
  seed's last; the full per-update logs stay on the cluster) and the `half/` and `full/` checkpoints.
- `exploiter/<job>/`: each exploiter run's `config.yaml` and `evaluation.json` (`bluff_<method>_s<i>_full_*`: against
  seed i of the method, counted over its run directories in order; `bluff_random_*`, `bluff_heuristic_*`).
- `h2h/`: `manifest.json` and `bluff_{half,full}.{json,md}` (the per-game `.npz` arrays are left out).
- `side/pqn_nfsp_gamma99/<run>/`: as `runs/`.
- `scripts/`: the job scripts as they ran (`train_job.sh`, `exploit_job.sh`, `h2h_job.sh`,
  `side_pqn_nfsp_gamma99.sh`, with `game.sh` and the per-machine `env_*.sh`) and `report.py`. The paths in them are
  those of the machines they ran on.
- `logs/programs/`: the output of every training, exploiter and head-to-head program; `logs/slurm/`: the job logs
  (host, GPU, job id, exit code and wall time of each program).
