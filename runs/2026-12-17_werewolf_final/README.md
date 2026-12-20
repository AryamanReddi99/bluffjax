# Werewolf: final runs and evaluation on the redesigned game (2026-12-16/17)

The six methods on the redesigned Werewolf (seer, werewolves and villagers; a claim round and a vote every day; the
observation of `bluffjax/environments/werewolf/rules.md`) with 8 players, 2 werewolves, visible votes and the role
of a voted-out player revealed: PPO, PQN, MMD, PPO-NFSP, PQN-NFSP and R-NaD, 10 seeds of 1e9 environment steps
each, with a checkpoint at half and at the end of training. Then one frozen-opponent exploiter of 1e9 steps against
the full checkpoint of every trained seed (60), ten exploiter seeds each against Random and against the Heuristic,
and the head-to-head of the six methods, the Heuristic and Random at both checkpoints. The Werewolf rows of
`runs/2026-12-13_final` are of the earlier game (with a doctor and two accusation rounds a day).

`summary/report.md` has the short tables: every method against the Heuristic and Random by side, the head-to-head
(both sides, and the row as the werewolves against the column's village), the exploiter gain with the exploiter's
win rate on each side, and the self-play behaviour. `summary/tables.md` has the tables of
`bluffjax/benchmarking/final/aggregate.py` at both checkpoints.

## Settings

Each method's frozen tuning configuration (`bluffjax/benchmarking/tuning/frozen.json`) as in
`bluffjax/examples/werewolf/config_METHOD.yaml` of this commit, which differ from the other games' in:

- the env: `num_agents: 8`, `num_werewolves: 2`, `visible_votes: true`, `reveal_roles: true` (705 observation
  entries, 22 actions, a game of at most 31 steps). The team that wins gets +10 per player and the other -10;
- `vf_clip: 1.7` for PPO, PPO-NFSP and MMD (0.2 x 8.40, the std of one player's return under random play);
- R-NaD's rollout shape, which is not part of its frozen settings: 206 envs x 31 steps = 6386 transitions per
  learner step and 156,500 learner steps = 1e9 env steps.

Three things in the runs are not what this commit's configs give:

- **Seeds.** The 10 seeds of a method are two programs of 5, `seed=0 num_seeds=5` and `seed=1 num_seeds=5` (R-NaD
  three programs: `seed=0 num_seeds=3`, `seed=1 num_seeds=4`, `seed=2 num_seeds=3`). Each program splits its own
  key, so the 10 seeds differ. Seed i of a method counts over its run directories in the order of `manifest.json`.
- **The comparison in the training logs.** The runs logged `compare_episodes=512 compare_interval=10`; the configs
  keep Leduc's 10 and 1. It changes the logs only.
- **The exploiters' value clip.** They trained with `vf_clip: 2.0` (`config_exploiter.yaml`), not 1.7.

## Known flaw: the NFSP reservoir stored a count as a flag

With two werewolves, a werewolf's observation holds how many werewolves named each player for the night's kill: 0,
1 or 2, the only entries that are not 0 or 1. PPO-NFSP and PQN-NFSP ran with `sl_obs_dtype: bool`, so the reservoir
that trains the average policy stored a 2 as a 1. The best-response side of both methods trained on the true
observations; the evaluated average policies saw the true observations but were trained on the cut ones. This
commit's configs store `uint8`, and `test_nfsp.py::test_sl_obs_dtype_is_exact` covers the game at this setting.

`summary/nfsp_bool_check.log` (`scripts/nfsp_bool_check.py`) measures how much the entry matters to the trained
policies: each of the 20 average policies plays itself over 100,000 games with the true observations and with the
werewolves' observations cut at 1. The werewolf win rate moves by +0.11 to +0.27 points for PPO-NFSP (mean +0.19)
and by -0.32 to 0.00 points for PQN-NFSP (mean -0.13). This bounds what the entry is worth to these policies, not
what policies trained on the true counts would do: that needs the two methods run again.

## Results in short

- **Exploiter gain** (mean ± 95% CI over the 10 seeds; 10 is winning every game on both sides): MMD 7.74 ± 0.15,
  PPO 8.53 ± 0.03, PPO-NFSP 9.43 ± 0.03, PQN-NFSP 9.56 ± 0.06, R-NaD 9.72 ± 0.12, PQN 10.00 ± 0.01. Against Random
  9.39 and against the Heuristic 8.81 (10 exploiter seeds each): only MMD and PPO are harder to exploit than the
  Heuristic.
- **By side** (`summary/exploiter_sides.log`, `summary/bot_exploiter_sides.log`): an exploiter playing the village
  wins 97 to 100% against every method's werewolves; one playing the werewolves wins 79% (MMD) to 100% (PQN)
  against the method's village, 94% against a random village and 88% against the Heuristic's.
- **Self-play:** the werewolves win 45% (PPO, PQN), 62% (PQN-NFSP), 67% (MMD), 71% (R-NaD) and 73% (PPO-NFSP) of
  the games; under random play 77% (`summary/random_play_metrics.json`).
- **Head-to-head:** R-NaD, PQN-NFSP, MMD and PQN win 45 to 55% against each other and 62 to 72% against the
  Heuristic. PPO-NFSP loses to every other method (21 to 32%) and to the Heuristic (24%): its village wins 25%
  against the Heuristic's werewolves, where the other methods' villages win 76 to 93%.

## Machines and code

- **Code:** the runs were made from a copy of the working tree before it was committed. Its Werewolf environment,
  metrics, bots and scripts are this commit's; the configs then held the game's defaults (6 players, 1 werewolf,
  hidden votes, no revealed roles) and the settings above were passed on the command line (`scripts/train.sh`, with
  `env_kwargs.reveal_roles=true` as its override). Every run's resolved `config.yaml` equals this commit's config
  with the run's `seed`, `num_seeds`, `save_dir` and `job_type`, but for `compare_episodes`, `compare_interval` and
  `sl_obs_dtype` as above.
- **Training:** IAS SLURM cluster, one GPU per program (NVIDIA RTX A5000, RTX A6000, RTX 6000 Ada or GeForce
  RTX 3090; the first line of each `logs/slurm/ww_*.out.gz` names it). Seeds 0 to 4 (R-NaD 0 to 2): jobs 289170 to
  289175, started 2026-12-16 21:14 CET; the others: jobs 289439 to 289445, started 2026-12-17 10:51. 42 min (PQN)
  to 2 h 6 min (PPO-NFSP) per program.
- **Exploiters against the methods:** same cluster, one job per exploiter (jobs 289476 to 289503 and 289621 to
  289652; `logs/slurm/x_*.out.gz`), 9 to 13 minutes each. **Against Random and the Heuristic:** one program of 10
  exploiter seeds each on an NVIDIA GeForce RTX 3080, 71 and 73 minutes.
- **Checkpoint metrics and head-to-head:** same cluster, RTX A5000, job 289620, 5 minutes; 16,384 self-play games
  per checkpoint, and 1000 role deals per checkpoint pair, each played with either participant as the werewolves.
- Every program exited 0. Checked: every method has its 10 half and 10 full checkpoints; each exploiter evaluation
  names the run and seed it should, trained for 999,948,288 steps and was evaluated on over 1e6 games.

## Files

- `summary/`: `report.md` (written by `scripts/report_8p2w.py`), `tables.md` and the `.csv` and `summary.json` of
  the final pipeline, `exploiter_sides.log` (each exploiter's win rate as the werewolves and as the village, 100,000
  games per number), `bot_exploiter_sides.log` (the same for the exploiters of Random and the Heuristic),
  `random_play_metrics.json` (the strategy metrics of uniformly random play) and `nfsp_bool_check.log`.
- `runs/werewolf/<method>/<run>/`: the run's resolved `config.yaml`, `results_thinned.jsonl.gz` (every 100th
  update and each seed's last; the full per-update logs stay on the cluster) and the `half/` and `full/`
  checkpoints.
- `exploiter/werewolf/<job>/`: each exploiter run's `config.yaml` and `evaluation.json`
  (`werewolf_<method>_s<i>_full_*`: against seed i of the method). `exploiter_bots/<run>/`: the same for the
  exploiters of Random (`exploit_uniform_*`) and the Heuristic (`exploit_heuristic_*`).
- `h2h/werewolf/`: `werewolf_{half,full}.{json,md}` (the per-game `.npz` arrays are left out).
- `manifest.json`, `plan/`, `checkpoints/`: the final pipeline's list of runs, its job lists and its record of
  every checkpoint's self-play metrics.
- `scripts/`: the job scripts as they ran (`train.sh` and `submit_train.sh`; `finish_seeds10.sh`, which drove
  `plan.sh`, `eval_job.sh`, `xline_job.sh` and `agg_sides_job.sh` with `env.sh` and `manifest.py`;
  `run_exploit_reveal_1e9.sh`) and the scripts behind the summaries (`exploiter_sides.py`, `bot_sides.py`,
  `uniform_rates.py`, `report_8p2w.py`, `nfsp_bool_check.py`). The paths in them are those of the machines they ran
  on.
- `logs/slurm/`: the job logs (host, GPU, job id and wall time of each program); `logs/programs/`: the output of the
  two bot-exploiter programs and the log of `finish_seeds10.sh`.
