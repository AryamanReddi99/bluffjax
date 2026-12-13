# Final runs and evaluation (2026-12-12/13)

Every method in every setting with its frozen tuning configuration (`bluffjax/benchmarking/tuning/frozen.json`):
PPO-NFSP, PQN-NFSP, PPO, PQN, MMD and R-NaD in the ten games, Goofspiel at 13 cards (the ten-game tables) and at 4, 5
and 6 cards (the exact-exploitability table). 78 runs, each 10 seeds (`seed=2000 num_seeds=10`) of 1e9 environment
steps, with a checkpoint at half and at the end of training. Then the evaluation of
`bluffjax/benchmarking/final/` over all 78 runs: exact exploitability where it is computable, the frozen-opponent
exploiter, head-to-head with Heuristic and Random, and the per-game strategy metrics, at both checkpoints.

`summary/tables.md` has every table; `bluffjax/benchmarking/final/aggregate.py` describes each one.

## Machines and commits

- **Training, PPO / PQN / MMD / PPO-NFSP** (52 runs): RAI Determined cluster, one NVIDIA A100-SXM4-80GB per run,
  commit 4c6e9ab. **PQN-NFSP** (13 runs): same cluster and GPU, commit 2d24cba. Started 2026-12-12 17:25 CET, last
  finished 2026-12-13 02:47; 14 min (PQN Kuhn) to 7 h 7 min (PPO-NFSP Kemps).
- **Training, R-NaD** (13 runs): IAS SLURM cluster, NVIDIA GeForce RTX 3090 for every run, commit 2da0ac4, jobs
  271410–271422. Started 2026-12-13 01:16 CET, last finished 09:20; 38 min (Kuhn) to 8 h 4 min (Kemps).
  R-NaD Goofspiel at n cards uses 64n environments and 1e9/(256n) learner steps rounded down to 10000.
- `jobs.csv`: every run's cluster, GPU, commit, job id and wall time. Identical runs give different numbers on
  different GPU types, so R-NaD (RTX 3090) and the other methods (A100) ran on different hardware.
- **Evaluation**: RAI Determined, one A100 per command, commit 2da0ac4 (the evaluation code is unchanged since);
  aggregation and this bundle with commit a22fc95. 1560 exploiter jobs (78 runs × 10 seeds × 2 checkpoints), 13
  `evaluate` lines and 13 head-to-head lines (one per setting), run as 69 commands on 2026-12-13 between 01:49 and
  11:15 CET. Every command exited 0 with no traceback. Head-to-head plays 1000 mirrored deals per seed pair.
- Checks recorded in `summary/summary.json`: no checkpoint, exploiter or head-to-head result is missing; the
  exact exploitability recomputed by `evaluate` matches the value the training run logged at the same checkpoint
  in all 330 cases where both exist (largest difference 1.1e-6); no duplicated exploiter result.

## Files

- `summary/`: `tables.md` and the CSVs behind it (`exploitability.csv`, `exploiter.csv`, `head_to_head.csv`,
  `head_to_head_field.csv`, `strategy_metrics.csv`), and `summary.json`.
- `runs/<setting>/<method>/<run>/`: the run's resolved `config.yaml`, `results_thinned.jsonl.gz` (every record with
  an exact evaluation, every record without a step, every 100th step, and each seed's last; the full per-update logs,
  123–520 MB per run, stay on the Determined workspace and the SLURM cluster) and the `half/` and `full/`
  checkpoints (746 MB in all).
- `checkpoints/<setting>.jsonl`: the output of `evaluate` per checkpoint (exact exploitability, strategy metrics).
- `exploiter/<setting>/<job>/`: each exploiter run's `config.yaml` and `evaluation.json`.
- `h2h/<setting>/<setting>_{half,full}.{json,md}`: head-to-head results (the per-game `.npz` arrays are left out).
- `plan/`: the evaluation plan (`evaluate.txt`, `h2h.txt`, `exploiter.txt`, `exploiter.jsonl`, `h2h/*.json`) and
  the snapshots the Determined commands worked through: `batch_b1.txt`–`batch_b4.txt` (exploiter jobs, planned as
  the training runs finished; each leaves out the jobs of the earlier ones), `evaluate_s1.txt`/`h2h_s1.txt` (the 12
  settings other than Kemps) and `evaluate_s2.txt`/`h2h_s2.txt` (Kemps). The `.sbatch` files are the plan's SLURM
  form, not used here.
- `manifest.json`: the 78 runs (method, game, run directory on the Determined workspace).
- `logs/training/`: the output of every training run (`<run>.out.gz` from Determined, `slurm_<job>_<run>.out.gz`
  from SLURM); the first line names the host, GPU, commit and job.
- `logs/evaluation/<list>_<lines>_<command>.log.gz`: the output of every evaluation command.
