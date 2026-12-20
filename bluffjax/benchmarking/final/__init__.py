"""
Evaluation of the final training runs: every method in every game, from a
manifest of run directories, into the tables of results.

    python -m bluffjax.benchmarking.final plan MANIFEST OUT_DIR [options]
    python -m bluffjax.benchmarking.final evaluate MANIFEST OUT_DIR [options]
    python -m bluffjax.benchmarking.final aggregate MANIFEST OUT_DIR
    python -m bluffjax.benchmarking.final bundle MANIFEST OUT_DIR DEST

MANIFEST (JSON) lists the runs:
    {"runs": [{"method": "ppo", "game": "goofspiel", "num_cards": 4,
               "run_dir": "..."}, ...]}
method the training script's (ppo, pqn, mmd, ppo_nfsp, pqn_nfsp, rnad),
game the configs' env_name (kuhn_poker, leduc_poker, hul, hunl,
five_card_draw, seven_card_stud, goofspiel, bluff, kemps, werewolf),
num_cards for Goofspiel only. A run directory is one run of a training
script ({save_dir}/{job_type}_{timestamp}/, run_utils.py) with its vmapped
seeds, half/ and full/ checkpoints; a method may have several runs in a
setting (their seeds are concatenated). Every run is checked (runs.py): its
config's game, method, card count, no sweep, every checkpoint present, and
the same env_kwargs in all runs of a setting.

The pipeline:
1. plan (jobs.py): the head-to-head manifests and the job lists with SLURM
   array scripts for steps 2 to 4.
2. evaluate (checkpoints.py), per setting: every checkpoint at half and full
   loaded as the head-to-head plays it; the exact exploitability (Kuhn,
   Leduc, Goofspiel with at most 6 cards), checked against the training
   run's own exact evaluation in results.jsonl where it has one at the
   checkpoint's step; the strategy metrics (bluffjax.metrics) from the
   policy table (Kuhn, Leduc) or from self-play games of the checkpoint
   with a random stream of their own.
3. head-to-head (bluffjax/examples/head_to_head/evaluate.py), per setting:
   every seed pair of the six methods, Heuristic and Random, mirrored deals.
4. exploiter (bluffjax/examples/exploiter_common.py and the
   <game>/<game>_exploiter.py scripts), per frozen checkpoint: a PPO best
   response trained against it (1e8 env steps x 3 exploiter seeds).
5. aggregate (aggregate.py): the tables (markdown and CSV) of all of them,
   mean and 95% confidence interval over the seeds; bundle copies them with
   the runs' configs and logs into one directory to archive.

OUT_DIR layout: plan/, checkpoints/, h2h/{setting}/, exploiter/{setting}/,
logs/, summary/ (each module's docstring has its files).
"""
