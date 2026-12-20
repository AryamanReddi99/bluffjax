# Bluff baseline suite: 4 players, 7 ranks, step limit 5000

Head-to-head: 1000 deals per checkpoint pair, each deal played 4 times with the row's seat rotated; checkpoints per participant: PPO-NFSP 10, PQN-NFSP 10, PPO 10, PQN 10, MMD 10, R-NaD 10, Heuristic 1, Random 1. The row's method sits in one seat and three copies of the column's method in the others. The last column is the exploiter's gain per game against three copies of the row (mean and range over the row's exploiters, one per trained seed, 1e9 steps each; higher is more exploitable).

## Return of the row's seat (± 95% CI over checkpoint pairs)

| one seat \ three seats | PPO | PQN | MMD | PPO-NFSP | PQN-NFSP | R-NaD | Heuristic | Random | exploiter gain |
|---|---|---|---|---|---|---|---|---|---|
| PPO | -0.00 ± 0.00 | -0.18 ± 0.01 | -0.08 ± 0.00 | -0.04 ± 0.01 | +0.75 ± 0.17 | +0.96 ± 0.00 | +0.25 ± 0.01 | +0.97 ± 0.00 | 0.28 (0.27-0.30) |
| PQN | +0.09 ± 0.01 | -0.01 ± 0.00 | -0.05 ± 0.01 | +0.08 ± 0.01 | +0.65 ± 0.14 | +0.99 ± 0.00 | +0.42 ± 0.02 | +0.99 ± 0.00 | 0.18 (0.16-0.21) |
| MMD | +0.02 ± 0.01 | -0.17 ± 0.01 | -0.01 ± 0.00 | -0.00 ± 0.01 | +0.77 ± 0.16 | +0.96 ± 0.00 | +0.28 ± 0.01 | +0.98 ± 0.00 | 0.18 (0.17-0.20) |
| PPO-NFSP | -0.01 ± 0.01 | -0.14 ± 0.01 | -0.17 ± 0.00 | -0.00 ± 0.00 | +0.54 ± 0.15 | +0.97 ± 0.00 | +0.17 ± 0.02 | +0.98 ± 0.00 | 0.21 (0.21-0.22) |
| PQN-NFSP | -0.71 ± 0.17 | -0.75 ± 0.14 | -0.82 ± 0.17 | -0.63 ± 0.16 | -0.00 ± 0.02 | +0.82 ± 0.05 | -0.59 ± 0.27 | +0.95 ± 0.01 | 0.85 (0.20-0.98) |
| R-NaD | -0.95 ± 0.01 | -1.06 ± 0.02 | -1.05 ± 0.01 | -1.01 ± 0.01 | -1.15 ± 0.19 | +0.00 ± 0.01 | -1.34 ± 0.03 | +0.59 ± 0.05 | 1.00 (1.00-1.00) |
| Heuristic | -0.31 ± 0.01 | -0.57 ± 0.02 | -0.52 ± 0.01 | -0.29 ± 0.01 | +0.53 ± 0.22 | +0.99 ± 0.00 | -0.00 ± 0.00 | +0.99 ± 0.00 | 0.98 (0.97-0.98) |
| Random | -1.06 ± 0.00 | -1.18 ± 0.02 | -1.19 ± 0.01 | -1.12 ± 0.01 | -1.41 ± 0.09 | -0.68 ± 0.02 | -1.68 ± 0.02 | +0.01 ± 0.02 | 1.00 (1.00-1.00) |

## How often the row's seat goes out first (an equal share is 0.25)

| one seat \ three seats | PPO | PQN | MMD | PPO-NFSP | PQN-NFSP | R-NaD | Heuristic | Random | exploiter gain |
|---|---|---|---|---|---|---|---|---|---|
| PPO | 0.25 | 0.20 | 0.19 | 0.23 | 0.76 | 0.95 | 0.31 | 0.97 | 0.28 (0.27-0.30) |
| PQN | 0.27 | 0.24 | 0.17 | 0.25 | 0.63 | 0.98 | 0.41 | 0.99 | 0.18 (0.16-0.21) |
| MMD | 0.28 | 0.22 | 0.25 | 0.26 | 0.77 | 0.96 | 0.34 | 0.98 | 0.18 (0.17-0.20) |
| PPO-NFSP | 0.26 | 0.23 | 0.16 | 0.25 | 0.60 | 0.97 | 0.34 | 0.98 | 0.21 (0.21-0.22) |
| PQN-NFSP | 0.07 | 0.08 | 0.06 | 0.09 | 0.15 | 0.80 | 0.13 | 0.93 | 0.85 (0.20-0.98) |
| R-NaD | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.26 | 0.00 | 0.59 | 1.00 (1.00-1.00) |
| Heuristic | 0.30 | 0.23 | 0.22 | 0.26 | 0.60 | 0.98 | 0.25 | 0.99 | 0.98 (0.97-0.98) |
| Random | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.25 | 1.00 (1.00-1.00) |

Check: Random against Random returns +0.005 ± 0.024.

## Exploiter gain per trained seed

|  | seeds | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO | 10 | 0.28 | 0.28 | 0.28 | 0.30 | 0.27 | 0.28 | 0.27 | 0.28 | 0.28 | 0.28 |
| PQN | 10 | 0.21 | 0.18 | 0.21 | 0.18 | 0.17 | 0.16 | 0.18 | 0.17 | 0.18 | 0.17 |
| MMD | 10 | 0.19 | 0.18 | 0.20 | 0.18 | 0.17 | 0.18 | 0.17 | 0.18 | 0.17 | 0.19 |
| PPO-NFSP | 10 | 0.22 | 0.22 | 0.21 | 0.21 | 0.21 | 0.22 | 0.21 | 0.21 | 0.21 | 0.22 |
| PQN-NFSP | 10 | 0.89 | 0.85 | 0.20 | 0.92 | 0.86 | 0.93 | 0.98 | 0.98 | 0.93 | 0.98 |
| R-NaD | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Heuristic | 10 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 |
| Random | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Self-play behaviour over the last 2% of training (mean of the seeds)

For the two NFSP methods these are the plays of the average policy; for PQN the plays under its exploration rate at the end of training.

|  | seeds | game length | cut off | lie rate | lies when a true claim was possible | free-lead lie rate | cards per claim | claims challenged | challenge precision | provable lies challenged | lies unchallenged | went out on a lie |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO | 10 | 119.0 | 0.00 | 0.35 | 0.11 | 0.39 | 2.01 | 0.61 | 0.50 | 0.74 | 0.14 | 0.06 |
| PQN | 10 | 79.4 | 0.00 | 0.12 | 0.05 | 0.04 | 1.66 | 0.35 | 0.18 | 0.98 | 0.48 | 0.07 |
| MMD | 10 | 160.0 | 0.00 | 0.31 | 0.06 | 0.35 | 2.04 | 0.64 | 0.44 | 0.71 | 0.10 | 0.03 |
| PPO-NFSP | 10 | 85.5 | 0.00 | 0.09 | 0.04 | 0.03 | 1.67 | 0.46 | 0.14 | 0.96 | 0.33 | 0.05 |
| PQN-NFSP | 10 | 3887.1 | 0.73 | 0.76 | 0.49 | 0.76 | 2.58 | 0.91 | 0.78 | 0.74 | 0.05 | 0.05 |
| R-NaD | 10 | 394.7 | 0.00 | 0.86 | 0.49 | 0.87 | 2.50 | 0.90 | 0.87 | 0.64 | 0.08 | 0.38 |
