### Against the scripted bots and random play (full checkpoints, win rate in %, 1000 role deals per checkpoint pair and side)

| Method | Werewolves vs scripted village | Werewolves vs random village | Village vs scripted werewolves | Village vs random werewolves |
|---|---|---|---|---|
| PPO | 36.0 ± 1.1 | 80.5 ± 0.8 | 75.9 ± 1.1 | 96.7 ± 0.4 |
| PQN | 49.3 ± 4.1 | 86.0 ± 0.7 | 77.4 ± 3.3 | 94.5 ± 1.5 |
| MMD | 40.2 ± 1.0 | 84.4 ± 0.7 | 83.5 ± 0.9 | 98.1 ± 0.3 |
| PPO-NFSP | 23.0 ± 2.0 | 83.2 ± 1.1 | 24.9 ± 2.8 | 58.8 ± 3.8 |
| PQN-NFSP | 50.9 ± 1.0 | 85.4 ± 0.8 | 92.7 ± 0.7 | 96.6 ± 0.4 |
| R-NaD | 58.4 ± 1.3 | 86.3 ± 0.7 | 86.2 ± 1.3 | 97.7 ± 0.4 |
| Scripted bots | 9.3 ± 1.8 | 90.8 ± 1.8 | 87.7 ± 2.0 | 99.0 ± 0.6 |
| Random play | 1.1 ± 0.6 | 78.1 ± 2.6 | 9.8 ± 1.8 | 25.7 ± 2.7 |

### Head-to-head, both sides (full; win rate in % of the row's team against the column's)

| A \ B | PPO-NFSP | PQN-NFSP | PPO | PQN | MMD | R-NaD | Heuristic | Random |
|---|---|---|---|---|---|---|---|---|
| PPO-NFSP | 49.9 | 21.5 | 32.1 | 25.2 | 21.3 | 21.6 | 24.0 | 71.0 |
| PQN-NFSP | 78.4 | 50.1 | 68.8 | 54.8 | 55.0 | 51.8 | 71.8 | 91.0 |
| PPO | 67.9 | 31.2 | 50.0 | 35.7 | 30.0 | 30.6 | 55.9 | 88.6 |
| PQN | 74.6 | 45.0 | 64.3 | 50.0 | 49.9 | 47.5 | 63.3 | 90.3 |
| MMD | 78.6 | 45.2 | 69.7 | 49.9 | 50.0 | 46.8 | 61.9 | 91.2 |
| R-NaD | 78.2 | 48.2 | 69.3 | 52.5 | 53.3 | 50.0 | 72.3 | 92.0 |
| Heuristic | 76.7 | 28.0 | 43.6 | 37.0 | 37.6 | 28.1 | 48.5 | 94.9 |
| Random | 29.8 | 9.0 | 11.2 | 10.3 | 9.0 | 7.6 | 5.5 | 51.9 |

### Head-to-head, row as the werewolves against the column's village (full; werewolf win rate in %)

| Werewolves \ Village | PPO-NFSP | PQN-NFSP | PPO | PQN | MMD | R-NaD | Heuristic | Random |
|---|---|---|---|---|---|---|---|---|
| PPO-NFSP | 72.5 | 25.4 | 30.9 | 33.2 | 23.4 | 28.3 | 23.0 | 83.2 |
| PQN-NFSP | 82.3 | 53.9 | 69.3 | 55.4 | 61.5 | 58.7 | 50.9 | 85.4 |
| PPO | 66.7 | 31.7 | 45.1 | 33.9 | 32.6 | 33.0 | 36.0 | 80.5 |
| PQN | 82.3 | 45.6 | 62.5 | 51.6 | 52.8 | 53.3 | 49.3 | 86.0 |
| MMD | 80.4 | 51.5 | 72.3 | 52.9 | 66.5 | 57.1 | 40.2 | 84.4 |
| R-NaD | 85.0 | 55.2 | 71.6 | 58.2 | 63.6 | 61.2 | 58.4 | 86.3 |
| Heuristic | 76.1 | 6.7 | 23.5 | 23.0 | 16.4 | 13.7 | 9.3 | 90.8 |
| Random | 43.2 | 3.2 | 3.3 | 5.8 | 1.8 | 2.2 | 1.1 | 78.1 |

### Exploiter against every full checkpoint (PPO best response; reward +10 win, -10 loss)

| Method | Checkpoints | Gain, mean ± 95% CI | Gain, best exploiter seed | Self-play werewolf win % | Exploiter as werewolves, win % | Exploiter as village, win % |
|---|---|---|---|---|---|---|
| PPO | 10 | +8.53 ± 0.03 | +8.53 | 45.3 | 88.0 | 97.4 |
| PQN | 10 | +10.00 ± 0.01 | +10.00 | 45.2 | 100.0 | 100.0 |
| MMD | 10 | +7.74 ± 0.15 | +7.74 | 66.9 | 79.4 | 98.1 |
| PPO-NFSP | 10 | +9.43 ± 0.03 | +9.43 | 72.9 | 94.9 | 99.5 |
| PQN-NFSP | 10 | +9.56 ± 0.06 | +9.56 | 62.4 | 96.4 | 99.2 |
| R-NaD | 10 | +9.72 ± 0.12 | +9.72 | 70.7 | 97.5 | 99.7 |

### Self-play behaviour (full checkpoints, mean over seeds)

| Metric | PPO | PQN | MMD | PPO-NFSP | PQN-NFSP | R-NaD |
|---|---|---|---|---|---|---|
| werewolf_win_rate | 0.453 | 0.451 | 0.669 | 0.730 | 0.624 | 0.705 |
| villager_vote_accuracy | 0.513 | 0.547 | 0.439 | 0.412 | 0.477 | 0.439 |
| elimination_accuracy | 0.472 | 0.445 | 0.341 | 0.279 | 0.407 | 0.310 |
| seer_report_rate | 0.092 | 0.065 | 0.101 | 0.227 | 0.250 | 0.085 |
| seer_werewolf_report_rate | 0.037 | 0.000 | 0.126 | 0.165 | 0.477 | 0.057 |
| werewolf_report_rate | 0.433 | 0.117 | 0.041 | 0.413 | 0.072 | 0.006 |
| vote_follows_seer | 0.327 |  | 0.501 | 0.238 | 0.654 | 0.417 |
| vote_follows_werewolf | 0.160 | 0.041 | 0.231 | 0.203 | 0.239 | 0.274 |
| claimed_seer_kill_rate | 0.184 | 0.561 | 0.231 | 0.266 | 0.709 | 0.398 |
| villager_vote_joins_leader | 0.420 | 0.423 | 0.401 | 0.340 | 0.536 | 0.465 |
| werewolf_vote_joins_leader | 0.426 | 0.396 | 0.445 | 0.387 | 0.604 | 0.539 |
| werewolf_vote_agreement | 0.260 | 0.390 | 0.321 | 0.309 | 0.473 | 0.466 |
| werewolf_partner_vote_rate | 0.247 | 0.061 | 0.168 | 0.065 | 0.189 | 0.079 |
| werewolf_partner_accusation_rate | 0.029 | 0.008 | 0.002 | 0.025 | 0.007 | 0.000 |
| werewolf_partner_clearing_rate | 0.033 | 0.012 | 0.002 | 0.034 | 0.005 | 0.001 |
| werewolf_kill_agreement | 0.201 | 0.146 | 0.204 | 0.203 | 0.212 | 0.219 |
| vote_follows_confirmed_reporter | 0.170 | 0.000 | 0.314 | 0.218 | 0.602 | 0.400 |
| refuted_reporter_vote_rate | 0.703 | 0.776 | 0.731 | 0.416 | 0.906 | 0.595 |
| refuted_reporter_elimination_rate | 0.736 | 0.738 | 0.802 | 0.306 | 0.912 | 0.497 |

