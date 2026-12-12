"""
R-NaD in self-play for Kemps: rnad_common on selfplay_common.kemps_game
(bluffjax/examples/rnad_common.py describes the algorithm, the rollouts, the
evaluation, what is logged and the run directory). Hyperparameters in
config_rnad.yaml.

Simultaneous moves: every player decides at every step; the learner sees each
step as the players' turns one after the other (rnad_common.interleave).
Teams of two partners, paid alike by the env (Teams in R-NaD's reward
transformation). A hand cut off at max_game_steps is a truncation. The
learner plays both partners of one team against random in the other team(s)
(eval_common.evaluate_kemps) and the bluffjax/metrics/kemps.py metrics of
every rollout. Units: +1 / -1 per hand with two teams.
"""

import hydra
from omegaconf import OmegaConf

from bluffjax.examples.rnad_common import RNaDGame, Teams, run
from bluffjax.examples.selfplay_common import kemps_game
from bluffjax.utils.paths import register_resolvers

# Hands are cut off at max_game_steps game steps (the env horizon).
KEMPS = RNaDGame(
    kemps_game,
    max_episode_length=lambda env: env.horizon,
    # Partners sit opposite: seat i plays in team i % num_teams.
    teams=lambda env: Teams(
        env.num_teams, lambda state: env.agent_idxs % env.num_teams
    ),
)


@hydra.main(version_base=None, config_path="./", config_name="config_rnad")
def main(config) -> None:
    run(OmegaConf.to_container(config, resolve=True), KEMPS)


if __name__ == "__main__":
    register_resolvers()
    main()
