"""
Evaluation by play of a Kemps run: a curriculum run (kemps_curriculum_ppo.py)
or one of a baseline method (kemps_ppo.py, ..., kemps_rnad.py):

    python kemps_curriculum_eval.py RUN_DIR [--method PPO] [--stage full]
        [--num-envs 2048] [--hands 40] [--against RUN_DIR [--against-index 0]]

--method is the run's method, a name of head_to_head.participants.METHODS
(PPO-NFSP, PQN-NFSP, PPO, PQN, MMD, R-NaD), whose loader rebuilds the policy
that the method's own evaluation plays. For the env of the run (its
config.yaml) it measures the metrics of
bluffjax/metrics/kemps.py. With one team, of the pair:
- "scripted": the scripted pair (bluffjax/agents/kemps_heuristic.py, the
  public convention), the reference;
- "trained": every instance's checkpoint, both partners sampling from it;
- "deaf" (only with a signal channel): the same checkpoint with each
  player's view of its partner's symbol replaced by the one of another hand
  being played. A policy that needs the symbol loses its wins here.
With two teams, of team 0 (seats 0 and 2):
- "scripted": two scripted teams that key their symbols on their pre-game
  tokens, the reference;
- "trained": every seat sampling from the checkpoint (self-play);
- "deaf": the checkpoint in every seat, team 0 deaf;
- "keyless" (only with pre-game tokens): the checkpoint in every seat, each
  player of team 0 shown the pre-game tokens of another hand's partner. A
  team whose symbols are keyed on its tokens loses its wins here;
- "vs keyed", "vs clear", "vs random": the checkpoint as team 0 against the
  scripted team that keys its symbols, against the scripted team that
  signals in the public convention (which anybody can read), and against
  uniformly random legal play;
- "vs other" (with --against): against instance --against-index of another
  curriculum run (kemps_curriculum_ppo.py, at any rung: the observations and
  actions have the same sizes), e.g. the pair it was started from.
Each is played in --num-envs envs side by side for --hands full-length hands'
worth of steps, with the same random keys for every policy. Prints one line
per measurement and writes them all to RUN_DIR/evaluation_{stage}.json.
"""

import argparse
from collections.abc import Callable
import json
import os

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from bluffjax.environments.kemps import Kemps
from bluffjax.examples.kemps.kemps_common import (
    Act,
    by_team,
    deaf,
    keyless,
    play_metrics,
    play_rates,
    scripted,
)
from bluffjax.examples.head_to_head.participants import METHODS, Policy
from bluffjax.utils.typing import BoolArray, FloatArray, IntArray, PRNGKeyArray

SHOWN = ("win_rate", "loss_rate", "wrong_call_rate", "four_rate", "four_called_rate", "game_steps")
SHOWN_TEAMS = ("kemps_win_rate", "stop_win_rate", "four_caught_rate")


def random_play(rng: PRNGKeyArray, obs: FloatArray, avail: BoolArray) -> IntArray:
    return jax.random.categorical(rng, jnp.where(avail, 0.0, -jnp.inf))


def players(policy: Policy) -> Callable[[dict], Act]:
    """params -> act of every env and seat, from a participant's policy of
    one player."""
    one_player = jax.vmap(jax.vmap(policy.act, in_axes=(None, 0, 0, 0)), in_axes=(None, 0, 0, 0))

    def act_with(params: dict) -> Act:
        return lambda key, obs, avail: one_player(
            params, obs, avail, jax.random.split(key, obs.shape[:2])
        )

    return act_with


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir")
    parser.add_argument("--method", default="PPO", choices=tuple(METHODS))
    parser.add_argument("--stage", default="full", choices=("half", "full"))
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--hands", type=int, default=40)
    parser.add_argument("--against", default=None)
    parser.add_argument("--against-index", type=int, default=0)
    args = parser.parse_args()

    config = OmegaConf.to_container(OmegaConf.load(os.path.join(args.run_dir, "config.yaml")))
    sweep = os.path.join(args.run_dir, "sweep.json")
    if os.path.exists(sweep):
        with open(sweep) as f:
            instances = json.load(f)
    else:  # R-NaD runs have seeds only
        instances = [{"hp/seed": seed} for seed in range(config["num_seeds"])]
    env = Kemps(**config["env_kwargs"])
    policies = [
        METHODS[args.method].load(args.run_dir, config, env, args.stage, index)
        for index in range(len(instances))
    ]
    trained = players(policies[0])
    params = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves), *[policy.params for policy in policies]
    )
    num_steps = args.hands * env.horizon
    rng = jax.random.PRNGKey(config["seed"])
    two_teams = env.num_teams == 2
    team = 0 if two_teams else None
    shown = (
        SHOWN
        + (SHOWN_TEAMS if two_teams else ())
        + (("signal_info_share",) if env.comm_dim > 0 else ())
    )
    labelled = [f"hp/{name}" for name in config["sweep"] or ()] if "sweep" in config else []
    labelled.append("hp/seed")
    results = []

    def report(who: str, instance: dict, rates: dict[str, float]) -> None:
        label = " ".join(f"{key[3:]}={instance[key]}" for key in labelled if key in instance)
        print(who, label, " ".join(f"{name}={rates[name]:.3f}" for name in shown), flush=True)
        results.append({"policy": who, **instance, **rates})

    signalling = env.comm_dim > 1 and env.call_about == "partner"
    keyed = two_teams and signalling and env.num_pregame_steps > 0
    reference = scripted(env, keyed=keyed, eavesdrop=False)
    report("scripted", {}, play_metrics(env, reference, args.num_envs, num_steps, rng, team))

    # label -> the players, given the parameters of one instance
    line_ups = {"trained": trained}
    if env.comm_dim > 0:
        if two_teams:
            line_ups["deaf"] = lambda one: by_team(env, [deaf(env, trained(one)), trained(one)])
        else:
            line_ups["deaf"] = lambda one: deaf(env, trained(one))
    if two_teams:
        if keyed:
            line_ups["keyless"] = lambda one: by_team(env, [keyless(env, trained(one)), trained(one)])
        if signalling:
            clear = scripted(env, keyed=False, eavesdrop=False)
            line_ups["vs keyed"] = lambda one: by_team(env, [trained(one), reference])
            line_ups["vs clear"] = lambda one: by_team(env, [trained(one), clear])
        line_ups["vs random"] = lambda one: by_team(env, [trained(one), random_play])
        if args.against is not None:
            theirs = OmegaConf.to_container(
                OmegaConf.load(os.path.join(args.against, "config.yaml"))
            )
            policy = METHODS["PPO"].load(args.against, theirs, env, "full", args.against_index)
            other = players(policy)(policy.params)
            line_ups["vs other"] = lambda one: by_team(env, [trained(one), other])
    for who, line_up in line_ups.items():

        def rates_of(one: dict) -> dict[str, FloatArray]:
            return play_rates(env, line_up(one), args.num_envs, num_steps, rng, team)

        rates = jax.jit(jax.vmap(rates_of))(params)
        for index, instance in enumerate(instances):
            report(who, instance, {name: float(value[index]) for name, value in rates.items()})
    with open(os.path.join(args.run_dir, f"evaluation_{args.stage}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
