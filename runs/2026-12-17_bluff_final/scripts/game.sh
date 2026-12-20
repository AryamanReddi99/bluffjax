# The game of the Bluff suite (sourced): 4 players, 7 ranks, step limit 5000;
# vf_clip is 0.2 x the std of a game's return under random play at this size
# (0.79, bluff_redesign/eval/v2_limit5000/r7_p4/random.json).
ENV_TRAIN="env_kwargs.num_agents=4 env_kwargs.num_ranks=7 env_kwargs.horizon=5000"
ENV_EXPLOIT='+env_kwargs={num_agents:4,num_ranks:7,num_suits:4,num_decks:1,horizon:5000}'
VF_CLIP=0.16
