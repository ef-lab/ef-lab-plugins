"""Orientation discrimination task with static gratings.

The animal picks the lick port that matches the grating orientation. The
response and reward ports are paired with the orientations by position.
"""

from ethopy.behaviors.multi_port import MultiPort
from ethopy.experiments.match_port import Experiment
from ethopy.stimuli.grating import Grating

# session parameters
session_params = {
    "setup_conf_idx": 0,
    "start_time": "00:00:00",
    "stop_time": "23:50:00",
    "max_reward": 1200,
    "min_reward": 700,
    # "hydrate_delay": 30,
    # "user_name": "bot",
}

exp = Experiment()
exp.setup(logger, MultiPort, session_params)


# experimental conditions
exp_conditions = {
    "init_ready": 50,
    "trial_ready": 150,
    "trial_duration": 5000,
    "intertrial_duration": 500,
    "reward_duration": 5000,
    "punish_duration": 9000,
    "abort_duration": 500,
    "noresponse_intertrial": True,
    "incremental_punishment": 0,
}

# behavioral conditions
beh_conditions = {
    "response_port": [1, 2],
    "reward_port": [1, 2],
    "reward_amount": 6,
}

# stimulus conditions
stim_conditions = {
    "theta": [0, 90],
    "contrast": 100,
    "spatial_freq": 0.05,  # cycles/deg
    "square": 0,  # squarewave or Guassian
    "temporal_freq": 0,  # cycles/sec
    "flatness_correction": 1,  # spatiotemporal frequencies based on animal distance
}

conditions = []

block = exp.Block(
    difficulty=0,
    next_up=0,
    next_down=0,
    trial_selection="random",
    staircase_window=20,
    metric="dprime",
    stair_up=0.75,
    stair_down=0.55,
    antibias=True,
    bias_window=5,
)

stim = Grating()
stim.fill_colors.set(
    {
        "background": (0, 0, 0),
        "start": (0.2, 0.2, 0.2),
        "reward": (1, 1, 1),
        "punish": (0, 0, 0),
    }
)

for idx in range(len(stim_conditions["theta"])):
    conditions += exp.make_conditions(
        stim_class=stim,
        conditions={
            **block.dict(),
            **exp_conditions,
            **stim_conditions,
            "theta": stim_conditions["theta"][idx],
            "response_port": beh_conditions["response_port"][idx],
            "reward_port": beh_conditions["reward_port"][idx],
            "reward_amount": beh_conditions["reward_amount"],
        },
    )

# run experiments
exp.push_conditions(conditions)
exp.start()
