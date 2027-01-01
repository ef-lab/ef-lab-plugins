"""Navigation task on a VR ball.

The animal walks on a spherical treadmill through a virtual arena. Each trial
presents an odour at one of four delivery ports, and the reward is given at the
response location.
"""

from ethopy.behaviors.vr_ball import VRBall
from ethopy.experiments.navigate import Experiment
from ethopy.stimuli.vr_odors import VROdors

# session parameters
session_params = {
    "setup_conf_idx": 3,
    "start_time": "00:00:00",
    "stop_time": "23:50:00",
    "max_reward": 1200,
    "min_reward": 700,
    # "hydrate_delay": 30,
    # "user_name": "bot",
}

exp = Experiment()
exp.setup(logger, VRBall, session_params)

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
    "reward_amount": 10,
}

# stimulus conditions
non_resp = 0.1
scale = 2  # has to change every time the environment size changes
radius = 2**0.5 * (scale / 2) - non_resp

stim_conditions = {
    "odorant_id": [1, 2, 4, 3],
    "delivery_port": [1, 2, 4, 3],
    "odor_x": (0, scale, scale, 0),
    "odor_y": (0, 0, scale, scale),
    "x0": scale / 2,
    "y0": scale / 2,
    "theta0": 0,
    "x_sz": scale,
    "y_sz": scale,
    "response_loc_x": (0, scale, scale, 0),
    "response_loc_y": (0, 0, scale, scale),
    "reward_loc_x": (0, scale, scale, 0),
    "reward_loc_y": (0, 0, scale, scale),
    "extiction_factor": 3,
    "radius": radius * 10,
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

for idx in range(len(stim_conditions["odorant_id"])):
    conditions += exp.make_conditions(
        stim_class=VROdors(),
        conditions={
            **block.dict(),
            **exp_conditions,
            **beh_conditions,
            **stim_conditions,
            "odorant_id": stim_conditions["odorant_id"][idx],
            "delivery_port": stim_conditions["delivery_port"][idx],
        },
    )

# run experiments
exp.push_conditions(conditions)
exp.start()
