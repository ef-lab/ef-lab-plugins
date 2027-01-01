"""Approach task in an open-field arena.

Two objects are shown at different positions in a screen. The animal approaches
the object at the response location to get a reward.
"""

import numpy as np
from scipy import interpolate

from ethopy.behaviors.openfield import OpenField
from ethopy.experiments.approach import Experiment
from ethopy.stimuli.openfield_panda import Panda


def interp(x):
    if len(x) > 3:
        return interpolate.splev(
            np.linspace(0, len(x), 100),
            interpolate.splrep(np.linspace(0, len(x), len(x)), x),
        )
    else:
        return x


# session parameters
session_params = {
    "setup_conf_idx": 16,  # setup conf for openfield
    "start_time": "00:00:00",
    "stop_time": "23:55:00",
    "max_reward": 1200,
    "min_reward": 700,
    # "hydrate_delay": 30,
    # "user_name": "bot",
}

exp = Experiment()
exp.setup(logger, OpenField, session_params)

# experimental conditions
exp_conditions = {
    "init_ready": 0,
    "trial_ready": 250,
    "noresponse_intertrial": True,
    "trial_duration": 15000,
    "intertrial_duration": 1000,
    "reward_duration": 10000,
}

# behavioral conditions
beh_conditions = {
    "response_port": 1,
    "reward_port": 1,
    "reward_amount": 6,
    "response_ready": 100,
    "init_loc_x": 85,
    "init_loc_y": 110,
    "init_radius": 50,
    "radius": 50,
    "reward_loc_x": [-0.4, 0.4],
    "reward_loc_y": [-0.4, 0.4],
    "response_loc_x": [(-0.4, 0.4), (0.4, -0.4)],
    "response_loc_y": [(-0.4, 0.4), (0.4, -0.4)],
}

# stimulus conditions
stim_conditions = {
    "obj_id": [(3, 8), (3, 8)],
    "obj_pos_x": [(-0.4, 0.4), (0.4, -0.4)],
    "obj_dur": 240000,
    "obj_mag": 0.4,
    "obj_tilt": 0,
    "obj_yaw": 0,
    "fun": 3,
}

stim = Panda()
stim.fill_colors.set(
    {
        "background": (0, 0, 0),
        "start": (0.5, 0.5, 0.5),
        "punish": (0, 0, 0),
        "reward": (255, 255, 255),
    }
)

block = exp.Block(
    difficulty=0,
    next_up=0,
    next_down=0,
    trial_selection="random",
    metric="dprime",
    stair_up=0.7,
    stair_down=0.5,
    staircase_window=5,
)

conditions = []

rot_f = lambda: interp((np.random.rand(30) - 0.5) * 10)

for idx in range(len(stim_conditions["obj_id"])):
    conditions += exp.make_conditions(
        stim_class=stim,
        conditions={
            **block.dict(),
            **exp_conditions,
            **beh_conditions,
            **stim_conditions,
            "obj_id": stim_conditions["obj_id"][idx],
            "obj_pos_x": stim_conditions["obj_pos_x"][idx],
            "obj_rot": (rot_f(), rot_f()),
            "reward_loc_x": beh_conditions["reward_loc_x"][idx],
            "reward_loc_y": beh_conditions["reward_loc_y"][idx],
            "response_loc_x": beh_conditions["response_loc_x"][idx],
            "response_loc_y": beh_conditions["response_loc_y"][idx],
        },
    )

exp.push_conditions(conditions)
exp.start()
