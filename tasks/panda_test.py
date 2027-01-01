"""Match to sample with Panda3D objects.

Each trial shows a cue object, then a delay, then two response objects. The
animal picks the lick port paired with the correct response object.
"""

import numpy as np
from scipy import interpolate

from ethopy.behaviors.multi_port import MultiPort
from ethopy.experiments.match_to_sample import Experiment
from ethopy.stimuli.panda import Panda

interp = lambda x: (
    interpolate.splev(
        np.linspace(0, len(x), 100),
        interpolate.splrep(np.linspace(0, len(x), len(x)), x),
    )
    if len(x) > 3
    else x
)
rot_f = lambda: interp((np.random.rand(30) - 0.5) * 250)

# session parameters
session_params = {
    "setup_conf_idx": 0,
    "start_time": "00:00:00",
    "stop_time": "23:55:00",
    "max_reward": 1200,
    "min_reward": 700,
    # "hydrate_delay": 30,
    # "user_name": "bot",
}

exp = Experiment()
exp.setup(logger, MultiPort, session_params)

panda_obj = Panda()
panda_obj.fill_colors.set(
    {"background": (0, 0, 0), "reward": (50, 50, 50), "punish": (0, 0, 0)}
)

# experimental conditions
exp_conditions = {
    "init_ready": 50,
    "trial_ready": 150,
    "cue_ready": 100,
    "cue_duration": 240000,
    "response_duration": 5000,
    "reward_duration": 2000,
    "punish_duration": 500,
    "abort_duration": 500,
}

# behavioral conditions
beh_conditions = {
    "response_port": [2, 1, 1, 2],
    "reward_port": [2, 1, 1, 2],
    "reward_amount": 6,
}

# stimulus conditions: per-trial object ids, and fixed settings per period
stim_conditions = {
    "cue_obj": [2, 2, 3, 3],
    "resp_obj": [(3, 2), (2, 3), (3, 2), (2, 3)],
    "obj_dur": 240000,
    "obj_tilt": 0,
    "obj_yaw": 0,
    "Cue": {
        "obj_pos_x": 0,
        "obj_mag": 0.4,
        "obj_yaw": 0,
    },
    "resp_ready": 0,
    "delay_ready": 0,
    "Response": {
        "obj_pos_x": (-0.25, 0.25),
    },
}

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

delay_duration = 500  # ms

conditions = []

for idx in range(len(stim_conditions["resp_obj"])):
    conditions += exp.make_conditions(
        stim_class=panda_obj,
        stim_periods=["Cue", "Response"],
        conditions={
            **block.dict(),
            **exp_conditions,
            "delay_duration": delay_duration,
            "reward_port": beh_conditions["reward_port"][idx],
            "response_port": beh_conditions["response_port"][idx],
            "reward_amount": beh_conditions["reward_amount"],
            "Cue": {
                **stim_conditions["Cue"],
                "obj_dur": stim_conditions["obj_dur"],
                "obj_id": stim_conditions["cue_obj"][idx],
                "obj_rot": rot_f(),
            },
            "Response": {
                **stim_conditions["Response"],
                "obj_dur": stim_conditions["obj_dur"],
                "obj_id": stim_conditions["resp_obj"][idx],
                "obj_rot": (rot_f(), rot_f()),
            },
        },
    )

# run experiments
exp.push_conditions(conditions)
exp.start()
