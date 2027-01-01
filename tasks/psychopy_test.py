"""Match to sample with PsychoPy gratings.

Each trial shows a cue grating, then a delay, then two response gratings. The
animal picks the lick port paired with the correct response grating.
"""

from ethopy.behaviors.multi_port import MultiPort
from ethopy.experiments.match_to_sample import Experiment
from ethopy.stimuli.psycho_grating import PsychoGrating

# session parameters
session_params = {
    "setup_conf_idx": 0,
    "start_time": "08:00:00",
    "stop_time": "23:55:00",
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
    "cue_ready": 400,
    "cue_duration": 400,
    "delay_ready": 0,
    "delay_duration": 200,
    "resp_ready": 0,
    "response_duration": 2000,
    "reward_duration": 5000,
    "punish_duration": 9000,
    "abort_duration": 500,
    "intertrial_duration": 500,
    "noresponse_intertrial": True,
    "incremental_punishment": 0,
}

# behavioral conditions
beh_conditions = {
    "response_port": [1, 2, 1, 2],
    "reward_port": [1, 2, 1, 2],
    "reward_amount": 6,
}

# stimulus conditions
stim_conditions = {
    "cue_grating": [0, 0, 90, 90],  # cue orientation per trial
    "resp_grating": [
        (0, 90),
        (90, 0),
        (90, 0),
        (0, 90),
    ],
    "size": 15,
    "sf": 100,
    "duration": 200,
    "Cue": {
        "pos_x": 0,
    },
    "Response": {
        "pos_x": (-6, 6),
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

conditions = []

stim = PsychoGrating()
stim.fill_colors.set(
    {
        "background": (0, 0, 0),
        "start": (0.2, 0.2, 0.2),
        "reward": (1, 1, 1),
        "punish": (0, 0, 0),
    }
)

for idx in range(len(stim_conditions["ori"])):
    conditions += exp.make_conditions(
        stim_class=stim,
        stim_periods=["Cue", "Response"],
        conditions={
            **block.dict(),
            **exp_conditions,
            "reward_port": beh_conditions["reward_port"][idx],
            "response_port": beh_conditions["response_port"][idx],
            "reward_amount": beh_conditions["reward_amount"],
            "Cue": {
                **stim_conditions["Cue"],
                "ori": stim_conditions["cue_grating"][idx],
                "size": stim_conditions["size"],
                "sf": stim_conditions["sf"],
                "duration": stim_conditions["duration"],
            },
            "Response": {
                **stim_conditions["Response"],
                "ori": stim_conditions["resp_grating"][idx],
                "size": stim_conditions["size"],
                "sf": stim_conditions["sf"],
                "duration": stim_conditions["duration"],
            },
        },
    )

# run experiments
exp.push_conditions(conditions)
exp.start()
