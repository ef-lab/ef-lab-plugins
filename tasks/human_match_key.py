import numpy as np
from scipy import interpolate

from ethopy.behaviors.multi_key import MultiKey
from ethopy.experiments.match_key import Experiment
from ethopy.stimuli.panda import Panda


interp = (
    lambda x: interpolate.splev(np.linspace(0, len(x), 100), interpolate.splrep(np.linspace(0, len(x), len(x)), x),)
    if len(x) > 3
    else x
)

# define session parameters
session_params = {
    "setup_conf_idx": 0,
    # "start_time"    : "08:00:00", 
    # "stop_time"     : "10:00:00", 
}

exp = Experiment()
exp.setup(logger, MultiKey, session_params)


conditions = []

# define environment conditions
env_key = {
    "init_ready"            : 50,
    "trial_ready"           : 150,
    "trial_duration"        : 5000,
    "intertrial_duration"   : 500, 
    "reward_duration"       : 5000,
    "punish_duration"       : 9000,
    "abort_duration"        : 500,
}

panda_obj = Panda()
panda_obj.fill_colors.set(
    {
        "background"  : (0, 0, 0),
        "start"       : (0.2, 0.2, 0.2),
        "reward"      : (1, 1, 1),
        "punish"      : (0, 0, 0),
    }
)

rot_f = lambda: interp((np.random.rand(20)-.5) *100)
rots = rot_f()

# difficulty 0: detection task
resp_obj = [1,1]
rew_prob = [1, 2]
x_pos = [-0.3, 0.3]

block = exp.Block(
    difficulty=0, 
    next_up=1, 
    next_down=0, 
    staircase_window=10, 
    trial_selection="staircase", 
    stair_up=0.75, 
    stair_down=0.55, 
    antibias=True,
    )

for idx, obj_comb in enumerate(resp_obj):
    conditions += exp.make_conditions(
        stim_class=panda_obj, 
        conditions={
            **env_key, 
            **block.dict(),                                             
            "obj_id"        : resp_obj[idx],
            "obj_dur"       : 9000,
            "obj_pos_x"     : x_pos[idx],
            "obj_pos_y"     : 0.02,
            "obj_mag"       : 0.5,
            "obj_rot"       : (rots),
            "obj_tilt"      : (0),
            "reward_port"   : rew_prob[idx],
            "response_port" : rew_prob[idx],
            }
            )

# difficulty 1: discrimination task
resp_obj = [(1,2), (2,1)]
rew_prob = [1, 2]
x_pos = [(-0.3, 0.3), (-0.3, 0.3)]

block = exp.Block(
    difficulty=1, 
    next_up=2, 
    next_down=1, 
    staircase_window=20, 
    trial_selection="staircase", 
    stair_up=0.75, 
    stair_down=0.55, 
    antibias=True, 
    )

for idx, obj_comb in enumerate(resp_obj):
    conditions += exp.make_conditions(
        stim_class=panda_obj, 
        conditions={
            **env_key,
            **block.dict(),                                                   
            "obj_id"        : resp_obj[idx],
            "obj_dur"       : 9000,
            "obj_pos_x"     : x_pos[idx],
            "obj_pos_y"     : 0.02,
            "obj_mag"       : 0.5,
            "obj_rot"       : (rots, rots),
            "obj_tilt"      : (0, 0),
            "reward_port"   : rew_prob[idx],
            "response_port" : rew_prob[idx],
            }
            )

# run experiments
exp.push_conditions(conditions)
exp.start()
