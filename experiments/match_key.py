import datajoint as dj

from ethopy.core.experiment import ExperimentClass, State
from ethopy.core.logger import experiment


@experiment.schema
class Condition(dj.Manual):
    class MatchKey(dj.Part):
        definition = """
        # 2AFC experiment conditions
        -> Condition
        ---
        trial_selection='staircase' : enum('fixed','block','random','staircase', 'biased')
        difficulty                  : int
        bias_window=5               : smallint
        staircase_window=20         : smallint
        stair_up=0.7                : float
        stair_down=0.55             : float
        noresponse_intertrial=1     : tinyint(1)
        incremental_punishment=1    : tinyint(1)
        next_up=0                   : tinyint
        next_down=0                 : tinyint
        metric='accuracy'           : enum('accuracy','dprime')
        antibias=1                  : tinyint(1)

        init_ready                  : int
        trial_ready                 : int
        intertrial_duration         : int
        trial_duration              : int
        reward_duration             : int
        punish_duration             : int
        abort_duration              : int
        """


class Experiment(State, ExperimentClass):
    cond_tables = ["MatchKey"]
    required_fields = ["difficulty"]
    default_key = {
        **ExperimentClass.Block().dict(),
        "trial_selection": "staircase",
        "init_ready": 0,
        "trial_ready": 0,
        "intertrial_duration": 1000,
        "trial_duration": 1000,
        "reward_duration": 2000,
        "punish_duration": 1000,
        "abort_duration": 0,
        "noresponse_intertrial": True,
        "incremental_punishment": 0,
    }

    def entry(self):
        self.logger.curr_state = self.name()
        self.start_time = self.logger.log("Trial.StateOnset", {"state": self.name()})
        self.resp_ready = False
        self.state_timer.start()


class Entry(Experiment):
    def run(self):
        pass

    def next(self):
        return "PreTrial"


class PreTrial(Experiment):
    def entry(self):
        self.prepare_trial()
        self.stim.prepare(self.curr_cond)
        self.beh.prepare(self.curr_cond)
        super().entry()
        if self.curr_cond["init_ready"] > 0:
            self.stim.start_stim()

    def run(self):
        if not self.is_stopped() and self.beh.is_ready(
            self.curr_cond["init_ready"], self.start_time
        ):
            self.resp_ready = True

    def next(self):
        is_sleep_time = self.beh.is_sleep_time()
        if self.is_stopped():
            return "Exit"
        elif is_sleep_time:
            self.logger.update_setup_info({"status": "ready"})
            return "Exit"
        elif self.resp_ready:
            return "Trial"
        else:
            return "PreTrial"


class Trial(Experiment):
    def entry(self):
        self.resp_ready = False
        super().entry()
        self.stim.start()

    def run(self):
        self.stim.present()  # Start Stimulus
        self.has_responded = self.beh.get_response(self.start_time)
        if (
            self.beh.is_ready(self.stim.curr_cond["trial_ready"], self.start_time)
            and not self.resp_ready
        ):
            self.resp_ready = True
            self.stim.ready_stim()

    def next(self):
        if not self.resp_ready and self.beh.is_off_proximity():  # did not wait
            return "Abort"
        elif (
            self.has_responded and not self.beh.is_correct()
        ):  # response to incorrect probe
            return "Punish"
        elif self.has_responded and self.beh.is_correct():  # response to correct probe
            return "Reward"
        elif self.state_timer.elapsed_time() > self.stim.curr_cond["trial_duration"]:
            return "Abort"
        elif self.is_stopped():
            return "Exit"
        else:
            return "Trial"

    def exit(self):
        self.stim.stop()  # stop stimulus when timeout


class Abort(Experiment):
    def entry(self):
        super().entry()
        self.beh.update_history()
        self.logger.log("Trial.Aborted")
        self.stim.fill()

    def next(self):
        if self.state_timer.elapsed_time() >= self.curr_cond["abort_duration"]:
            return "InterTrial"
        elif self.is_stopped():
            return "Exit"
        else:
            return "Abort"


class Reward(Experiment):
    def entry(self):
        super().entry()
        self.stim.reward_stim()

    def run(self):
        self.rewarded = self.beh.reward(self.start_time)

    def next(self):
        if self.rewarded:
            return "InterTrial"
        elif self.state_timer.elapsed_time() >= self.curr_cond["reward_duration"]:
            self.beh.update_history(reward=0)
            return "InterTrial"
        elif self.is_stopped():
            return "Exit"
        else:
            return "Reward"


class Punish(Experiment):
    def entry(self):
        self.beh.punish()
        super().entry()
        self.punish_period = self.stim.curr_cond["punish_duration"]
        if self.curr_cond["incremental_punishment"]:
            self.punish_period *= self.beh.get_false_history()
        self.stim.punish_stim()

    def run(self):
        pass

    def next(self):
        if self.state_timer.elapsed_time() >= self.punish_period:
            return "InterTrial"
        else:
            return "Punish"

    def exit(self):
        self.stim.fill()


class InterTrial(Experiment):
    def run(self):
        if self.beh.is_licking() and self.curr_cond["noresponse_intertrial"]:
            self.state_timer.start()

    def next(self):
        if self.is_stopped():
            return "Exit"
        elif self.beh.is_sleep_time():
            self.logger.update_setup_info({"status": "ready"})
            return "Exit"
        elif (
            self.state_timer.elapsed_time()
            >= self.stim.curr_cond["intertrial_duration"]
        ):
            return "PreTrial"
        else:
            return "InterTrial"

    def exit(self):
        self.stim.fill()


class Exit(Experiment):
    def run(self):
        self.stop()
