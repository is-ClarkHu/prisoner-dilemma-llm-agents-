import random

class AlwaysCooperateAgent:
    name = "always_cooperate"
    def act(self, history, player_id):
        return "C"

class AlwaysDefectAgent:
    name = "always_defect"
    def act(self, history, player_id):
        return "D"

class TitForTatAgent:
    name = "tit_for_tat"
    def act(self, history, player_id):
        if player_id == 1:
            return "C" if not history else history[-1][1]
        else:
            return "C" if not history else history[-1][0]

class GrimTriggerAgent:
    name = "grim_trigger"
    def act(self, history, player_id):
        if player_id == 1:
            return "D" if any(opp == "D" for _, opp, _, _ in history ) else "C"
        else:
            return "D" if any(opp == "D" for opp, _, _, _ in history ) else "C"

class RandomAgent:
    name = "random"
    def act(self, history, player_id):
        return random.choice(["C", "D"])
