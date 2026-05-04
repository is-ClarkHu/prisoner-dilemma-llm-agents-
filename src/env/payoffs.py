from dataclasses import dataclass


@dataclass
class PDPayoff:
    T: int = 5  # Temptation: defect while opponent cooperates
    R: int = 3  # Reward: both cooperate
    P: int = 1  # Punishment: both defect
    S: int = 0  # Sucker: cooperate while opponent defects

    def get_rewards(self, a1: int, a2: int):
        """a1, a2: 0 = Cooperate, 1 = Defect"""
        if a1 == 0 and a2 == 0:
            return self.R, self.R
        if a1 == 1 and a2 == 0:
            return self.T, self.S
        if a1 == 0 and a2 == 1:
            return self.S, self.T
        return self.P, self.P
