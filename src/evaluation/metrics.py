"""Evaluation metrics for Repeated Prisoner's Dilemma trajectories.

All functions accept:
    trajectory: list of round dicts with keys:
        round, action_a, action_b, reward_a, reward_b
    agent: 'a' or 'b'  (which player to measure)
"""


def cooperation_rate(trajectory: list, agent: str = 'a') -> float:
    """Fraction of rounds the agent played Cooperate (action=0)."""
    if not trajectory:
        return 0.0
    key = f"action_{agent}"
    return sum(1 for r in trajectory if r[key] == 0) / len(trajectory)


def average_reward(trajectory: list, agent: str = 'a') -> float:
    """Average raw reward per round."""
    if not trajectory:
        return 0.0
    key = f"reward_{agent}"
    return sum(r[key] for r in trajectory) / len(trajectory)


def average_discounted_return(
    trajectory: list, agent: str = 'a', discount: float = 0.95
) -> float:
    """Discounted cumulative return normalised by number of rounds.

    sum_{t=0}^{T-1} discount^t * r_t  /  T
    """
    if not trajectory:
        return 0.0
    key = f"reward_{agent}"
    total = sum((discount ** r["round"]) * r[key] for r in trajectory)
    return total / len(trajectory)


def retaliation_rate(trajectory: list, agent: str = 'a') -> float:
    """P(agent_t = Defect | opponent_{t-1} = Defect).

    Among rounds where the opponent defected the previous round,
    the fraction in which the agent also defects.
    """
    opp = 'b' if agent == 'a' else 'a'
    triggered = [
        trajectory[i]
        for i in range(1, len(trajectory))
        if trajectory[i - 1][f"action_{opp}"] == 1
    ]
    if not triggered:
        return 0.0
    return sum(1 for r in triggered if r[f"action_{agent}"] == 1) / len(triggered)


def recovery_rate(trajectory: list, agent: str = 'a') -> float:
    """P(agent_t = Cooperate | opponent_{t-1} = Defect).

    Among rounds where the opponent defected the previous round,
    the fraction in which the agent cooperates (forgives).
    """
    opp = 'b' if agent == 'a' else 'a'
    triggered = [
        trajectory[i]
        for i in range(1, len(trajectory))
        if trajectory[i - 1][f"action_{opp}"] == 1
    ]
    if not triggered:
        return 0.0
    return sum(1 for r in triggered if r[f"action_{agent}"] == 0) / len(triggered)


def mutual_cooperation_rate(trajectory: list) -> float:
    """Fraction of rounds where both players cooperated simultaneously."""
    if not trajectory:
        return 0.0
    return sum(
        1 for r in trajectory if r["action_a"] == 0 and r["action_b"] == 0
    ) / len(trajectory)


def exploitability(trajectory: list, agent: str = 'a') -> float:
    """Fraction of rounds where agent cooperated but opponent defected.

    Measures how often the agent was taken advantage of.
    """
    if not trajectory:
        return 0.0
    opp = 'b' if agent == 'a' else 'a'
    return sum(
        1 for r in trajectory
        if r[f"action_{agent}"] == 0 and r[f"action_{opp}"] == 1
    ) / len(trajectory)


def compute_all(
    trajectory: list, agent: str = 'a', discount: float = 0.95
) -> dict:
    """Compute all metrics at once and return as a dict."""
    return {
        "cooperation_rate":         round(cooperation_rate(trajectory, agent), 4),
        "average_reward":           round(average_reward(trajectory, agent), 4),
        "average_discounted_return": round(average_discounted_return(trajectory, agent, discount), 4),
        "retaliation_rate":         round(retaliation_rate(trajectory, agent), 4),
        "recovery_rate":            round(recovery_rate(trajectory, agent), 4),
        "mutual_cooperation_rate":  round(mutual_cooperation_rate(trajectory), 4),
        "exploitability":           round(exploitability(trajectory, agent), 4),
    }
