from src.baselines import AlwaysCooperateAgent, AlwaysDefectAgent, TitForTatAgent, GrimTriggerAgent, RandomAgent
from src.env import RepeatedPrisonersDilemmaEnv
from src.evaluation.run_match import run_match
from src.utils.io import ensure_dir
import json

output_dir = "outputs/baselines"
ensure_dir(output_dir)

def main():
    env = RepeatedPrisonersDilemmaEnv(rounds=10)
    agents = [
        AlwaysCooperateAgent(),
        AlwaysDefectAgent(),
        TitForTatAgent(),
        GrimTriggerAgent(),
        RandomAgent(),
    ]
    print("Available baselines:")
    for agent in agents:
        print("-", agent.name)
    print("Environment ready:", env)


    for agent in agents:
        for opponent in agents:
            total1, total2, history = run_match(agent, opponent, env)
            print(agent.name, "vs", opponent.name)
            print("score:", total1, total2)
            print("history:", history)
            print("-" * 40)

            history_json = [
               f"round {i+1}: {a1} vs {a2} -> ({r1},{r2})"
                for i, (a1, a2, r1, r2) in enumerate(history)
            ]

            result = {
                "agent1": agent.name,
                "agent2": opponent.name,
                "rounds": env.rounds,
                "total1": total1,
                "total2": total2,
                "history": history_json,
            }

            filename = f"{agent.name}_vs_{opponent.name}.json"
            path = f"{output_dir}/{filename}"

            with open(path, "w") as f:
                json.dump(result, f, indent=2)            

if __name__ == "__main__":
    main()
