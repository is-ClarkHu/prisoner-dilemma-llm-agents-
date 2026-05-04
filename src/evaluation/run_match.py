def run_match(agent1, agent2, env):
    history = []
    total1 = 0
    total2 = 0

    env.reset()

    for _ in range(env.rounds):
        a1 = agent1.act(history, 1)
        a2 = agent2.act(history, 2)

        r1, r2 = env.step(a1, a2)

        history.append((a1, a2, r1, r2))
        total1 += r1
        total2 += r2

    return total1, total2, history