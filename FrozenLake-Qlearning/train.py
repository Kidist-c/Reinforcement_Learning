import gymnasium as gym
import numpy as np

from q_learning import QLearningAgent


def train_frozenlake(
    is_slippery=True,
    episodes=10000,
    max_steps=100
):
    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery
    )

    agent = QLearningAgent(
        state_size=env.observation_space.n,
        action_size=env.action_space.n,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.9995 if is_slippery else 0.999
    )

    rewards = []

    for episode in range(episodes):

        state, _ = env.reset()
        total_reward = 0

        for step in range(max_steps):

            action = agent.choose_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            agent.update(
                state,
                action,
                reward,
                next_state,
                done
            )

            state = next_state
            total_reward += reward

            if done:
                break

        agent.decay_epsilon()

        rewards.append(total_reward)

        if (episode + 1) % 1000 == 0:
            avg_reward = np.mean(rewards[-100:])
            print(
                f"Episode {episode+1}/{episodes} | "
                f"Average Reward (Last 100): {avg_reward:.3f}"
            )

    env.close()

    return agent, np.array(rewards)


def evaluate(agent, is_slippery=True, episodes=100):

    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery
    )

    success_count = 0

    for _ in range(episodes):

        state, _ = env.reset()

        done = False

        while not done:

            action = np.argmax(agent.q_table[state])

            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated
            state = next_state

            if done and reward == 1:
                success_count += 1

    env.close()

    success_rate = success_count / episodes
    return success_rate


if __name__ == "__main__":

    print("\nTraining Non-Slippery FrozenLake...\n")

    nonslip_agent, nonslip_rewards = train_frozenlake(
        is_slippery=False
    )

    print("\nTraining Slippery FrozenLake...\n")

    slip_agent, slip_rewards = train_frozenlake(
        is_slippery=True
    )

    np.save(
        "results/nonslippery_rewards.npy",
        nonslip_rewards
    )

    np.save(
        "results/slippery_rewards.npy",
        slip_rewards
    )

    nonslip_success = evaluate(
        nonslip_agent,
        is_slippery=False
    )

    slip_success = evaluate(
        slip_agent,
        is_slippery=True
    )

    with open("logs.txt", "w") as f:

        f.write(
            "Final Evaluation Results\n"
        )

        f.write(
            f"Non-Slippery Success Rate "
            f"(100 episodes): {nonslip_success:.2%}\n"
        )

        f.write(
            f"Slippery Success Rate "
            f"(100 episodes): {slip_success:.2%}\n"
        )

    print("\nFinal Results")
    print("-" * 50)
    print(f"Non-Slippery Success Rate: {nonslip_success:.2%}")
    print(f"Slippery Success Rate: {slip_success:.2%}")