import gymnasium as gym  # Provides standardized environments for Reinforcement Learning
import numpy as np

from q_learning import QLearningAgent


def train_frozenlake(
    is_slippery=True,
    episodes=10000,# one episode:one complete attempt to reach a goal in the enviroment or fall into a hole
    max_steps=100 , # within each episode: the agent can take maximum of 100 steps to reach a goal
):
    """
    Train a Q-Learning agent on FrozenLake.

    Args:
        is_slippery (bool):
            True  -> stochastic environment (agent may slip)
            False -> deterministic environment

        episodes (int):
            Number of training episodes

        max_steps (int):
            Maximum number of steps allowed per episode

    Returns:
        agent:
            Trained Q-Learning agent

        rewards:
            Array containing total reward earned in each episode
    """

    # Create the FrozenLake environment
    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery
    )

    # Initialize the Q-Learning agent
    agent = QLearningAgent(
        state_size=env.observation_space.n,  # Number of states (16 for default FrozenLake)
        action_size=env.action_space.n,      # Number of actions (4: Left, Down, Right, Up)

        # Hyperparameters
        learning_rate=0.1,
        discount_factor=0.99,

        # Exploration parameters
        epsilon=1.0,          # Start with full exploration
        epsilon_min=0.01,     # Minimum exploration rate

        # Slippery environments need more exploration
        epsilon_decay=0.9995 if is_slippery else 0.999
    )

    # Store total reward from every episode
    rewards = []

    # Training loop
    for episode in range(episodes):

        # Reset environment at start of episode
        state, _ = env.reset()

        total_reward = 0

        # Run one episode
        for step in range(max_steps):

            # Choose action using epsilon-greedy strategy
            action = agent.choose_action(state)

            # Execute action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)

            # Episode ends if goal reached, hole reached, or max steps exceeded
            done = terminated or truncated

            # Update Q-table using Q-Learning update rule
            agent.update(
                state,
                action,
                reward,
                next_state,
                done
            )

            # Move to next state
            state = next_state

            # Accumulate reward for this episode
            total_reward += reward

            # Stop episode if terminal state reached
            if done:
                break

        # Reduce exploration rate after each episode
        agent.decay_epsilon()

        # Save total reward achieved in this episode
        rewards.append(total_reward)

        # Print progress every 1000 episodes
        if (episode + 1) % 1000 == 0:

            # Average reward over last 100 episodes
            avg_reward = np.mean(rewards[-100:])

            print(
                f"Episode {episode+1}/{episodes} | "
                f"Average Reward (Last 100): {avg_reward:.3f}"
            )

    env.close()

    return agent, np.array(rewards)


def evaluate(agent, is_slippery=True, episodes=100):
    """
    Evaluate a trained agent.

    Args:
        agent:
            Trained Q-Learning agent

        is_slippery:
            Match the environment used during training

        episodes:
            Number of evaluation episodes

    Returns:
        Success rate (0.0 - 1.0)
    """

    env = gym.make(
        "FrozenLake-v1",
        is_slippery=is_slippery
    )

    success_count = 0

    # Run evaluation episodes
    for _ in range(episodes):

        state, _ = env.reset()

        done = False

        while not done:

            # Choose the best action from learned Q-table
            # No exploration during evaluation
            action = np.argmax(agent.q_table[state])

            # Execute action
            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            state = next_state

            # Count successful episodes
            # Reward = 1 only when goal is reached
            if done and reward == 1:
                success_count += 1

    env.close()

    # Calculate success percentage
    success_rate = success_count / episodes

    return success_rate


if __name__ == "__main__":

    
    # Train Deterministic FrozenLake
    
    print("\nTraining Non-Slippery FrozenLake...\n")
  
    nonslip_agent, nonslip_rewards = train_frozenlake(
        is_slippery=False
    )

    # Train the stoichastic frozenLake
    print("\nTraining Slippery FrozenLake...\n")

    slip_agent, slip_rewards = train_frozenlake(
        is_slippery=True
    )

    # save the reward arrays 
    np.save(
        "results/nonslippery_rewards.npy",
        nonslip_rewards
    )

    np.save(
        "results/slippery_rewards.npy",
        slip_rewards
    )

    # Evaluate both agents on their respective enviroments 
    nonslip_success = evaluate(
        nonslip_agent,
        is_slippery=False
    )

    slip_success = evaluate(
        slip_agent,
        is_slippery=True
    )
        # Save final evaluation results to log files 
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

          # Display final results in the console as well
    print("\nFinal Results")
    print("-" * 50)

    print(
        f"Non-Slippery Success Rate: {nonslip_success:.2%}"
    )

    print(
        f"Slippery Success Rate: {slip_success:.2%}"
    )