import numpy as np


class QLearningAgent:
    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.9995,
    ):

        self.state_size = state_size
        self.action_size = action_size

        self.alpha = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Initialize Q-table
        self.q_table = np.zeros((state_size, action_size))

    def choose_action(self, state):
        """
        Epsilon-greedy action selection
        """

        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(self.action_size)

        return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state, done):
        """
        Q-learning update rule

        Q(s,a) ← Q(s,a) + α[r + γ max_a'Q(s',a') − Q(s,a)]
        """

        best_next_action_value = np.max(self.q_table[next_state])

        target = reward

        if not done:
            target += self.gamma * best_next_action_value

        self.q_table[state, action] += self.alpha * (
            target - self.q_table[state, action]
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )