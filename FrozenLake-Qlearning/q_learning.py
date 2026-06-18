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
              # state_size and state_action: the number of discreate states and actions in the enviroment 
        self.state_size = state_size
        self.action_size = action_size
                # HYperparameters for the Q-Learbing algorithm
                  #alpha: Learning rate controls how much new information overrides old information
                  #gamma: Discount factor determine the importance of future rewards
                  #epsilon: Exploration rate controls the balance between exploration and exploitation
                  
        self.alpha = learning_rate
        self.gamma = discount_factor

        self.epsilon = epsilon #1:at the begining, the agent explores the enviroment randomly
        self.epsilon_min = epsilon_min #gradually decrease the exploration rate 
        self.epsilon_decay = epsilon_decay

        # Initialize Q-table: row: number of states, column: number of actions
        self.q_table = np.zeros((state_size, action_size)) # how good to the the action in s given state 

    def choose_action(self, state):
        """
        Epsilon-greedy action selection
        The exploration-exploitation trade-off.
        """

        if np.random.uniform(0, 1) < self.epsilon:
            return np.random.randint(self.action_size) # take randomly uniform action from the action space

        return np.argmax(self.q_table[state]) # choose the maximum action value from the Q-table for the given state 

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
            target - self.q_table[state, action] # TD error: the differnce between target and current Q-value
        )
      # called ones per episode to decay the exploration rate after each episode , How exploration decrease over time 
    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )