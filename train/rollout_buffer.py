import numpy as np


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.valid_actions = []
        self.action_indices = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.log_probs = []
        self.returns = []
        self.advantages = []

    def add(self, state, valid_actions, action_idx, reward, done, value, log_prob):
        self.states.append(state)
        self.valid_actions.append(valid_actions)
        self.action_indices.append(action_idx)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
        self.log_probs.append(log_prob)

    def compute_returns_and_advantages(self, gamma=0.99, lam=0.95):
        n = len(self.rewards)
        self.returns = [0.0] * n
        self.advantages = [0.0] * n

        gae = 0.0
        next_value = 0.0

        for t in reversed(range(n)):
            if self.dones[t]:
                next_value = 0.0
                gae = 0.0
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            gae = delta + gamma * lam * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]
            next_value = self.values[t]

        adv = np.array(self.advantages, dtype=np.float32)
        self.advantages = ((adv - adv.mean()) / (adv.std() + 1e-8)).tolist()

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)
